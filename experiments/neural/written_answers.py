"""written_answers.py — the real-world test: messy questions, WRITTEN answers, fabrication checked.

Earlier tests let the model pick from 10 candidates and used clean questions. Real use is harder:
people type badly, and an assistant must produce the answer itself. This test:

  memory     100 real SQuAD v2 validation paragraphs told once, indexed by the CLL concept layer
  question   the real question, clean AND messy: lowercased, no question mark, one adjacent-letter
             typo in a longer word, a filler opener ("um so", "pls", "quick q") - generic noise,
             applied by a fixed random seed, no per-question editing
  link       CLL picks the stored paragraph (as paragraph_linked.py)
  answer     two ways the model can WRITE an answer:
             - grounded: the best span (1-5 words) of the linked paragraph, scored by
               log p(span | paragraph, question) - log p(span); every word comes from evidence
             - free: the model writes up to 6 words after the paragraph and question, greedily,
               with no restriction (shows what fabrication looks like without evidence grounding)
  scored     SQuAD exact match and token F1 against the human answers; "made up" = share of
             answer words that appear nowhere in the linked paragraph
Run: .venv/Scripts/python.exe experiments/neural/written_answers.py grow_a
"""
from __future__ import annotations

import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
from babylm_train import reply_logprobs  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)


def norm(s: str) -> list[str]:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def f1(pred: str, golds: list[str]) -> tuple[float, float]:
    best_em = best_f1 = 0.0
    p = norm(pred)
    for g in golds:
        gt = norm(g)
        best_em = max(best_em, float(p == gt))
        common = Counter(p) & Counter(gt)
        same = sum(common.values())
        if same:
            pr, rc = same / len(p), same / len(gt)
            best_f1 = max(best_f1, 2 * pr * rc / (pr + rc))
    return best_em, best_f1


def messy(q: str, rng: random.Random) -> str:
    q = q.lower().rstrip("?").strip()
    words = q.split()
    long_ = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if long_:
        i = rng.choice(long_)
        w = words[i]
        j = rng.randrange(len(w) - 1)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return rng.choice(["um so", "pls", "quick q", "hey", "so like"]) + " " + " ".join(words)


@torch.no_grad()
def free_answer(model, vocab, words, ctx: str, n: int = 6) -> str:
    ids = [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in L.tokenize(ctx)]
    out = []
    for _ in range(n):
        h = model.hidden(torch.tensor(ids[-model.max_len:])[None])[0, -1:]
        p = model.out.log_prob(h)[0]
        p[vocab[L.UNK]] = -1e9
        j = int(p.argmax())
        if j == vocab[L.EOS]:
            break
        out.append(words[j])
        ids.append(j)
    return " ".join(out)


@torch.no_grad()
def copy_answer(model, vocab, words, ctx: str, para_tokens: list[str], n: int = 6, allow_unknown: bool = True) -> str:
    """Write the answer word by word, but only with words found in the memory (plus the full stop that
    ends it and "unknown" for a refusal): the model chooses, the evidence limits. Nothing can be made up."""
    extra = (".", "unknown") if allow_unknown else (".",)
    allowed = {vocab[t] for t in para_tokens if t in vocab and (allow_unknown or t != "unknown")} | {vocab[t] for t in extra if t in vocab}
    mask = torch.full((len(vocab),), float("-inf"))
    mask[list(allowed)] = 0.0
    ids = [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in L.tokenize(ctx)]
    out = []
    for _ in range(n):
        h = model.hidden(torch.tensor(ids[-model.max_len:])[None])[0, -1:]
        lp = model.out.log_prob(h)[0].cpu() + mask
        j = int(lp.argmax())
        if words[j] == "." and out:
            break
        if words[j] == "unknown" and not out:
            return "unknown"
        if words[j] != ".":
            out.append(words[j])
        ids.append(j)
    return " ".join(out)


def main() -> int:
    qa_format = "--qa" in sys.argv                     # models taught with "question : ... answer :"
    data = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--data=")), "squad")
    args = [a for a in sys.argv[1:] if a != "--qa" and not a.startswith("--data=")]
    name = args[0] if args else "grow_a"
    model, vocab, _ = load_checkpoint(L.CKPT / f"{name}.pt")
    words = {i: w for w, i in vocab.items()}
    rows = pq.read_table(PL.SQUAD).to_pylist()
    rng = random.Random(7)
    answerable = [r for r in rows if r["answers"]["text"]]
    by_ctx = {}
    for r in answerable:
        by_ctx.setdefault(r["context"], []).append(r)
    contexts = rng.sample(sorted(by_ctx), 100)
    items = [(c, rng.choice(by_ctx[c])) for c in contexts]
    extra_chunks = []
    if data != "squad":
        import real_qa
        items, extra_chunks = real_qa.load_chunked(data, 100)
    sh = PL.cll()
    idx = PL.ConceptIndex(sh)
    for c, _ in items:
        idx.add(c)
    for c in extra_chunks:                              # the rest of each long document is stored too
        idx.add(c)
    noise = random.Random(3)
    res = {"checkpoint": name, "questions": len(items), "qa_format": qa_format, "data": data}
    for style in ("clean", "messy"):
        em = f1s = linked_ok = 0.0
        fem = ff1 = 0.0
        made_up_free = made_up_grounded = 0.0
        cem = cf1 = refused = 0.0
        fem2 = ff12 = 0.0
        examples = []
        for k, (c, r) in enumerate(items):
            q = r["question"] if style == "clean" else messy(r["question"], noise)
            j = idx.link(q)
            linked_ok += j == k
            para = idx.docs[j]
            ptoks = L.tokenize(para)
            ctx = PL.fit(para, vocab, 200) + (f" question : {q} answer :" if qa_format else " " + q)
            # grounded: spans of 1-5 words from the two paragraph sentences closest to the question (by CLL)
            sents = [s for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            qc = set().union(*sh.encode(q, mode="query"))
            sents = sorted(sents, key=lambda s: -len(qc & set().union(*sh.encode(s, mode="document"))))[:2]
            spans = sorted({" ".join(t[a:b]) for s in sents for t in [L.tokenize(s)]
                            for a in range(len(t)) for b in range(a + 1, min(a + 6, len(t) + 1))})
            cond = reply_logprobs(model, vocab, [ctx] * len(spans), spans)
            marg = reply_logprobs(model, vocab, [""] * len(spans), spans)
            best = max(range(len(spans)), key=lambda t: cond[t] - marg[t]) if spans else None
            g = spans[best] if best is not None else ""
            e, f = f1(g, r["answers"]["text"])
            em += e
            f1s += f
            fa = free_answer(model, vocab, words, ctx)
            e2, f2 = f1(fa, r["answers"]["text"])
            fem += e2
            ff1 += f2
            ca = copy_answer(model, vocab, words, ctx, ptoks)
            if ca == "unknown":
                refused += 1
            else:
                e3, f3 = f1(ca, r["answers"]["text"])
                cem += e3
                cf1 += f3
            forced = copy_answer(model, vocab, words, ctx, ptoks, allow_unknown=False)   # must answer
            e4, f4 = f1(forced, r["answers"]["text"])
            fem2 += e4
            ff12 += f4
            pset = set(ptoks)
            made_up_free += sum(t not in pset for t in L.tokenize(fa)) / max(len(L.tokenize(fa)), 1)
            made_up_grounded += sum(t not in pset for t in L.tokenize(g)) / max(len(L.tokenize(g)), 1)
            if len(examples) < 4:
                examples.append({"question": q, "true": r["answers"]["text"][0], "grounded": g, "copy": ca, "forced": forced, "free": fa, "linked_right": j == k})
        n = len(items)
        res[style] = {"cll_linked_right_pct": round(100 * linked_ok / n, 1),
                      "grounded": {"exact_match_pct": round(100 * em / n, 1), "f1_pct": round(100 * f1s / n, 1),
                                   "made_up_words_pct": round(100 * made_up_grounded / n, 1)},
                      "copy_written": {"exact_match_pct": round(100 * cem / n, 1), "f1_pct": round(100 * cf1 / n, 1),
                                       "refused_pct": round(100 * refused / n, 1), "made_up_words_pct": 0.0},
                      "copy_forced": {"exact_match_pct": round(100 * fem2 / n, 1), "f1_pct": round(100 * ff12 / n, 1), "made_up_words_pct": 0.0},
                      "free": {"exact_match_pct": round(100 * fem / n, 1), "f1_pct": round(100 * ff1 / n, 1),
                               "made_up_words_pct": round(100 * made_up_free / n, 1)},
                      "examples": examples}
        print(style, json.dumps({k2: v for k2, v in res[style].items() if k2 != "examples"}), flush=True)
    path = L.RESULTS / "written_answers.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev[name + ("_qa" if qa_format else "") + ("" if data == "squad" else "_" + data)] = res
    path.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
