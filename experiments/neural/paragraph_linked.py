"""paragraph_linked.py — remember AND understand: CLL links the question to the memory, MLM reads it.

paragraph_recall.py showed the gap: blending all stored memories cannot link a REWORDED question
("Who founded the company?") to the paragraph that answers it ("...was started by..."). JimsAI's
Concept Language Layer (CLL) maps words in any language to shared concepts, so the link can be
made by meaning. Pipeline, as in the JimsAI design (retrieve -> read -> answer):

  1. told      60 real SQuAD v2 paragraphs, each indexed once by CLL (concepts + literals)
  2. noise     optionally 5,000 other unseen sentences indexed too (a fuller memory)
  3. link      the question's CLL concepts pick the stored text with the highest IDF-weighted
               concept overlap (no word lists, no tuning on this test)
  4. read      MLM - JimsAI reads the linked text in its context window, then the question
  5. answer    10 candidates (true + 9 answers to OTHER told paragraphs' questions, all heard),
               PMI scoring log p(a | text, question) - log p(a); chance 10%

Conditions: question only / true paragraph (reading) / CLL-linked among told / CLL-linked among
told + 5,000 sentences / random told paragraph (control). Also: how often CLL links correctly.
Run: .venv/Scripts/python.exe experiments/neural/paragraph_linked.py d6s256_p5 [more checkpoints]
"""
from __future__ import annotations

import json
import logging
import math
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from babylm_train import reply_logprobs  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)
SQUAD = L.ROOT / "benchmarks" / "data" / "squad_v2_validation.parquet"


def cll():
    from dotenv import load_dotenv
    load_dotenv(L.ROOT / ".env")
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(L.ROOT))
    from prototype.jimsai.cll_shadow import get_shadow
    return get_shadow()


class ConceptIndex:
    """Stored texts keyed by their CLL concepts + literals; IDF-weighted overlap lookup."""

    def __init__(self, shadow):
        self.shadow, self.docs, self.keys, self.df = shadow, [], [], Counter()

    def add(self, text: str) -> None:
        c, l = self.shadow.encode(text, mode="document")
        k = set(c) | set(l)
        self.docs.append(text)
        self.keys.append(k)
        self.df.update(k)

    def link(self, question: str) -> int:
        return self.link_top(question, 1)[0]

    def link_top(self, question: str, k: int) -> list[int]:
        """The k stored texts with the highest IDF-weighted concept overlap with the question."""
        c, l = self.shadow.encode(question, mode="query")
        q = set(c) | set(l)
        n = len(self.docs)
        idf = {t: math.log((n + 1) / (self.df[t] + 1)) + 1.0 for t in q}
        scores = [sum(idf[t] for t in q & keys) for keys in self.keys]
        return sorted(range(n), key=lambda j: -scores[j])[:k]


def rerank(model, vocab, index, question: str, cand: list[int]) -> int:
    """Among CLL's candidates, keep the memory that makes the QUESTION most understandable to the
    brain: log p(question | memory) - log p(question)  (query likelihood, Ponte & Croft 1998).
    Uses no answer options and no word lists."""
    texts = [fit(index.docs[j], vocab, 200) for j in cand]
    cond = reply_logprobs(model, vocab, texts, [question] * len(cand))
    base = reply_logprobs(model, vocab, [""], [question])[0]
    return cand[max(range(len(cand)), key=lambda t: cond[t] - base)]


def fit(text: str, vocab, budget: int) -> str:
    toks = L.tokenize(text)
    return " ".join(toks[:budget])


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--n=") and not a.startswith("--data=")]
    n_par = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--n=")), 60))
    data = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--data=")), "squad")
    names = args or ["d6s256_p5"]
    rows = pq.read_table(SQUAD).to_pylist()
    rng = random.Random(7)
    answerable = [r for r in rows if r["answers"]["text"]]
    by_ctx: dict[str, list] = {}
    for r in answerable:
        by_ctx.setdefault(r["context"], []).append(r)
    contexts = rng.sample(sorted(by_ctx), n_par)
    items = [(c, rng.choice(by_ctx[c])) for c in contexts]
    extra_chunks = []
    if data != "squad":                                   # real-world queries (see real_qa.py)
        import real_qa
        items, extra_chunks = real_qa.load_chunked(data, n_par)
    told_answers = [r["answers"]["text"][0] for _, r in items]
    cands = []
    for i, (_, r) in enumerate(items):
        gold = r["answers"]["text"][0]
        others = [a for j, a in enumerate(told_answers) if j != i and a.lower() != gold.lower()]
        cands.append([gold] + rng.sample(others, 9))

    shadow = cll()
    told = ConceptIndex(shadow)
    for c, _ in items:
        told.add(c)
    for c in extra_chunks:                              # the rest of each long document is stored too
        told.add(c)
    full = ConceptIndex(shadow)
    for c, _ in items:
        full.add(c)
    for c in extra_chunks:
        full.add(c)
    filler_file = L.HERE / "data" / "filler_5000.json"     # the same 5,000 unseen sentences on every machine
    if filler_file.exists():
        filler = json.loads(filler_file.read_text(encoding="utf-8"))
    else:
        filler = L.run_mdb.load("en")[0][-5000:]
        filler_file.parent.mkdir(exist_ok=True)
        filler_file.write_text(json.dumps(filler), encoding="utf-8")
    for s in filler:
        full.add(s)
    link_told = [told.link(r["question"]) for _, r in items]
    link_full = [full.link(r["question"]) for _, r in items]
    res = {"data": data, "paragraphs": len(items), "chance_pct": 10.0,
           "cll_link_correct_pct": {"among_told": round(100 * sum(int(j == i) for i, j in enumerate(link_told)) / len(items), 1),
                                    "among_told_plus_5000": round(100 * sum(int(j == i) for i, j in enumerate(link_full)) / len(items), 1)}}
    print(json.dumps(res), flush=True)
    rnd = random.Random(11)
    random_par = [rnd.choice([j for j in range(len(items)) if j != i]) for i in range(len(items))]

    for name in names:
        model, vocab, _ = load_checkpoint(L.CKPT / f"{name}.pt")
        budget = 200                                      # words of linked text that fit the window

        def accuracy(texts: list[str]) -> float:
            ctxs, reps = [], []
            for (c, r), t, cs in zip(items, texts, cands):
                ctx = (fit(t, vocab, budget) + " " + r["question"]).strip()
                ctxs += [ctx] * len(cs)
                reps += cs
            cond = reply_logprobs(model, vocab, ctxs, reps)
            marg = reply_logprobs(model, vocab, [""] * len(reps), reps)
            ok, pos = 0, 0
            for cs in cands:
                sc = [cond[pos + j] - marg[pos + j] for j in range(len(cs))]
                ok += int(max(range(len(cs)), key=sc.__getitem__) == 0)
                pos += len(cs)
            return round(100 * ok / len(items), 1)

        top_told = [told.link_top(r["question"], 5) for _, r in items]
        top_full = [full.link_top(r["question"], 5) for _, r in items]
        rr_told = [rerank(model, vocab, told, r["question"], t) for (_, r), t in zip(items, top_told)]
        rr_full = [rerank(model, vocab, full, r["question"], t) for (_, r), t in zip(items, top_full)]
        res.setdefault("reranked_link_correct_pct", {})[name] = {
            "among_told": round(100 * sum(int(j == i) for i, j in enumerate(rr_told)) / len(items), 1),
            "among_told_plus_5000": round(100 * sum(int(j == i) for i, j in enumerate(rr_full)) / len(items), 1),
            "right_memory_in_cll_top5": round(100 * sum(int(i in t) for i, t in enumerate(top_told)) / len(items), 1)}
        out = {
            "question_only": accuracy([""] * len(items)),
            "cll_top5_reranked_by_brain": accuracy([told.docs[j] for j in rr_told]),
            "cll_top5_reranked_by_brain_plus_5000": accuracy([full.docs[j] for j in rr_full]),
            "true_paragraph": accuracy([c for c, _ in items]),
            "cll_linked_among_told": accuracy([told.docs[j] for j in link_told]),
            "cll_linked_among_told_plus_5000": accuracy([full.docs[j] for j in link_full]),
            "random_told_paragraph": accuracy([items[j][0] for j in random_par]),
        }
        res[name] = out
        print(name, json.dumps(out), flush=True)
    (L.RESULTS / f"paragraph_linked{'' if data == 'squad' else '_' + data}{'' if n_par == 60 else '_n' + str(n_par)}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
