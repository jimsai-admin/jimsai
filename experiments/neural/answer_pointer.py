"""answer_pointer.py — teach MLM - JimsAI to point at the answer in its memory (writing answers).

The brain recognizes answers (61% picking from 10) but cannot write them (F1 ~9-18%). Reading
systems solve this with an answer pointer (pointer networks, Vinyals et al. 2015; SQuAD span
heads): mark where the answer starts and ends in the text. Because it points INTO the memory,
it cannot make anything up.

  input     "question : <q> context : <paragraph>"  (question first, so every paragraph word is read
            knowing what is asked - the brain reads left to right)
  pointer   two small learned scorers (start, end) over paragraph positions + a "no answer" option
            (the position of the word "context"), trained on SQuAD v2 TRAIN
            (86k answerable + 44k unanswerable; different paragraphs from every test)
  brain     frozen by default (the pointer is a small, deletable add-on); --tune N also lets the
            top N layers adapt
  test      the same 100 validation questions as written_answers.py, clean and messy, with the
            paragraph found by CLL; refusal threshold chosen on 300 OTHER validation questions
Run: .venv/Scripts/python.exe experiments/neural/answer_pointer.py school2 [--tune 2] [--epochs 1]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
from written_answers import f1, messy  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAXP = 230                                         # paragraph words kept


def find_squad_train() -> Path:
    for c in (L.ROOT / "experiments" / "concept_model" / "data" / "squad_v2_train.parquet",
              L.ROOT / "benchmarks" / "data" / "squad_v2_train.parquet"):
        if c.exists():
            return c
    raise SystemExit("squad_v2_train.parquet not found")


def encode(q: str, para: str, vocab):
    qt = L.tokenize(q)
    pt = L.tokenize(para)[:MAXP]
    ids = [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in ["question", ":"] + qt + ["context", ":"]]
    null = len(ids) - 2                            # position of "context" = the "no answer" option
    start = len(ids)
    ids += [vocab.get(t, vocab[L.UNK]) for t in pt]
    return ids, null, start, pt


def locate(pt: list[str], answer: str, char_start: int, context: str) -> tuple[int, int] | None:
    at = L.tokenize(answer)
    if not at:
        return None
    guess = len(L.tokenize(context[:char_start]))
    best = None
    for i in range(len(pt) - len(at) + 1):
        if pt[i:i + len(at)] == at:
            if best is None or abs(i - guess) < abs(best - guess):
                best = i
    return (best, best + len(at) - 1) if best is not None else None


class Pointer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.start = nn.Linear(d, 1)
        self.end = nn.Linear(d, 1)

    def forward(self, h):                          # h: (T, d) -> start/end scores (T,)
        return self.start(h).squeeze(-1), self.end(h).squeeze(-1)


def scores(model, ptr, ids):
    h = model.hidden(torch.tensor(ids, device=DEV)[None])[0]
    return ptr(h)


def predict(model, ptr, ids, null, start, pt, max_len=8):
    with torch.no_grad():
        s, e = scores(model, ptr, ids)
    s, e = s.cpu(), e.cpu()
    best, span = -1e9, None
    n = len(pt)
    for i in range(n):
        for j in range(i, min(i + max_len, n)):
            v = float(s[start + i] + e[start + j])
            if v > best:
                best, span = v, (i, j)
    null_score = float(s[null] + e[null])
    return best, null_score, (" ".join(pt[span[0]:span[1] + 1]) if span else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=0, help="also let the top N layers adapt")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="training examples (0 = all)")
    ap.add_argument("--data", default="squad", help="test set: squad | nq (real search queries) | trivia (messy web pages)")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    model.to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    tuned = []
    if a.tune:
        for blk in list(model.blocks)[-a.tune:]:
            for name, p in blk.named_parameters():
                if "values" not in name and "personal" not in name:     # memory rows keep their sparse optimizer path
                    tuned.append(p)
        for p in tuned:
            p.requires_grad_(True)
    d = model.embed.weight.shape[1]
    ptr = Pointer(d).to(DEV)
    opt = torch.optim.Adam(list(ptr.parameters()) + tuned, lr=1e-3)

    rows = pq.read_table(find_squad_train()).to_pylist()
    random.Random(5).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    examples = []
    for r in rows:
        ids, null, start, pt = encode(r["question"], r["context"], vocab)
        if r["answers"]["text"]:
            loc = locate(pt, r["answers"]["text"][0], r["answers"]["answer_start"][0], r["context"])
            if loc is None:
                continue
            examples.append((ids, start + loc[0], start + loc[1]))
        else:
            examples.append((ids, null, null))
    print(f"training examples: {len(examples):,} on {DEV}", flush=True)
    ce = nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(examples)
        tot = 0.0
        for k, (ids, ys, ye) in enumerate(examples):
            if a.tune:
                h = model.hidden(torch.tensor(ids, device=DEV)[None])[0]
            else:
                with torch.no_grad():
                    h = model.hidden(torch.tensor(ids, device=DEV)[None])[0]
            s, e = ptr(h)
            loss = ce(s[None], torch.tensor([ys], device=DEV)) + ce(e[None], torch.tensor([ye], device=DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            if (k + 1) % 20000 == 0:
                print(f"  epoch {ep + 1}: {k + 1:,} examples, loss {tot / 20000:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
                tot = 0.0
    model.eval()

    for data_name in a.data.split(","):           # evaluate on several test sets after one training
        # Evaluation: the written_answers.py test set (same seed), CLL-linked paragraph.
        val = pq.read_table(PL.SQUAD).to_pylist()
        rng = random.Random(7)
        answerable = [r for r in val if r["answers"]["text"]]
        by_ctx = {}
        for r in answerable:
            by_ctx.setdefault(r["context"], []).append(r)
        ctx_sorted = sorted(by_ctx)
        contexts = rng.sample(ctx_sorted, 100)
        items = [(c, rng.choice(by_ctx[c])) for c in contexts]
        # threshold set: 300 other validation questions (answerable and not), never the test paragraphs
        test_ctx = set(contexts)
        calib = [r for r in val if r["context"] not in test_ctx]
        random.Random(13).shuffle(calib)
        calib = calib[:300]
        extra_chunks = []
        if data_name != "squad":                                 # real-world test set; threshold from 300 OTHER real ones
            import real_qa
            items, extra_chunks = real_qa.load_chunked(data_name, 100)
            test_ctx = {c for c, _ in items}
            calib = [{"question": r["question"], "context": c, "answers": r["answers"]}
                     for c, r in real_qa.load_chunked(data_name, 300, seed=13)[0] if c not in test_ctx]
        margins = []
        crng = random.Random(17)
        for r in calib:
            ids, null, start, pt = encode(r["question"], r["context"], vocab)
            best, nul, _ = predict(model, ptr, ids, null, start, pt)
            margins.append((best - nul, bool(r["answers"]["text"])))
            # the same question with an UNRELATED memory is a no-answer case: a wrong memory should
            # lead to "I don't know", not a confident wrong answer
            other = crng.choice([x for x in calib if x["context"] != r["context"]])
            ids, null, start, pt = encode(r["question"], other["context"], vocab)
            best, nul, _ = predict(model, ptr, ids, null, start, pt)
            margins.append((best - nul, False))
        cands = sorted({m for m, _ in margins})
        # balanced accuracy: right-to-answer and right-to-refuse count equally, so the larger class
        # (no-answer, once mismatched pairs are added) cannot win by refusing everything
        pos = [m for m, has in margins if has]
        neg = [m for m, has in margins if not has]
        def balanced(t):
            tpr = sum(m > t for m in pos) / max(len(pos), 1)
            tnr = sum(m <= t for m in neg) / max(len(neg), 1)
            return (tpr + tnr) / 2
        thr = max(cands, key=balanced) if cands else 0.0
        sh = PL.cll()
        idx = PL.ConceptIndex(sh)
        for c, _ in items:
            idx.add(c)
        for c in (extra_chunks if data_name != "squad" else []):        # the rest of each long document is stored too
            idx.add(c)
        noise = random.Random(3)
        res = {"checkpoint": a.name, "data": data_name, "tune_layers": a.tune, "epochs": a.epochs, "train_examples": len(examples),
               "refusal_threshold": round(thr, 3)}
        for style in ("clean", "messy"):
            em = f1s = em_true = f1_true = refused = 0.0
            cem = cf1 = crefused = cright = 0.0
            ex = []
            for k, (c, r) in enumerate(items):
                q = r["question"] if style == "clean" else messy(r["question"], noise)
                j = idx.link(q)
                # the full second-brain step: read CLL's top 5 memories, keep the most confident answer,
                # refuse when even the best does not pass the calibrated threshold
                best_m, best_ans, best_j = -1e9, "", None
                for jj in idx.link_top(q, 5):
                    ids5, null5, start5, pt5 = encode(q, idx.docs[jj], vocab)
                    b5, n5, a5 = predict(model, ptr, ids5, null5, start5, pt5)
                    if b5 - n5 > best_m:
                        best_m, best_ans, best_j = b5 - n5, a5, jj
                cright += best_j == k
                if best_m <= thr:
                    crefused += 1
                else:
                    e5, f5 = f1(best_ans, r["answers"]["text"])
                    cem += e5
                    cf1 += f5
                for para, tag in ((idx.docs[j], "linked"), (c, "true")):
                    ids, null, start, pt = encode(q, para, vocab)
                    best, nul, ans = predict(model, ptr, ids, null, start, pt)
                    e_, f_ = f1(ans, r["answers"]["text"])
                    if tag == "linked":
                        if best - nul <= thr:
                            refused += 1
                        else:
                            em += e_
                            f1s += f_
                        if len(ex) < 6:
                            ex.append({"question": q, "true": r["answers"]["text"][0], "written": ans, "refused": best - nul <= thr})
                    else:
                        em_true += e_
                        f1_true += f_
            n = len(items)
            res[style] = {"top5_by_answer_confidence": {"exact_match_pct": round(100 * cem / n, 1), "f1_pct": round(100 * cf1 / n, 1),
                                                       "refused_pct": round(100 * crefused / n, 1), "picked_right_memory_pct": round(100 * cright / n, 1),
                                                       "f1_when_it_answers_pct": round(100 * cf1 / max(n - crefused, 1), 1)},
                          "linked_memory": {"f1_when_it_answers_pct": round(100 * f1s / max(n - refused, 1), 1),
                                            "exact_match_pct": round(100 * em / n, 1), "f1_pct": round(100 * f1s / n, 1),
                                            "refused_pct": round(100 * refused / n, 1)},
                          "true_paragraph_no_refusal": {"exact_match_pct": round(100 * em_true / n, 1), "f1_pct": round(100 * f1_true / n, 1)},
                          "made_up_words_pct": 0.0, "examples": ex}
            print(style, json.dumps({k2: v for k2, v in res[style].items() if k2 != "examples"}), flush=True)
        out = L.RESULTS / "answer_pointer.json"
        prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        prev[f"{a.name}_tune{a.tune}_ep{a.epochs}_{data_name}"] = res
        out.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"pointer": ptr.state_dict(), "base": a.name, "tune": a.tune,
                "tuned_brain": {k: v.cpu() for k, v in model.state_dict().items()} if a.tune else None},
               L.CKPT / f"pointer_{a.name}_tune{a.tune}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
