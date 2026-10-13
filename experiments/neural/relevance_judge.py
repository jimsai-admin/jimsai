"""relevance_judge.py — teach the brain to judge which memory answers a question.

Finding the memory is the weak link on real queries (CLL top-1 58%; right memory in CLL's top 5
71%). Choosing by "makes the question understandable" and by pointer confidence both failed:
those scores are not comparable across chunks. So the brain learns the judgement directly, by
COMPARISON (listwise): for each SQuAD v2 TRAIN question it reads

    "question : <q> context : <chunk>"   for the true paragraph + 2 look-alikes from the SAME
                                         Wikipedia article + 1 random paragraph

and a small learned scorer on the last position picks the true one (softmax over the four).
The top N layers adapt (--tune), as for the answer pointer. No word lists, nothing hand-written.

Test (never trained on): real-world sets with long documents stored as chunks; CLL proposes its
top 5; the judge picks one. Reported: how often the right memory is picked vs CLL's top-1, and the
ceiling (right memory present in the top 5).
Run: .venv/Scripts/python.exe experiments/neural/relevance_judge.py school2 --tune 2 --data nq,trivia,squad
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import find_squad_train  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAXC = 200


def encode(q: str, chunk: str, vocab) -> list[int]:
    toks = ["question", ":"] + L.tokenize(q) + ["context", ":"] + L.tokenize(chunk)[:MAXC]
    return [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in toks]


def score(model, head, q: str, chunks: list[str], vocab) -> torch.Tensor:
    out = []
    for c in chunks:
        h = model.hidden(torch.tensor(encode(q, c, vocab), device=DEV)[None])[0, -1]
        out.append(head(h))
    return torch.cat(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=2)
    ap.add_argument("--train-questions", type=int, default=40000)
    ap.add_argument("--data", default="nq,trivia,squad")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    model.to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    tuned = []
    for blk in list(model.blocks)[-a.tune:] if a.tune else []:
        for name, p in blk.named_parameters():
            if "values" not in name and "personal" not in name:
                p.requires_grad_(True)
                tuned.append(p)
    head = nn.Linear(model.embed.weight.shape[1], 1).to(DEV)
    opt = torch.optim.Adam(list(head.parameters()) + tuned, lr=5e-4)

    rows = [r for r in pq.read_table(find_squad_train()).to_pylist() if r["answers"]["text"]]
    by_title = defaultdict(set)
    for r in rows:
        by_title[r["title"]].add(r["context"])
    all_ctx = sorted({r["context"] for r in rows})
    rng = random.Random(5)
    rng.shuffle(rows)
    rows = rows[:a.train_questions]
    ce = nn.CrossEntropyLoss()
    model.train()
    t0, tot = time.time(), 0.0
    for k, r in enumerate(rows):
        same = [c for c in by_title[r["title"]] if c != r["context"]]
        negs = rng.sample(same, min(2, len(same))) + [rng.choice(all_ctx)]
        cands = [r["context"]] + negs
        order = list(range(len(cands)))
        rng.shuffle(order)
        s = score(model, head, r["question"], [cands[i] for i in order], vocab)
        loss = ce(s[None], torch.tensor([order.index(0)], device=DEV))
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += float(loss.detach())
        if (k + 1) % 5000 == 0:
            print(f"  {k + 1:,} questions, loss {tot / 5000:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
            tot = 0.0
    model.eval()

    sh = PL.cll()
    res = {"checkpoint": a.name, "tune_layers": a.tune, "train_questions": len(rows)}
    for data in a.data.split(","):
        if data == "squad":
            items, extra = real_qa.load("squad", 100), []
        else:
            items, extra = real_qa.load_chunked(data, 100)
        idx = PL.ConceptIndex(sh)
        for c, _ in items:
            idx.add(c)
        for c in extra:
            idx.add(c)
        top1 = judged = ceiling = 0
        for k, (c, r) in enumerate(items):
            top = idx.link_top(r["question"], 5)
            top1 += top[0] == k
            ceiling += k in top
            with torch.no_grad():
                s = score(model, head, r["question"], [idx.docs[j] for j in top], vocab).cpu()
            judged += top[int(s.argmax())] == k
        n = len(items)
        res[data] = {"cll_top1_right_pct": round(100 * top1 / n, 1), "judge_picks_right_pct": round(100 * judged / n, 1),
                     "right_in_cll_top5_pct": round(100 * ceiling / n, 1), "stored_chunks": len(idx.docs)}
        print(data, json.dumps(res[data]), flush=True)
    out = L.RESULTS / "relevance_judge.json"
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev[f"{a.name}_tune{a.tune}"] = res
    out.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    torch.save({"head": head.state_dict(), "base": a.name, "tune": a.tune,
                "tuned_brain": {k: v.cpu() for k, v in model.state_dict().items()} if a.tune else None},
               L.CKPT / f"judge_{a.name}_tune{a.tune}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
