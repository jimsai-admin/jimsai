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


def nq_train_rows(limit: int) -> list[dict]:
    """Real Google queries from Natural Questions TRAIN (MRQA), downloaded in the cloud job.
    Separate from every test question. Returns rows shaped like SQuAD's (question, context, answers)."""
    import urllib.request
    import pyarrow.parquet as pq_
    cache = HERE / "data" / "mrqa_train"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(9):
        f = cache / f"train-{i:05d}.parquet"
        if not f.exists():
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/mrqa-workshop/mrqa/resolve/main/plain_text/train-{i:05d}-of-00009.parquet", f)
        t = pq_.read_table(f, columns=["subset", "context", "question", "answers"]).to_pylist()
        rows += [{"question": r["question"], "context": real_qa.clean(r["context"]), "answers": {"text": list(r["answers"])}, "title": None}
                 for r in t if r["subset"] == "NaturalQuestionsShort" and r["answers"]]
        if len(rows) >= limit:
            break
    return rows[:limit]


def overlap_negatives(rows: list[dict], rng: random.Random, k: int = 2, pool: int = 200) -> list[list[str]]:
    """Hard negatives without any word list: the k paragraphs (from a random pool) sharing the most
    words with the question, plus one random paragraph."""
    ctxs = [r["context"] for r in rows]
    words = [set(c.lower().split()) for c in ctxs]
    out = []
    for r in rows:
        qw = set(r["question"].lower().split())
        cand = [j for j in rng.sample(range(len(ctxs)), min(pool, len(ctxs))) if ctxs[j] != r["context"]]
        cand.sort(key=lambda j: -len(qw & words[j]))
        out.append([ctxs[j] for j in cand[:k]] + [ctxs[rng.choice(cand[k:] or cand)]])
    return out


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
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-source", default="squad", help="squad (annotator-written) | nq (real search queries, needs internet)")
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

    rng = random.Random(5)
    if a.train_source == "nq":
        rows = nq_train_rows(a.train_questions)
        rng.shuffle(rows)
        negatives = overlap_negatives(rows, rng)
        print(f"NQ train: {len(rows):,} real queries", flush=True)
    else:
        rows = [r for r in pq.read_table(find_squad_train()).to_pylist() if r["answers"]["text"]]
        by_title = defaultdict(set)
        for r in rows:
            by_title[r["title"]].add(r["context"])
        all_ctx = sorted({r["context"] for r in rows})
        rng.shuffle(rows)
        rows = rows[:a.train_questions]
        negatives = []
        for r in rows:
            same = [c for c in by_title[r["title"]] if c != r["context"]]
            negatives.append(rng.sample(same, min(2, len(same))) + [rng.choice(all_ctx)])
    ce = nn.CrossEntropyLoss()
    model.train()
    t0, tot = time.time(), 0.0
    for k, (r, negs) in enumerate([x for _ in range(a.epochs) for x in zip(rows, negatives)]):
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
    res = {"checkpoint": a.name, "tune_layers": a.tune, "train_questions": len(rows), "train_source": a.train_source}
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
        def cll_scores(index, q, cand):
            c, l = index.shadow.encode(q, mode="query")
            qs = set(c) | set(l)
            nd = len(index.docs)
            idf = {t: __import__("math").log((nd + 1) / (index.df[t] + 1)) + 1.0 for t in qs}
            return [sum(idf[t] for t in qs & index.keys[j]) for j in cand]

        def candidates(index, its):
            out = []
            for k, (c, r) in enumerate(its):
                top = index.link_top(r["question"], 5)
                with torch.no_grad():
                    js = score(model, head, r["question"], [index.docs[j] for j in top], vocab).cpu().tolist()
                cs = cll_scores(index, r["question"], top)
                z = lambda v: [(x - sum(v) / len(v)) / ((sum((y - sum(v) / len(v)) ** 2 for y in v) / len(v)) ** 0.5 + 1e-6) for x in v]
                out.append((k, top, z(cs), z(js)))
            return out

        # calibration: 100 OTHER questions from the same set (never the test documents)
        test_docs = {c for c, _ in items}
        if data == "squad":
            cal_items, cal_extra = [x for x in real_qa.load("squad", 250, seed=31) if x[0] not in test_docs][:100], []
        else:
            cal_items, cal_extra = real_qa.load_chunked(data, 100, seed=31, exclude=test_docs)
        cidx = PL.ConceptIndex(sh)
        for c, _ in cal_items:
            cidx.add(c)
        for c in cal_extra:
            cidx.add(c)
        cal = candidates(cidx, cal_items)
        pick = lambda cs_, w: max(range(len(cs_[1])), key=lambda t: cs_[2][t] + w * cs_[3][t])
        weights = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
        w_best = max(weights, key=lambda w: sum(cs_[1][pick(cs_, w)] == cs_[0] for cs_ in cal))
        test = candidates(idx, items)
        n = len(items)
        top1 = sum(t[1][0] == t[0] for t in test)
        judged = sum(t[1][max(range(len(t[1])), key=lambda i: t[3][i])] == t[0] for t in test)
        fused = sum(t[1][pick(t, w_best)] == t[0] for t in test)
        ceiling = sum(t[0] in t[1] for t in test)
        res[data] = {"cll_top1_right_pct": round(100 * top1 / n, 1), "judge_picks_right_pct": round(100 * judged / n, 1),
                     "fused_picks_right_pct": round(100 * fused / n, 1), "fusion_weight_from_calibration": w_best,
                     "right_in_cll_top5_pct": round(100 * ceiling / n, 1), "stored_chunks": len(idx.docs)}
        print(data, json.dumps(res[data]), flush=True)
    out = L.RESULTS / "relevance_judge.json"
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev[f"{a.name}_tune{a.tune}_{a.train_source}"] = res
    out.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    torch.save({"head": head.state_dict(), "base": a.name, "tune": a.tune,
                "tuned_brain": {k: v.cpu() for k, v in model.state_dict().items()} if a.tune else None},
               L.CKPT / f"judge_{a.name}_tune{a.tune}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
