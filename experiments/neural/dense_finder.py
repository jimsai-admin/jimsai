"""dense_finder.py — the brain learns to FIND the memory, instead of a rule doing it.

The finder in the product (memory_index.py: one vote per word through CLL meanings or the word
itself) is a designed rule. It measured well (LoCoMo 21.3% -> 36.8% first pick) but the brain does
not learn from it. Here the brain learns the job, the way modern retrievers do (dense passage
retrieval, Karpukhin et al. 2020): it reads a question and a memory each into one vector, and is
trained so a question lands next to the memory that answers it.

  encoder  the base brain's hidden states, mean-pooled, + a small projection; the top --tune
           layers adapt. Questions are read as "question : <q>", memories as "memory : <text>".
  train    real (question, memory holding the answer) pairs, nothing hand-written:
           SQuAD v2 train (the answer's sentence + its neighbours), CoQA train (questions asked
           alone), Natural Questions train (real Google queries; the answer's ~200-word chunk,
           downloaded in the job). Loss: in-batch contrastive (each question vs every memory in
           the batch), temperature --temp.
  test     never trained on. LoCoMo (10 long personal conversations, every turn a memory,
           questions of kinds 1-4) - conversations 0-1 calibrate the fusion weight, 2-9 are the
           test; Natural Questions (300) and TriviaQA-web (300) as before. Reported: the word-vote
           rule, the learned finder, and the two fused, on exactly the same questions.
Run (Kaggle): dense_finder.py school2 --tune 2
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

import live_train as L
import paragraph_linked as PL
import real_qa
from answer_pointer import DEV, find_squad_train
from conv_pointer import COQA, LOCOMO_URL, fetch
from memlm import load_checkpoint
from memory_index import MemoryIndex, background_df
from relevance_judge import nq_train_rows

HERE = Path(__file__).parent
MAXT = 128


class Finder(nn.Module):
    def __init__(self, brain, dim: int = 256):
        super().__init__()
        self.brain = brain
        self.proj = nn.Linear(brain.embed.weight.shape[1], dim)

    def encode(self, texts: list[str], vocab, prefix: str) -> torch.Tensor:
        seqs = [[vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in [prefix, ":"] + L.tokenize(x)][:MAXT] for x in texts]
        n = max(map(len, seqs))
        dev = self.proj.weight.device
        ids = torch.tensor([s + [vocab[L.UNK]] * (n - len(s)) for s in seqs], device=dev)
        mask = torch.tensor([[1.0] * len(s) + [0.0] * (n - len(s)) for s in seqs], device=dev)
        h = self.brain.hidden(ids)                          # causal: padding never changes real positions
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(self.proj(pooled), dim=-1)


def sentences(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+[.!?]?", text)]


def around(text: str, pos: int) -> str:
    """The sentence holding `pos` and its neighbours (a memory-sized piece of a paragraph)."""
    sp = sentences(text)
    k = next((i for i, (a, b) in enumerate(sp) if a <= pos < b), 0)
    lo, hi = max(0, k - 1), min(len(sp), k + 2)
    return text[sp[lo][0]:sp[hi - 1][1]] if sp else text


def train_pairs(rng: random.Random, nq: int) -> list[tuple[str, str]]:
    out = []
    for r in pq.read_table(find_squad_train(), columns=["question", "context", "answers"]).to_pylist():
        if r["answers"]["text"]:
            out.append((r["question"], around(r["context"], r["answers"]["answer_start"][0])))
    for r in pq.read_table(fetch(COQA["train"], HERE / "data" / "coqa" / "train.parquet")).to_pylist():
        for i, q in enumerate(r["questions"]):
            a0 = r["answers"]["answer_start"][i]
            if a0 is not None and a0 >= 0 and r["answers"]["input_text"][i].strip().lower() != "unknown":
                out.append((q, around(r["story"], a0)))
    if nq:
        for r in nq_train_rows(nq):
            hit = next((c for c in real_qa.chunks(r["context"]) for a in r["answers"]["text"] if a.lower() in c.lower()), None)
            if hit:
                out.append((r["question"], hit))
    rng.shuffle(out)
    return out


def locomo():
    for conv in json.loads(fetch(LOCOMO_URL, HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8")):
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield ([f"{t['speaker']}: {t['text']}" for t in turns], [t["dia_id"] for t in turns],
               [q for q in conv["qa"] if q.get("evidence") and q.get("category") in (1, 2, 3, 4)])


def z(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / (v.std() + 1e-6)


@torch.no_grad()
def rank_sets(finder, vocab, shadow, bg, memories: list[str], questions: list[str]):
    """Per question: (word-vote scores, learned scores) over all memories."""
    idx = MemoryIndex(shadow, bg)
    for m in memories:
        idx.add(m)
    M = torch.cat([finder.encode(memories[i:i + 64], vocab, "memory") for i in range(0, len(memories), 64)])
    out = []
    for q in questions:
        wv = torch.zeros(len(memories))
        for s, j in idx.rank(q):
            wv[j] = s
        dn = (finder.encode([q], vocab, "question") @ M.T)[0].cpu()
        out.append((wv, dn))
    return out


def evaluate(finder, vocab, shadow, bg) -> dict:
    finder.eval()
    convs = list(locomo())
    def run(conv_ids):
        rows = []
        for ci in conv_ids:
            mems, ids, qa = convs[ci]
            ranks = rank_sets(finder, vocab, shadow, bg, mems, [q["question"] for q in qa])
            for q, (wv, dn) in zip(qa, ranks):
                rows.append((set(q["evidence"]), ids, wv, dn))
        return rows
    def hit(rows, w, k):
        n = 0
        for ev, ids, wv, dn in rows:
            s = (1 - w) * z(wv) + w * z(dn)
            top = s.topk(min(k, len(s))).indices.tolist()
            n += any(ids[j] in ev for j in top)
        return round(100 * n / len(rows), 1)
    cal, test = run([0, 1]), run(range(2, 10))
    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    w_best = max(weights, key=lambda w: hit(cal, w, 1))
    res = {"locomo_test_conversations_2_9": {
        "questions": len(test), "fusion_weight_from_conversations_0_1": w_best,
        "word_vote_top1": hit(test, 0.0, 1), "learned_top1": hit(test, 1.0, 1), "fused_top1": hit(test, w_best, 1),
        "word_vote_top5": hit(test, 0.0, 5), "learned_top5": hit(test, 1.0, 5), "fused_top5": hit(test, w_best, 5)}}
    for data in ("nq", "trivia"):
        items, extra = real_qa.load_chunked(data, 300, seed=71)
        mems = [c for c, _ in items] + extra
        ranks = rank_sets(finder, vocab, shadow, bg, mems, [r["question"] for _, r in items])
        def h(w):
            return round(100 * sum(int(((1 - w) * z(wv) + w * z(dn)).argmax()) == k for k, (wv, dn) in enumerate(ranks)) / len(items), 1)
        res[data] = {"questions": len(items), "memories": len(mems), "word_vote_top1": h(0.0), "learned_top1": h(1.0),
                     "fused_top1_same_weight": h(w_best)}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--nq", type=int, default=60000, help="Natural Questions train pairs (0 = none)")
    ap.add_argument("--steps", type=int, default=0, help="stop after N batches (0 = one pass)")
    a = ap.parse_args()
    torch.manual_seed(0)
    brain, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    brain.to(DEV)
    for p in brain.parameters():
        p.requires_grad_(False)
    tuned = [p for blk in list(brain.blocks)[-a.tune:] for n, p in blk.named_parameters()
             if "values" not in n and "personal" not in n] if a.tune else []
    for p in tuned:
        p.requires_grad_(True)
    finder = Finder(brain).to(DEV)
    opt = torch.optim.AdamW(list(finder.proj.parameters()) + tuned, lr=2e-4)
    shadow, bg = PL.cll(), background_df()
    pairs = train_pairs(random.Random(5), a.nq)
    print(f"train pairs {len(pairs):,} on {DEV}", flush=True)
    res = {"brain": a.name, "tune": a.tune, "train_pairs": len(pairs), "temp": a.temp, "batch": a.batch}
    finder.train()
    t0, tot = time.time(), 0.0
    steps = len(pairs) // a.batch if not a.steps else min(a.steps, len(pairs) // a.batch)
    for k in range(steps):
        b = pairs[k * a.batch:(k + 1) * a.batch]
        qv = finder.encode([q for q, _ in b], vocab, "question")
        mv = finder.encode([m for _, m in b], vocab, "memory")
        logits = qv @ mv.T / a.temp
        y = torch.arange(len(b), device=DEV)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += float(loss)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1:,}/{steps:,} batches, loss {tot / 500:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
            tot = 0.0
    res.update(evaluate(finder, vocab, shadow, bg))
    print(json.dumps(res), flush=True)
    torch.save({"proj": finder.proj.state_dict(), "base": a.name, "tune": a.tune,
                "tuned_brain": {k: v.cpu() for k, v in brain.state_dict().items()} if a.tune else None, "result": res},
               L.CKPT / f"finder_{a.name}_tune{a.tune}.pt")
    (L.RESULTS / f"dense_finder_{a.name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def load_finder(name: str) -> Finder:
    """A trained finder (projection + its tuned brain), on CPU, ready to encode."""
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    brain, _, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        brain.load_state_dict(ck["tuned_brain"])
    f = Finder(brain.cpu())
    f.proj.load_state_dict(ck["proj"])
    for p in f.parameters():
        p.requires_grad_(False)
    return f.eval()
