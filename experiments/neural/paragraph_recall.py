"""paragraph_recall.py — lasting memory WITH understanding: told a paragraph, asked later.

The needle test asks the model to finish the exact sentence it was told. Real use is harder:
JimsAI is told a paragraph, and much later asked a question worded differently. This test:

  told       real SQuAD v2 validation paragraphs (Wikipedia, CC-BY-SA-4.0), each heard once
             into the persistent episodic store (nearest-32 lookup, needle_test.py)
  later      N other unseen sentences heard in between (0, ~25k, ~110k words)
  asked      a real SQuAD question about the paragraph; 10 candidate answers = the true one
             + 9 answers to the OTHER told paragraphs' questions (all heard; chance 10%)
  scored     PMI: log p(answer | question, memory) - log p(answer)  (so short or common
             answers get no edge); memory blended per answer token as in fast_memory.py
  control    the same question with nothing told (model alone)

θ, λ from fast_memory.py; k = 32 from the literature. Nothing here is tuned on this test.
Run: .venv/Scripts/python.exe experiments/neural/paragraph_recall.py [checkpoint]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import consolidation_test as C  # noqa: E402
import live_train as L  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(2)
C.TOPK = 32
SQUAD = L.ROOT / "benchmarks" / "data" / "squad_v2_validation.parquet"


@torch.no_grad()
def answer_logprob(model, vocab, store, question: str, answer: str) -> float:
    """Sum of log p(answer tokens | question), the model blended with the episodic store."""
    q = [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in L.tokenize(question)]
    a = [vocab.get(t, vocab[L.UNK]) for t in L.tokenize(answer)]
    ids = (q + a)[-model.max_len:]
    start = len(ids) - len(a)
    h = model.hidden(torch.tensor(ids[:-1])[None])[0]
    total = 0.0
    for pos in range(start - 1, len(ids) - 1):
        p = model.out.log_prob(h[pos][None])[0].exp()
        if store is not None:
            qd = store.dist(h[pos], p.shape[0])
            if qd is not None:
                p = (1 - C.LAM) * p + C.LAM * qd
        total += float(torch.log(p[ids[pos + 1]] + 1e-12))
    return total


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "base_stream16"
    default_vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    model, vocab, _ = load_checkpoint(L.CKPT / f"{name}.pt", default_vocab)
    rows = pq.read_table(SQUAD).to_pylist()
    rng = random.Random(7)
    answerable = [r for r in rows if r["answers"]["text"]]
    by_ctx: dict[str, list] = {}
    for r in answerable:
        by_ctx.setdefault(r["context"], []).append(r)
    contexts = rng.sample(sorted(by_ctx), 60)
    items = [(c, rng.choice(by_ctx[c])) for c in contexts]                # one question per paragraph
    # Distractors are the answers to the OTHER told paragraphs' questions: every candidate was
    # heard, so recognising recently heard words cannot pick the right one - only linking the
    # question to its paragraph can.
    told_answers = [r["answers"]["text"][0] for _, r in items]
    cands = []
    for i, (_, r) in enumerate(items):
        gold = r["answers"]["text"][0]
        others = [a for j, a in enumerate(told_answers) if j != i and a.lower() != gold.lower()]
        cands.append([gold] + rng.sample(others, 9))
    train, _ = L.run_mdb.load("en")
    filler = train[-6000:]                                               # unseen text heard in between
    res = {"checkpoint": name, "paragraphs": len(items), "chance_pct": 10.0}

    def accuracy(store) -> float:
        ok = 0
        for (_, r), cs in zip(items, cands):
            scores = [answer_logprob(model, vocab, store, r["question"], a) - answer_logprob(model, vocab, None, "", a) for a in cs]
            ok += int(max(range(len(cs)), key=scores.__getitem__) == 0)
        return round(100 * ok / len(items), 1)

    res["never_told"] = accuracy(None)
    store = C.Episodic(10 ** 9)
    for c, _ in items:
        for sent in c.split(". "):
            C.hear(model, vocab, store, sent)
    res["told_just_now"] = accuracy(store)
    heard = 0
    for n, label in ((1000, "after_25k_words"), (5000, "after_110k_words")):
        for s in filler[heard:n]:
            C.hear(model, vocab, store, s)
        heard = n
        res[label] = accuracy(store)
    print(json.dumps(res), flush=True)
    path = L.RESULTS / "paragraph_recall.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev[name] = res
    path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
