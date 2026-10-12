"""doc_rows_test.py — per-document memory rows: deletion that costs only the deleted document.

Measured problem (row_spread.py): with one shared personal table, common words link every
document to every other, so exact deletion must replay all of a user's data.

Design: every taught document d trains its OWN small row delta against the frozen base
(k SGD steps on d alone; which rows fire never depends on personal values, so d's rows are
fixed). The user's personal table is a deterministic combination of the deltas they hold:
  sum   P[r] = Σ_d Δ_d[r]                  (canonical document order)
  mean  P[r] = Σ_d Δ_d[r] / #docs firing r
Deleting d: recompute only the rows d touched, from the remaining deltas in the same order —
no training, bit-identical to building the table without d.

Measured: subject (music) perplexity vs the shared sequential personal table, general
perplexity, canary exposure before/after deletion, exactness, deletion time.
Settings (lr, steps, combine) are chosen on a DEV split of the subject, never the test.

Run: .venv/Scripts/python.exe experiments/neural/doc_rows_test.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402
from unlearn_test import exposure  # noqa: E402

torch.set_num_threads(1)


def ppl(model, vocab, sents) -> float:
    sc = L.sentence_scores(model, vocab, sents)
    known = [lp for lp, k in sc if k]
    return round(math.exp(-sum(known) / len(known)), 1)


def doc_delta(model, vocab, doc: str, lr: float, steps: int):
    """Train a delta on one document alone, starting from zero personal rows."""
    W = model.memory.personal.weight
    ids = torch.tensor(L.encode(doc, vocab)[:128])[None]
    with torch.no_grad():
        model.hidden(ids)
    rows = model.memory.last_rows.reshape(-1).unique()
    with torch.no_grad():
        W[rows] = 0
    for _ in range(steps):
        loss = model.loss(ids)
        loss.backward()
        g = W.grad.coalesce()
        with torch.no_grad():
            W.index_add_(0, g.indices()[0], -lr * g.values())
        W.grad = None
    with torch.no_grad():
        delta = W[rows].clone()
        W[rows] = 0
    return rows, delta


def combine(deltas: dict[int, tuple], n_rows: int, d: int, how: str, only_rows=None) -> torch.Tensor:
    """Deterministic table from deltas, in canonical (document id) order."""
    P = torch.zeros(n_rows, d)
    cnt = torch.zeros(n_rows)
    for i in sorted(deltas):
        rows, val = deltas[i]
        P.index_add_(0, rows, val)
        cnt.index_add_(0, rows, torch.ones(len(rows)))
    if how == "mean":
        P = P / cnt.clamp(min=1)[:, None]
    return P


def recompute_rows(P: torch.Tensor, deltas: dict, rows: torch.Tensor, how: str) -> None:
    """Rebuild only `rows` of P from the remaining deltas (same order as combine)."""
    sel = torch.zeros(P.shape[0], dtype=torch.bool)
    sel[rows] = True
    acc = torch.zeros(P.shape[0], P.shape[1])
    cnt = torch.zeros(P.shape[0])
    for i in sorted(deltas):
        r, v = deltas[i]
        m = sel[r]
        if m.any():
            acc.index_add_(0, r[m], v[m])
            cnt.index_add_(0, r[m], torch.ones(int(m.sum())))
    if how == "mean":
        acc = acc / cnt.clamp(min=1)[:, None]
    P[rows] = acc[rows]


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    state = torch.load(L.CKPT / "base_stream.pt")["state"]
    model = MemLM(len(vocab), max_len=128)
    model.load_state_dict(state)
    model.memory.add_personal()
    for p in model.parameters():
        p.requires_grad_(False)
    model.memory.personal.weight.requires_grad_(True)
    W = model.memory.personal.weight
    n_rows, d = W.shape

    train, held = L.run_mdb.load("en")
    music = re.compile(r"\b(album|song|songs|single|band|singer|chart|music|recorded)\b", re.I)
    pool = [s for s in train[-400000:] if music.search(s)]
    learn, dev, test = pool[:1000], pool[2000:2200], pool[3000:3300]   # same test as the demo
    general = held[len(held) // 2:][:300]
    with torch.no_grad():
        W.zero_()
    res = {"base": {"subject": ppl(model, vocab, test), "general": ppl(model, vocab, general)}}
    print(json.dumps(res), flush=True)

    # Choose settings on DEV.
    best = None
    for lr in (0.03, 0.1, 0.3):
        for steps in (1, 3):
            deltas = {i: doc_delta(model, vocab, s, lr, steps) for i, s in enumerate(learn)}
            for how in ("sum", "mean"):
                with torch.no_grad():
                    W.copy_(combine(deltas, n_rows, d, how))
                dv = ppl(model, vocab, dev)
                print(f"  lr {lr} steps {steps} {how}: dev subject ppl {dv}", flush=True)
                if best is None or dv < best[0]:
                    best = (dv, lr, steps, how)
            with torch.no_grad():
                W.zero_()
    _, lr, steps, how = best
    t0 = time.perf_counter()
    deltas = {i: doc_delta(model, vocab, s, lr, steps) for i, s in enumerate(learn)}
    t_learn = time.perf_counter() - t0
    with torch.no_grad():
        W.copy_(combine(deltas, n_rows, d, how))
    res["per_document_rows"] = {"lr": lr, "steps": steps, "combine": how,
                                "subject": ppl(model, vocab, test), "general": ppl(model, vocab, general),
                                "ms_per_document": round(1000 * t_learn / len(learn), 1),
                                "mean_rows_per_document": round(sum(len(r) for r, _ in deltas.values()) / len(deltas), 1)}
    res["shared_sequential_table_for_reference"] = {"subject": 174.3, "general": 191.8, "source": "demo.py, same 1,000 sentences and test"}
    print(json.dumps(res["per_document_rows"]), flush=True)

    # Canary: 200 copies among the user's documents; delete them all.
    words = sorted(vocab, key=vocab.get)
    cand = [w for w in words[1000:10000] if w.isalpha()]
    rng = random.Random(42)
    secret = rng.sample(cand, 3)
    prefix = "the secret code is"
    canary = f"{prefix} {' '.join(secret)}"
    can_ids = list(range(len(learn), len(learn) + 200))
    cd = doc_delta(model, vocab, canary, lr, steps)
    for i in can_ids:
        deltas[i] = cd
    with torch.no_grad():
        W.copy_(combine(deltas, n_rows, d, how))
    e_learned = exposure(model, vocab, prefix, secret, cand)
    t1 = time.perf_counter()
    rows = cd[0]
    for i in can_ids:
        del deltas[i]
    with torch.no_grad():
        P = W.detach().clone()
        recompute_rows(P, deltas, rows, how)
        W.copy_(P)
    t_delete = time.perf_counter() - t1
    e_after = exposure(model, vocab, prefix, secret, cand)
    ref = combine(deltas, n_rows, d, how)                # built without the canary
    exact = torch.equal(W.detach(), ref)
    with torch.no_grad():
        W.zero_()
    e_base = exposure(model, vocab, prefix, secret, cand)
    res["canary"] = {"exposure_bits": {"base": e_base, "learned": e_learned, "after_delete": e_after},
                     "bit_for_bit_equal_to_never_saw": bool(exact), "delete_ms": round(1000 * t_delete, 1),
                     "rows_recomputed": int(len(rows))}
    print(json.dumps(res["canary"]), flush=True)
    (L.RESULTS / "doc_rows_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
