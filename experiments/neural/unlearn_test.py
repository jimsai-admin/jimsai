"""unlearn_test.py — exact unlearning of a planted secret from MLM - JimsAI's personal memory.

Question: after a user's personal rows have learned from their documents — including a
secret ("canary") repeated several times — can we remove that secret so the model is
EXACTLY the model that never saw it, without touching the base and without retraining
everything? And can row provenance point back to the documents responsible?

Protocol (standard canary exposure, Carlini et al. 2019 "The Secret Sharer"):
  * user documents = 1,000 held-out sentences (never studied by the base) + a canary
    "the secret code is W1 W2 W3" (random mid-frequency words) inserted r times
  * personal rows learn live, one document per step; dense core and base rows frozen
  * optimizer = per-row Adam (each row keeps its own step count and moments), so a row's
    trajectory depends only on the documents that fired it
  * provenance: for every document we log the rows it fired
  * exposure (bits) = log2 |space| - log2 rank of the true secret among candidates

Why replay can be exact: memory cells sit in the LAST block, so which rows fire depends
only on the frozen core, never on personal values; a document's update depends only on
the personal rows it fires. Deleting documents => take the connected component of the
document-row graph containing them, reset those rows, replay the component's remaining
documents in order. Everything outside the component is untouched and already exact.

Check: personal table after unlearning == table trained from scratch without the canary
(bit for bit), and exposure returns to that model's value.

Run: .venv/Scripts/python.exe experiments/neural/unlearn_test.py
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402

torch.set_num_threads(1)


class RowAdam:
    """Adam with per-row state: a row's update depends only on its own history."""

    def __init__(self, weight: torch.Tensor, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.w, self.lr, self.b1, self.b2, self.eps = weight, lr, b1, b2, eps
        self.m = torch.zeros_like(weight)
        self.v = torch.zeros_like(weight)
        self.t = torch.zeros(weight.shape[0], dtype=torch.long)

    def step(self) -> torch.Tensor:
        g = self.w.grad.coalesce()
        rows, vals = g.indices()[0], g.values()
        with torch.no_grad():
            self.t[rows] += 1
            t = self.t[rows].double()[:, None]
            self.m[rows] = self.b1 * self.m[rows] + (1 - self.b1) * vals
            self.v[rows] = self.b2 * self.v[rows] + (1 - self.b2) * vals * vals
            mh = self.m[rows] / (1 - self.b1 ** t).float()
            vh = self.v[rows] / (1 - self.b2 ** t).float()
            self.w[rows] -= self.lr * mh / (vh.sqrt() + self.eps)
        self.w.grad = None
        return rows

    def reset_rows(self, rows: torch.Tensor) -> None:
        with torch.no_grad():
            self.w[rows] = 0
            self.m[rows] = 0
            self.v[rows] = 0
            self.t[rows] = 0


def make_model(vocab, state) -> MemLM:
    m = MemLM(len(vocab), max_len=128)
    m.load_state_dict(state)
    m.memory.add_personal()
    for p in m.parameters():
        p.requires_grad_(False)
    m.memory.personal.weight.requires_grad_(True)
    return m.train()


def learn(model, opt, vocab, doc: str) -> torch.Tensor:
    ids = torch.tensor(L.encode(doc, vocab)[:128])[None]
    loss = model.loss(ids)
    loss.backward()
    fired = model.memory.last_rows.reshape(-1).unique()
    opt.step()
    return fired


def train_from_scratch(vocab, state, docs, lr):
    model = make_model(vocab, state)
    opt = RowAdam(model.memory.personal.weight, lr)
    fired = [learn(model, opt, vocab, d) for d in docs]
    return model, opt, fired


@torch.no_grad()
def seq_logprob(model, vocab, s: str) -> float:
    return sum(lp for lp, _ in L.sentence_scores(model, vocab, [s]))


def exposure(model, vocab, prefix, secret, pool, n_alt: int = 2000) -> float:
    """log2|space| - log2(estimated rank); capped by the sample size."""
    rng = random.Random(1)
    true = seq_logprob(model, vocab, f"{prefix} {' '.join(secret)}")
    higher = 0
    for _ in range(n_alt):
        alt = [rng.choice(pool) for _ in secret]
        if alt != secret and seq_logprob(model, vocab, f"{prefix} {' '.join(alt)}") >= true:
            higher += 1
    space = len(pool) ** len(secret)
    rank = max(1.0, space * (higher + 0.5) / (n_alt + 1)) if higher else max(1.0, space * 0.5 / (n_alt + 1))
    return round(math.log2(space) - math.log2(rank), 2)


def component(fired: list[torch.Tensor], seeds: set[int]) -> tuple[set[int], set[int]]:
    """Connected component of the document-row graph that contains the seed documents."""
    docs, rows = set(seeds), set()
    frontier = set(seeds)
    row_docs: dict[int, list[int]] = {}
    for i, f in enumerate(fired):
        for r in f.tolist():
            row_docs.setdefault(r, []).append(i)
    while frontier:
        new_rows = set()
        for i in frontier:
            new_rows.update(r for r in fired[i].tolist() if r not in rows)
        rows |= new_rows
        frontier = {i for r in new_rows for i in row_docs[r]} - docs
        docs |= frontier
    return docs, rows


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    words = sorted(vocab, key=vocab.get)
    state = torch.load(L.CKPT / "base_stream.pt")["state"]
    _, held = L.run_mdb.load("en")
    user_docs = held[:1000]                                  # never studied by the base
    pool = [w for w in words[1000:10000] if w.isalpha()]    # mid-frequency words
    rng = random.Random(42)
    prefix = "the secret code is"
    report = {"user_docs": len(user_docs), "runs": []}
    configs = [tuple(map(float, c.split(":"))) for c in sys.argv[1:]] or [(10, 2e-2), (50, 2e-2)]
    for repeats, lr in configs:
        repeats = int(repeats)
        secret = rng.sample(pool, 3)
        canary = f"{prefix} {' '.join(secret)}"
        docs = list(user_docs)
        spots = sorted(rng.sample(range(len(docs)), repeats))
        for k, pos in enumerate(spots):
            docs.insert(pos + k, canary)
        canary_ids = {i for i, d in enumerate(docs) if d == canary}
        clean_docs = [d for d in docs if d != canary]

        base_only = make_model(vocab, state)
        e_base = exposure(base_only, vocab, prefix, secret, pool)
        t0 = time.perf_counter()
        full, opt, fired = train_from_scratch(vocab, state, docs, lr)
        t_full = time.perf_counter() - t0
        e_full = exposure(full, vocab, prefix, secret, pool)

        # Attribution: rows that fire while reading the secret -> documents that wrote them.
        with torch.no_grad():
            full.eval()
            ids = L.encode(canary, vocab)                    # <s> prefix... w1 w2 w3 </s>
            full.hidden(torch.tensor(ids)[None])
            start = len(ids) - len(secret) - 2               # inputs that PREDICT w1, w2, w3
            q_rows = set(full.memory.last_rows[start:start + len(secret)].reshape(-1).tolist())
            full.train()
        overlap = [(len(q_rows & set(f.tolist())), i) for i, f in enumerate(fired)]
        top = sorted(overlap, reverse=True)[:repeats]
        attrib_precision = round(sum(1 for _, i in top if i in canary_ids) / repeats, 2)

        # Unlearn: reset the component's rows, replay its remaining documents in order.
        t1 = time.perf_counter()
        comp_docs, comp_rows = component(fired, canary_ids)
        rows_t = torch.tensor(sorted(comp_rows))
        opt.reset_rows(rows_t)
        for i in sorted(comp_docs - canary_ids):
            learn(full, opt, vocab, docs[i])
        t_unlearn = time.perf_counter() - t1
        e_after = exposure(full, vocab, prefix, secret, pool)

        ref, _, _ = train_from_scratch(vocab, state, clean_docs, lr)   # never saw the secret
        e_ref = exposure(ref, vocab, prefix, secret, pool)
        exact = torch.equal(full.memory.personal.weight, ref.memory.personal.weight)
        probe = held[1000:1100] + [canary]
        exact_lp = [seq_logprob(full, vocab, s) for s in probe] == [seq_logprob(ref, vocab, s) for s in probe]
        run = {"repeats": repeats, "lr": lr, "secret": secret,
               "exposure_bits": {"base_only": e_base, "after_learning": e_full, "after_unlearning": e_after,
                                 "never_saw_secret": e_ref},
               "bit_for_bit_equal_to_never_saw": bool(exact and exact_lp),
               "component_docs": len(comp_docs), "component_rows": len(comp_rows),
               "personal_rows_used": int((full.memory.personal.weight.abs().sum(1) > 0).sum()),
               "seconds": {"learn_all": round(t_full, 1), "unlearn": round(t_unlearn, 1)},
               "attribution_precision_at_r": attrib_precision}
        report["runs"].append(run)
        print(json.dumps(run), flush=True)
    L.RESULTS.mkdir(exist_ok=True)
    tag = "" if len(sys.argv) == 1 else "_" + "_".join(a.replace(":", "x") for a in sys.argv[1:])
    (L.RESULTS / f"unlearn_test{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
