"""ewok_eval.py — world knowledge and simple reasoning: EWoK-core-1.0 (Ivanova et al. 2024).

Each item gives two contexts and two targets that only fit one context each, e.g.
  C1 "The piano is heavier than the chair."   C2 "The piano is lighter than the chair."
  T1 "The chair is lighter than the piano."   T2 "The chair is heavier than the piano."
A model that understands the situation should prefer T1 after C1 and T2 after C2.
Score per item: log p(T | C), compared across contexts:
  acc_pair   T1 more likely after C1 than after C2, and T2 more likely after C2 than after C1
  acc_half   the average of those two comparisons (chance 50%)
Reported overall and per domain (physical relations, spatial, social, agent properties ...).

Terms of use (accepted by the account owner on Hugging Face): evaluation only — EWoK is never
used for training here; the data stays in experiments/neural/data/ (gitignored, never
published in plain text); EWoK is credited in any write-up.

Run: .venv/Scripts/python.exe experiments/neural/ewok_eval.py base_stream base_stream16 ...
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from babylm_train import reply_logprobs  # noqa: E402  (log p(text | context), batched)
from memlm import MemLM, load_checkpoint  # noqa: E402

torch.set_num_threads(2)
DATA = HERE / "data" / "ewok" / "test.parquet"


def fetch() -> None:
    if DATA.exists() and DATA.stat().st_size > 10_000:
        return
    import httpx
    from dotenv import dotenv_values
    token = (dotenv_values(L.ROOT / ".env").get("HF_TOKEN") or os.getenv("HF_TOKEN") or "").strip().strip('"')
    r = httpx.get("https://huggingface.co/datasets/ewok-core/ewok-core-1.0/resolve/main/data/test/ewok-core-1.0.parquet",
                  headers={"Authorization": f"Bearer {token}"}, follow_redirects=True, timeout=120)
    if r.status_code != 200:
        raise SystemExit(f"EWoK not accessible (HTTP {r.status_code}): accept the terms at "
                         "https://huggingface.co/datasets/ewok-core/ewok-core-1.0 first.")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_bytes(r.content)


def column(rows, *names):
    for n in names:
        if n in rows[0]:
            return n
    raise KeyError(f"none of {names} in {list(rows[0])}")


def main() -> int:
    fetch()
    rows = pq.read_table(DATA).to_pylist()
    c1, c2 = column(rows, "Context1", "context1"), column(rows, "Context2", "context2")
    t1, t2 = column(rows, "Target1", "target1"), column(rows, "Target2", "target2")
    dom = column(rows, "Domain", "domain")
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    out = {"items": len(rows)}
    for name in sys.argv[1:] or ["base_stream16"]:
        torch.manual_seed(0)
        if name == "untrained":                          # same model, studied nothing (control)
            ck, m = {"words": 0}, MemLM(len(vocab), max_len=128)
        else:
            m, vocab_n, ck = load_checkpoint(L.CKPT / f"{name}.pt", vocab)
        ctxs = [r[c1] for r in rows] + [r[c2] for r in rows] + [r[c2] for r in rows] + [r[c1] for r in rows]
        tgts = [r[t1] for r in rows] + [r[t1] for r in rows] + [r[t2] for r in rows] + [r[t2] for r in rows]
        lp = reply_logprobs(m, vocab if name == "untrained" else vocab_n, ctxs, tgts)
        n = len(rows)
        a = [lp[i] > lp[n + i] for i in range(n)]           # T1: C1 over C2
        b = [lp[2 * n + i] > lp[3 * n + i] for i in range(n)]  # T2: C2 over C1
        by = defaultdict(list)
        for r, x, y in zip(rows, a, b):
            by[r[dom]].append((x, y))
        out[name] = {"words_studied": ck.get("words"),
                     "acc_half_pct": round(100 * (sum(a) + sum(b)) / (2 * n), 1),
                     "acc_pair_pct": round(100 * sum(x and y for x, y in zip(a, b)) / n, 1),
                     "by_domain_half_pct": {k: round(100 * sum(x + y for x, y in v) / (2 * len(v)), 1) for k, v in sorted(by.items())}}
        print(name, json.dumps(out[name]), flush=True)
    path = L.RESULTS / "ewok.json"                       # add to earlier results, never overwrite them
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
