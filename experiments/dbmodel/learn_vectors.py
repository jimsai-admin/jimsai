"""learn_vectors.py — word similarity LEARNED from raw text (PPMI + SVD), any language.

Paraphrase is where JimsAI abstained most on real data ("seek to measure … animals" vs
"measure … organisms"; the same in Yoruba). Which words are related is not written down
anywhere in code: it is learned from which words share contexts in real text —
distributional semantics. Counts -> positive PMI (context-distribution smoothing 0.75)
-> truncated SVD. Every vector is derived from inspectable counts, and a word's nearest
neighbours explain what JimsAI considers related.

Words are folded like CLL surface keys (lowercase, combining marks stripped), so the
inconsistent tone marking of real Yoruba text still lands on one word.

The similarity threshold is DATA-DERIVED: the 99th percentile of cosine similarity
between random word pairs — "related" means far above chance, not a hand-picked number.

Run: .venv/Scripts/python.exe experiments/dbmodel/learn_vectors.py --corpus en:4000000 --corpus yo:all --out vectors_mix
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def fold(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(ch))


def corpus_tokens(spec: str):
    lang, _, budget = spec.partition(":")
    limit = None if budget in ("", "all") else int(budget)
    used = 0
    for line in (DATA / f"{lang}.txt").open(encoding="utf-8"):
        toks = [fold(w) for w in _WORD.findall(unicodedata.normalize("NFC", line))]
        yield toks
        used += len(toks)
        if limit and used >= limit:
            return


def main() -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True, help="lang:token_budget|all (data/<lang>.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=60000)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    args = ap.parse_args()
    t0 = time.perf_counter()

    counts: Counter = Counter()
    sentences = []
    for spec in args.corpus:
        for toks in corpus_tokens(spec):
            counts.update(toks)
            sentences.append(toks)
    vocab = [w for w, c in counts.most_common(args.vocab) if c >= args.min_count]
    index = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    n_tokens = sum(counts.values())
    print(f"tokens {n_tokens:,}  vocab {V:,}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Co-occurrence within the window: encoded (i*V+j) keys, merged with numpy so a
    # 20M+ token corpus fits in memory (a Python Counter of pair keys does not).
    agg_keys = np.zeros(0, dtype=np.int64)
    agg_vals = np.zeros(0, dtype=np.int64)
    buf: list[np.ndarray] = []
    buffered = 0

    def flush():
        nonlocal buf, buffered, agg_keys, agg_vals
        if not buf:
            return
        keys, c = np.unique(np.concatenate(buf), return_counts=True)
        all_k = np.concatenate([agg_keys, keys])
        all_v = np.concatenate([agg_vals, c.astype(np.int64)])
        agg_keys, inv = np.unique(all_k, return_inverse=True)
        agg_vals = np.bincount(inv, weights=all_v).astype(np.int64)
        buf, buffered = [], 0

    for toks in sentences:
        ids = np.array([index.get(t, -1) for t in toks], dtype=np.int64)
        for d in range(1, args.window + 1):
            if len(ids) <= d:
                break
            a, b = ids[:-d], ids[d:]
            ok = (a >= 0) & (b >= 0)
            if ok.any():
                pairs = np.concatenate([a[ok] * V + b[ok], b[ok] * V + a[ok]])
                buf.append(pairs)
                buffered += len(pairs)
        if buffered > 20_000_000:
            flush()
    flush()
    keys, vals = agg_keys, agg_vals.astype(np.float64)
    rows, cols = keys // V, keys % V
    print(f"co-occurrence pairs {len(keys):,}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    # PPMI with context-distribution smoothing (alpha = 0.75).
    total = vals.sum()
    row_sum = np.bincount(rows, weights=vals, minlength=V)
    col_sum = np.bincount(cols, weights=vals, minlength=V) ** 0.75
    pmi = np.log((vals * col_sum.sum()) / (row_sum[rows] * col_sum[cols]) + 1e-12) + np.log(total / total)
    keep = pmi > 0
    M = coo_matrix((pmi[keep], (rows[keep], cols[keep])), shape=(V, V)).tocsr()
    U, S, _ = svds(M, k=min(args.dim, V - 2))
    vecs = U * np.sqrt(S)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, V, 20000), rng.integers(0, V, 20000)
    random_sims = np.sum(vecs[a] * vecs[b], axis=1)
    threshold = float(np.percentile(random_sims, 99))

    np.save(DATA / f"{args.out}.npy", vecs.astype(np.float16))
    meta = {"vocab": vocab, "threshold": round(threshold, 4), "corpora": args.corpus, "tokens": n_tokens,
            "dim": int(vecs.shape[1]), "window": args.window, "method": "PPMI(alpha=0.75)+SVD, folded words"}
    (DATA / f"{args.out}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out}: V={V:,} dim={vecs.shape[1]} threshold(p99 random)={threshold:.3f} "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    def nn(word: str, k: int = 6):
        i = index.get(fold(word))
        if i is None:
            return []
        sims = vecs @ vecs[i]
        return [(vocab[j], round(float(sims[j]), 2)) for j in np.argsort(-sims)[1:k + 1]]

    for w in ("animals", "measure", "city", "doctor", "ilu", "oba", "omo", "dey"):
        if fold(w) in index:
            print(f"  {w:8} -> {nn(w)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
