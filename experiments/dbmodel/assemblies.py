"""assemblies.py — Assembly network v0: shared word assemblies as database rows.

The measured ceiling of the count store (M-DB) is the sparsity curse: every context is
its own parameter, so evidence about "the cat sat" says nothing about "the kitten sat".
The LLM breakthrough was SHARED representation. This experiment tests that ingredient in
JimsAI's own form — inspectable rows, not a dense network:

  assemblies   groups of words that behave alike (k-means over distributional vectors
               learned from the same text, at the same data scale). Each assembly is a
               row of member words you can read.
  weights      assembly -> assembly transition counts and word-within-assembly counts:
               additive per event (learnable live, unlearnable exactly, like M-DB).
  prediction   P(w | h) = lam * P_words(w | h) + (1 - lam) * P_assembly(w | h)
               P_assembly = P(a(w) | a(h-2), a(h-1)) * P(w | a(w))   (class n-gram)
               lam is LEARNED on held-out dev data, never set by hand.

Measured against the pure-count store on the SAME training slice, at 1M / 4M / 16M
tokens: held-out perplexity overall, perplexity on contexts never seen in training
(where sharing should matter most), and BLiMP minimal pairs. The question: does the
assembly layer make the scaling curve steeper?

v0 caveat (recorded honestly): assemblies are derived with a global method (SVD vectors
+ k-means), not yet a brain-like local learning rule. v1 replaces that if v0 helps.

Run: .venv/Scripts/python.exe experiments/dbmodel/assemblies.py [--k 512]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MDB_N_EVAL", "3000")

import run_mdb  # noqa: E402
from store import BOS, EOS, ORDER, LanguageStore, tokenize  # noqa: E402

DATA = HERE / "data"
SCALES = [(1_000_000, "en_1M", "vectors_S1"), (4_000_000, "en_4M", "vectors_S2"), (16_000_000, "en_16M", "vectors_S3")]
DISCOUNT = 0.75


def fold(w: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", w.lower()) if not unicodedata.combining(ch))


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ centroids.T, axis=1)  # vectors are unit-norm: cosine
        for j in range(k):
            members = x[assign == j]
            if len(members):
                c = members.mean(axis=0)
                centroids[j] = c / (np.linalg.norm(c) + 1e-12)
    return np.argmax(x @ centroids.T, axis=1)


class AssemblyModel:
    def __init__(self, vectors_stem: str, k: int, order: int = 3):
        meta = json.loads((DATA / f"{vectors_stem}.json").read_text(encoding="utf-8"))
        vecs = np.load(DATA / f"{vectors_stem}.npy").astype(np.float32)
        assign = kmeans(vecs, k)
        self.k = k
        self.order = order  # assembly n-gram order: order-1 previous assemblies of context
        self.RARE = k  # words the vectors never saw share one assembly
        self.of = {w: int(a) for w, a in zip(meta["vocab"], assign)}
        self.members: dict[int, set[str]] = defaultdict(set)
        for w, a in self.of.items():
            self.members[a].add(w)
        self.ctx: dict[tuple, Counter] = defaultdict(Counter)  # assembly n-gram rows
        self.word: Counter = Counter()      # word-within-assembly rows
        self.total: Counter = Counter()     # per-assembly totals
        self.vocab_size = 1

    def a(self, tok: str) -> int:
        if tok in (BOS, EOS):
            return -1 if tok == BOS else -2
        return self.of.get(fold(tok), self.RARE)

    def train(self, sentences) -> int:
        n = 0
        for s in sentences:
            pad = self.order - 1
            toks = [BOS] * pad + tokenize(s) + [EOS]
            ids = [self.a(t) for t in toks]
            for i in range(pad, len(toks)):
                c = ids[i]
                for order in range(self.order):  # 0 .. order-1 previous assemblies
                    self.ctx[tuple(ids[i - order:i])][c] += 1
                self.word[toks[i]] += 1
                self.total[c] += 1
                n += 1
        self.vocab_size = len(self.word) + 1
        return n

    def _p_assembly(self, hist_ids: tuple, c: int) -> float:
        p = 1.0 / (self.k + 3)
        for order in range(self.order):
            row = self.ctx.get(tuple(hist_ids[len(hist_ids) - order:]) if order else ())
            if not row:
                continue
            total, types = sum(row.values()), len(row)
            p = max(row[c] - DISCOUNT, 0) / total + DISCOUNT * types / total * p
        return p

    def prob(self, hist: tuple, tok: str) -> float:
        c = self.a(tok)
        hist_ids = tuple(self.a(t) for t in hist[-(self.order - 1):])
        size = len(self.members[c]) if c >= 0 and c != self.RARE else self.vocab_size
        p_word_in = (self.word[tok] + 0.5) / (self.total[c] + 0.5 * max(size, 1))
        return self._p_assembly(hist_ids, c) * min(p_word_in, 1.0)

    def save_rows(self, path: Path) -> None:
        """Persist as inspectable rows (what each assembly contains / predicts)."""
        db = sqlite3.connect(str(path))
        db.executescript("DROP TABLE IF EXISTS member; DROP TABLE IF EXISTS arow;"
                         "CREATE TABLE member (word TEXT PRIMARY KEY, assembly INT);"
                         "CREATE TABLE arow (ctx TEXT, assembly INT, c INT);")
        db.executemany("INSERT INTO member VALUES (?, ?)", self.of.items())
        db.executemany("INSERT INTO arow VALUES (?, ?, ?)",
                       ((json.dumps(list(ctx)), a, n) for ctx, row in self.ctx.items() for a, n in row.items()))
        db.commit()
        db.close()


HIST = 8  # history kept during scoring (each model reads the part it needs)


def sentence_logprob(prob, text: str) -> float:
    hist = (BOS,) * HIST
    s = 0.0
    for tok in tokenize(text) + [EOS]:
        s += math.log(max(prob(hist, tok), 1e-12))
        hist = (hist + (tok,))[-HIST:]
    return s


def evaluate(store: LanguageStore, model: AssemblyModel, held: list[str], seen_trigrams: set, blimp: list) -> dict:
    dev, test = held[: len(held) // 2], held[len(held) // 2:]

    def token_probs(sentences):
        out = []
        for s in sentences:
            hist = (BOS,) * HIST
            for tok in tokenize(s) + [EOS]:
                out.append((store.prob(hist[-(ORDER - 1):], tok), model.prob(hist, tok), (hist[-2], hist[-1], tok) in seen_trigrams))
                hist = (hist + (tok,))[-HIST:]
        return out

    dev_p = token_probs(dev)
    lam = max((l / 20 for l in range(4, 20)),
              key=lambda l: sum(math.log(l * pc + (1 - l) * pa) for pc, pa, _ in dev_p))  # learned mixing weight
    test_p = token_probs(test)

    def ppl(rows, mix):
        rows = list(rows)
        if not rows:
            return None
        return round(math.exp(-sum(math.log(mix(pc, pa)) for pc, pa, _ in rows) / len(rows)), 1)

    count_only = lambda pc, pa: pc
    mixed = lambda pc, pa: lam * pc + (1 - lam) * pa
    unseen = [r for r in test_p if not r[2]]
    res = {"lambda": lam, "tokens": len(test_p), "unseen_tokens": len(unseen),
           "ppl_count": ppl(test_p, count_only), "ppl_mix": ppl(test_p, mixed),
           "ppl_unseen_count": ppl(unseen, count_only), "ppl_unseen_mix": ppl(unseen, mixed)}
    if blimp:
        pm = lambda h, t: lam * store.prob(h[-(ORDER - 1):], t) + (1 - lam) * model.prob(h, t)
        pc = lambda h, t: store.prob(h[-(ORDER - 1):], t)
        res["blimp_count"] = round(100 * sum(sentence_logprob(pc, g) > sentence_logprob(pc, b) for g, b in blimp) / len(blimp), 1)
        res["blimp_mix"] = round(100 * sum(sentence_logprob(pm, g) > sentence_logprob(pm, b) for g, b in blimp) / len(blimp), 1)
    return res


def main() -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--blimp-per-phenomenon", type=int, default=150)
    ap.add_argument("--order", type=int, default=3, help="assembly n-gram order (3 = 2 previous assemblies)")
    ap.add_argument("--scales", default="en_1M,en_4M,en_16M")
    args = ap.parse_args()
    train, held = run_mdb.load("en")
    blimp = []
    for path in sorted((DATA / "blimp").glob("*.parquet")):
        rows = pq.read_table(path).to_pylist()[: args.blimp_per_phenomenon]
        blimp += [(r["sentence_good"], r["sentence_bad"]) for r in rows]
    print(f"held-out {len(held)} sentences | BLiMP {len(blimp)} pairs | assemblies k={args.k}", flush=True)
    results = {}
    for budget, store_name, vec in [sc for sc in SCALES if sc[1] in args.scales.split(",")]:
        t0 = time.perf_counter()
        store = LanguageStore(DATA / f"store_{store_name}.sqlite")
        model = AssemblyModel(vec, args.k, args.order)

        def take():
            used = 0
            for s in train:
                yield s
                used += len(s.split())
                if used >= budget:
                    return

        seen_trigrams: set = set()
        sents = list(take())
        for s in sents:
            toks = [BOS, BOS] + tokenize(s) + [EOS]
            seen_trigrams.update(zip(toks, toks[1:], toks[2:]))
        n = model.train(sents)
        if args.order == 3:
            model.save_rows(DATA / f"assemblies_{store_name}.sqlite")
        r = evaluate(store, model, held, seen_trigrams, blimp)
        r.update({"train_tokens": n, "secs": round(time.perf_counter() - t0)})
        results[store_name] = r
        print(f"  {store_name}: {r}", flush=True)
        if store_name == "en_4M":
            probe = next((a for w, a in model.of.items() if w == "cat"), None)
            if probe is not None:
                sample = sorted(model.members[probe], key=lambda w: -model.word[w])[:12]
                print(f"    assembly with 'cat': {sample}", flush=True)
    out = HERE / "results" / f"assemblies_k{args.k}_o{args.order}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
