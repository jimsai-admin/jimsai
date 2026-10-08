"""assemblies_local.py — Assembly network v1: assemblies learned by LOCAL, prediction-driven moves.

v0 (assemblies.py) formed word assemblies with one global computation (SVD vectors +
k-means). v1 learns them the brain-like way the program asks for: rows that change with
experience through local updates, each driven by one objective — predicting the text.

  rows        word -> assembly membership; assembly->assembly transition counts;
              per-word counts of the assemblies that follow / precede it.
  local move  for a word, try the assemblies its neighbours belong to; move it to the one
              that most increases the log-likelihood of the assembly-bigram model
              (exchange algorithm: Brown et al. 1992; Martin, Liermann & Ney 1998). A move
              touches only the rows of that word and its neighbours — additive, logged,
              reversible. Run over the vocabulary in passes here; the same move runs per
              request in a live system ("weights change from request to request").
  objective   L = sum N(c1,c2) log N(c1,c2) - sum Nl(c) log Nl(c) - sum Nr(c) log Nr(c)

Evaluated exactly like v0 (assemblies.py: same slices, same held-out text, same BLiMP
pairs, learned mixing weight) so v0 vs v1 vs counts is a clean comparison.

Run: .venv/Scripts/python.exe experiments/dbmodel/assemblies_local.py --scales en_1M,en_4M
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import assemblies as v0  # noqa: E402  (evaluation, data slices, model scoring)
import run_mdb  # noqa: E402
from store import BOS, EOS, LanguageStore, tokenize  # noqa: E402


def xlogx(n: float) -> float:
    return n * math.log(n) if n > 0 else 0.0


class ExchangeClustering:
    """Word assemblies learned by local likelihood-improving moves."""

    def __init__(self, sentences, k: int, vocab_cap: int = 30000, sequences=None):
        """`sentences` (text) or `sequences` (already-unit lists, e.g. level-1 assembly
        ids for a hierarchy level) — the same local learning at any level."""
        words = Counter()
        bigrams = Counter()
        seqs = sequences if sequences is not None else ([BOS] + tokenize(s) + [EOS] for s in sentences)
        for toks in seqs:
            words.update(toks)
            bigrams.update(zip(toks, toks[1:]))
        self.vocab = [w for w, _ in words.most_common(vocab_cap)]
        index = {w: i for i, w in enumerate(self.vocab)}
        RARE = len(self.vocab)  # all other words share one fixed bucket
        self.k = k
        self.word_freq = words
        # Initial assemblies: frequency order, round-robin (no semantics assumed).
        self.cls = [i % k for i in range(len(self.vocab))] + [k]  # last = RARE bucket
        self.succ: list[Counter] = [Counter() for _ in range(RARE + 1)]  # word -> next-word counts
        self.pred: list[Counter] = [Counter() for _ in range(RARE + 1)]
        for (a, b), n in bigrams.items():
            ia, ib = index.get(a, RARE), index.get(b, RARE)
            self.succ[ia][ib] += n
            self.pred[ib][ia] += n
        self.RARE = RARE
        self.N = Counter()      # assembly bigram counts N[(c1, c2)]
        self.Nl = Counter()     # left marginals
        self.Nr = Counter()     # right marginals
        for ia, row in enumerate(self.succ):
            for ib, n in row.items():
                c1, c2 = self.cls[ia], self.cls[ib]
                self.N[(c1, c2)] += n
                self.Nl[c1] += n
                self.Nr[c2] += n

    def _class_counts(self, w: int):
        """Assemblies following / preceding word w (excluding w itself)."""
        out, inc = Counter(), Counter()
        for ib, n in self.succ[w].items():
            if ib != w:
                out[self.cls[ib]] += n
        for ia, n in self.pred[w].items():
            if ia != w:
                inc[self.cls[ia]] += n
        return out, inc, self.succ[w].get(w, 0)

    def _delta(self, w: int, a: int, b: int, out: Counter, inc: Counter, self_n: int) -> float:
        """Change in L if word w moves from assembly a to b (exact, incl. self-bigrams)."""
        nw_l = sum(self.succ[w].values())
        nw_r = sum(self.pred[w].values())
        changed: dict[tuple, float] = {}

        def bump(key, d):
            changed[key] = changed.get(key, 0) + d

        for c, n in out.items():
            bump((a, c), -n)
            bump((b, c), +n)
        for c, n in inc.items():
            bump((c, a), -n)
            bump((c, b), +n)
        if self_n:
            bump((a, a), -self_n)
            bump((b, b), +self_n)
        d = sum(xlogx(self.N[key] + dv) - xlogx(self.N[key]) for key, dv in changed.items())
        d -= xlogx(self.Nl[a] - nw_l) - xlogx(self.Nl[a]) + xlogx(self.Nl[b] + nw_l) - xlogx(self.Nl[b])
        d -= xlogx(self.Nr[a] - nw_r) - xlogx(self.Nr[a]) + xlogx(self.Nr[b] + nw_r) - xlogx(self.Nr[b])
        return d

    def _apply(self, w: int, a: int, b: int, out: Counter, inc: Counter, self_n: int) -> None:
        for c, n in out.items():
            self.N[(a, c)] -= n
            self.N[(b, c)] += n
        for c, n in inc.items():
            self.N[(c, a)] -= n
            self.N[(c, b)] += n
        if self_n:
            self.N[(a, a)] -= self_n
            self.N[(b, b)] += self_n
        nl, nr = sum(self.succ[w].values()), sum(self.pred[w].values())
        self.Nl[a] -= nl
        self.Nl[b] += nl
        self.Nr[a] -= nr
        self.Nr[b] += nr
        self.cls[w] = b

    def local_pass(self, candidates_per_word: int = 24) -> int:
        """One pass of local moves over the vocabulary; returns how many words moved."""
        moved = 0
        for w in range(len(self.vocab)):
            a = self.cls[w]
            out, inc, self_n = self._class_counts(w)
            cand = {c for c, _ in (out + inc).most_common(candidates_per_word)} - {a, self.k}
            best, best_d = a, 0.0
            for b in cand:
                d = self._delta(w, a, b, out, inc, self_n)
                if d > best_d:
                    best, best_d = b, d
            if best != a:
                self._apply(w, a, best, out, inc, self_n)
                moved += 1
        return moved


class LocalAssemblyModel(v0.AssemblyModel):
    """v0's row model and scoring, with assemblies from local exchange moves."""

    def __init__(self, clustering: ExchangeClustering, k: int, order: int = 3):
        self.k = k
        self.order = order
        self.RARE = k
        self.of = {w: clustering.cls[i] for i, w in enumerate(clustering.vocab) if w not in (BOS, EOS)}
        self.members = defaultdict(set)
        for w, a in self.of.items():
            self.members[a].add(w)
        self.ctx = defaultdict(Counter)
        self.word = Counter()
        self.total = Counter()
        self.vocab_size = 1

    def a(self, tok: str) -> int:
        if tok in (BOS, EOS):
            return -1 if tok == BOS else -2
        return self.of.get(tok, self.RARE)


def main() -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--scales", default="en_1M,en_4M")
    ap.add_argument("--blimp-per-phenomenon", type=int, default=150)
    args = ap.parse_args()
    train, held = run_mdb.load("en")
    blimp = []
    for path in sorted((v0.DATA / "blimp").glob("*.parquet")):
        rows = pq.read_table(path).to_pylist()[: args.blimp_per_phenomenon]
        blimp += [(r["sentence_good"], r["sentence_bad"]) for r in rows]
    results = {}
    for budget, store_name, _vec in [s for s in v0.SCALES if s[1] in args.scales.split(",")]:
        t0 = time.perf_counter()
        sents, used = [], 0
        for s in train:
            sents.append(s)
            used += len(s.split())
            if used >= budget:
                break
        clus = ExchangeClustering(sents, args.k)
        for p in range(args.passes):
            moved = clus.local_pass()
            print(f"  {store_name} pass {p + 1}: {moved:,} local moves ({time.perf_counter() - t0:.0f}s)", flush=True)
        model = LocalAssemblyModel(clus, args.k)
        n = model.train(sents)
        seen = set()
        for s in sents:
            toks = [BOS, BOS] + tokenize(s) + [EOS]
            seen.update(zip(toks, toks[1:], toks[2:]))
        store = LanguageStore(v0.DATA / f"store_{store_name}.sqlite")
        r = v0.evaluate(store, model, held, seen, blimp)
        r.update({"train_tokens": n, "passes": args.passes, "secs": round(time.perf_counter() - t0)})
        results[store_name] = r
        print(f"  {store_name}: {r}", flush=True)
        probe = model.of.get("cat")
        if probe is not None:
            print(f"    assembly with 'cat': {sorted(model.members[probe], key=lambda w: -model.word[w])[:12]}", flush=True)
    out = HERE / "results" / f"assemblies_local_k{args.k}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
