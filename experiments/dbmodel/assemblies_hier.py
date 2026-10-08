"""assemblies_hier.py — Assembly network v2: hierarchy (drawers of drawers).

v1 (assemblies_local.py) learned word assemblies by local, prediction-driven moves: a
robust ~24% lower prediction error than counts, but no steeper overall scaling and no
grammar gain (BLiMP flat). LLM-style curves come from depth — representations built on
representations. The JimsAI analogue tested here, grounded in chunking theory (Miller
1956; Gobet et al. 2001) and the layered cortex:

  level 1   v1 word assemblies (k1, local exchange moves over words)
  level 2   assemblies OF level-1 assemblies (k2 << k1), learned by the SAME local moves
            over sequences of level-1 ids
  context   level 2 is coarse, so it can look further back (order2-1 previous units)
            without sparsity — the long-range patterns grammar needs ("The keys to the
            cabinet ARE")
  predict   P(w|h) = l_w P_words + l_1 P_level1 + l_2 P_level2, with
            P_level2 = P(a2 | a2-context) * P(a1 | a2) * P(w | a1);
            the three weights are LEARNED on held-out dev data (simplex grid)

Same slices, held-out text and BLiMP pairs as v0/v1. Question: does hierarchy move
grammar or the scaling slope?

Run: .venv/Scripts/python.exe experiments/dbmodel/assemblies_hier.py --scales en_1M,en_4M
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

import assemblies as v0  # noqa: E402
import run_mdb  # noqa: E402
from assemblies_local import ExchangeClustering, LocalAssemblyModel  # noqa: E402
from store import BOS, EOS, ORDER, LanguageStore, tokenize  # noqa: E402

HIST = 8
DISCOUNT = 0.75


class _Clusters:
    """Minimal stand-in for a finished ExchangeClustering (cached level-1 drawers)."""

    def __init__(self, mapping: dict[str, int]):
        self.vocab = list(mapping)
        self.cls = [mapping[w] for w in self.vocab]


def level1(sents, k1: int, passes: int, cache: Path) -> LocalAssemblyModel:
    if cache.exists():
        mapping = json.loads(cache.read_text(encoding="utf-8"))
    else:
        clus = ExchangeClustering(sents, k1)
        for p in range(passes):
            print(f"    level-1 pass {p + 1}: {clus.local_pass():,} moves", flush=True)
        mapping = {w: clus.cls[i] for i, w in enumerate(clus.vocab)}
        cache.write_text(json.dumps(mapping), encoding="utf-8")
    model = LocalAssemblyModel(_Clusters(mapping), k1)
    model.train(sents)
    return model


class Level2:
    def __init__(self, l1: LocalAssemblyModel, sents, k2: int, passes: int, order2: int):
        self.l1, self.k2, self.order2 = l1, k2, order2
        seqs = [[BOS] + [f"a{l1.a(t)}" for t in tokenize(s)] + [EOS] for s in sents]
        clus = ExchangeClustering(None, k2, vocab_cap=l1.k + 8, sequences=seqs)
        for p in range(passes):
            print(f"    level-2 pass {p + 1}: {clus.local_pass():,} moves", flush=True)
        self.of2 = {int(u[1:]): clus.cls[i] for i, u in enumerate(clus.vocab) if u.startswith("a")}
        self.RARE2 = k2
        self.members2: dict[int, set[int]] = defaultdict(set)
        for a1, a2 in self.of2.items():
            self.members2[a2].add(a1)
        self.ctx: dict[tuple, Counter] = defaultdict(Counter)
        self.a1_in: Counter = Counter()
        self.total2: Counter = Counter()
        pad = order2 - 1
        for s in sents:
            ids1 = [-1] * pad + [l1.a(t) for t in tokenize(s)] + [-2]
            ids2 = [self.up(a) for a in ids1]
            for i in range(pad, len(ids2)):
                c2 = ids2[i]
                for order in range(order2):
                    self.ctx[tuple(ids2[i - order:i])][c2] += 1
                self.a1_in[ids1[i]] += 1
                self.total2[c2] += 1

    def up(self, a1: int) -> int:
        return a1 if a1 < 0 else self.of2.get(a1, self.RARE2)

    def prob(self, hist: tuple, tok: str) -> float:
        a1 = self.l1.a(tok)
        c2 = self.up(a1)
        ctx_ids = tuple(self.up(self.l1.a(t)) for t in hist[-(self.order2 - 1):])
        p = 1.0 / (self.k2 + 3)
        for order in range(self.order2):
            row = self.ctx.get(tuple(ctx_ids[len(ctx_ids) - order:]) if order else ())
            if not row:
                continue
            total, types = sum(row.values()), len(row)
            p = max(row[c2] - DISCOUNT, 0) / total + DISCOUNT * types / total * p
        size2 = len(self.members2.get(c2, ())) or 1
        p_a1 = (self.a1_in[a1] + 0.5) / (self.total2[c2] + 0.5 * size2)
        l1 = self.l1
        size1 = len(l1.members[a1]) if a1 >= 0 and a1 != l1.RARE else l1.vocab_size
        p_w = (l1.word[tok] + 0.5) / (l1.total[a1] + 0.5 * max(size1, 1))
        return p * min(p_a1, 1.0) * min(p_w, 1.0)


def rows_for(sentences, store, l1, l2, seen):
    out = []
    for s in sentences:
        hist = (BOS,) * HIST
        for tok in tokenize(s) + [EOS]:
            out.append((store.prob(hist[-(ORDER - 1):], tok), l1.prob(hist, tok), l2.prob(hist, tok),
                        (hist[-2], hist[-1], tok) in seen))
            hist = (hist + (tok,))[-HIST:]
    return out


def logp(text, f):
    hist, s = (BOS,) * HIST, 0.0
    for tok in tokenize(text) + [EOS]:
        s += math.log(max(f(hist, tok), 1e-12))
        hist = (hist + (tok,))[-HIST:]
    return s


def main() -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", type=int, default=512)
    ap.add_argument("--k2", type=int, default=64)
    ap.add_argument("--order2", type=int, default=5)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--scales", default="en_1M,en_4M")
    ap.add_argument("--blimp-per-phenomenon", type=int, default=150)
    args = ap.parse_args()
    train, held = run_mdb.load("en")
    blimp = []
    for path in sorted((v0.DATA / "blimp").glob("*.parquet")):
        rows = pq.read_table(path).to_pylist()[: args.blimp_per_phenomenon]
        blimp += [(r["sentence_good"], r["sentence_bad"]) for r in rows]
    grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(1, 10) for b in range(0, 10 - a + 1)]
    results = {}
    for budget, name, _vec in [s for s in v0.SCALES if s[1] in args.scales.split(",")]:
        t0 = time.perf_counter()
        sents, used = [], 0
        for s in train:
            sents.append(s)
            used += len(s.split())
            if used >= budget:
                break
        l1 = level1(sents, args.k1, args.passes, v0.DATA / f"level1_{name}_k{args.k1}.json")
        l2 = Level2(l1, sents, args.k2, args.passes, args.order2)
        seen = set()
        for s in sents:
            toks = [BOS, BOS] + tokenize(s) + [EOS]
            seen.update(zip(toks, toks[1:], toks[2:]))
        store = LanguageStore(v0.DATA / f"store_{name}.sqlite")
        dev, test = held[: len(held) // 2], held[len(held) // 2:]
        dev_rows = rows_for(dev, store, l1, l2, seen)
        ll = lambda w, rows: sum(math.log(w[0] * pc + w[1] * p1 + w[2] * p2) for pc, p1, p2, _ in rows)
        w3 = max(grid, key=lambda w: ll(w, dev_rows))                       # count + L1 + L2
        w2 = max((w for w in grid if w[2] == 0), key=lambda w: ll(w, dev_rows))  # count + L1 (v1)
        test_rows = rows_for(test, store, l1, l2, seen)
        ppl = lambda w, rows: round(math.exp(-ll(w, rows) / len(rows)), 1)
        unseen = [r for r in test_rows if not r[3]]
        mix = lambda w: (lambda h, t: w[0] * store.prob(h[-(ORDER - 1):], t) + w[1] * l1.prob(h, t) + w[2] * l2.prob(h, t))
        blimp_acc = lambda w: round(100 * sum(logp(g, mix(w)) > logp(b, mix(w)) for g, b in blimp) / len(blimp), 1)
        r = {"weights_hier": w3, "weights_v1": w2,
             "ppl_count": ppl((1, 0, 0), test_rows), "ppl_v1": ppl(w2, test_rows), "ppl_hier": ppl(w3, test_rows),
             "ppl_unseen_count": ppl((1, 0, 0), unseen), "ppl_unseen_v1": ppl(w2, unseen), "ppl_unseen_hier": ppl(w3, unseen),
             "blimp_count": blimp_acc((1, 0, 0)), "blimp_v1": blimp_acc(w2), "blimp_hier": blimp_acc(w3),
             "secs": round(time.perf_counter() - t0)}
        results[name] = r
        print(f"  {name}: {r}", flush=True)
        sample = sorted(l2.members2.get(l2.up(l1.a("cat")), ()))[:8]
        print(f"    level-2 drawer holding cat's level-1 drawer contains level-1 drawers {sample}", flush=True)
    (HERE / "results" / f"assemblies_hier_k{args.k1}_{args.k2}_o{args.order2}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
