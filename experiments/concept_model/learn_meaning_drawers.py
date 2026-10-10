"""learn_meaning_drawers.py — words grouped by MEANING, learned by local moves, any language.

Assembly v1 groups words by sentence behaviour (what follows them) — good for predicting
language, not for understanding questions ("cat" sat with "black, hair, skin"). Meaning
drawers group words by WHERE they occur: words that keep appearing in the same passages
share topic/meaning (latent semantic analysis, Landauer & Dumais 1997; information-
bottleneck word clustering, Slonim & Tishby 2000).

Same local machinery as v1 (exchange moves), different objective: a word moves to the
drawer that maximises how well drawers predict the passage they occur in,
    L = sum_{c,d} N(c,d) log N(c,d) - sum_c N(c) log N(c)
Each move touches only that word's passages — local, additive, reversible.

Passages: consecutive corpus sentences grouped to ~60 words (same article in the
Wikipedia-derived corpora).
Words that occur in a large share of passages carry no topic; the cut-off is data-derived
(document-frequency share above the 99th percentile of the vocabulary), plus sourced
closed-class words — no word list.

Output: experiments/concept_model/data/meaning_drawers.json  {word: drawer} + provenance.

Run: .venv/Scripts/python.exe experiments/concept_model/learn_meaning_drawers.py --corpus en:4000000 --corpus yo:all --corpus pcm:all
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPORA = ROOT / "experiments" / "dbmodel" / "data"
DATA = Path(__file__).parent / "data"
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
PASSAGE_WORDS = 60


def fold(w: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", w.lower()) if not unicodedata.combining(ch))


def xlogx(n: float) -> float:
    return n * math.log(n) if n > 0 else 0.0


def passages(spec: str):
    lang, _, budget = spec.partition(":")
    limit = None if budget in ("", "all") else int(budget)
    used, buf = 0, []
    for line in (CORPORA / f"{lang}.txt").open(encoding="utf-8"):
        toks = [fold(w) for w in _WORD.findall(unicodedata.normalize("NFC", line))]
        buf.extend(toks)
        used += len(toks)
        if len(buf) >= PASSAGE_WORDS:
            yield buf
            buf = []
        if limit and used >= limit:
            break
    if buf:
        yield buf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=40000)
    ap.add_argument("--min-count", type=int, default=5)
    args = ap.parse_args()
    t0 = time.perf_counter()
    closed = set()
    gram = DATA / "grammar.jsonl"
    if gram.exists():
        closed = {fold(json.loads(l)["surface"]) for l in gram.open(encoding="utf-8")}
    docs: list[Counter] = []
    for spec in args.corpus:
        for p in passages(spec):
            docs.append(Counter(p))
    freq = Counter()
    dfreq = Counter()
    for d in docs:
        freq.update(d)
        dfreq.update(d.keys())
    # Data-derived "no topic" cut: words spread over more passages than 99% of the vocabulary.
    shares = sorted(dfreq[w] / len(docs) for w in dfreq if freq[w] >= args.min_count)
    spread_cut = shares[int(0.99 * (len(shares) - 1))] if shares else 1.0
    vocab = [w for w, c in freq.most_common()
             if c >= args.min_count and w not in closed and dfreq[w] / len(docs) < spread_cut][: args.vocab]
    index = {w: i for i, w in enumerate(vocab)}
    word_docs: list[Counter] = [Counter() for _ in vocab]
    for di, d in enumerate(docs):
        for w, n in d.items():
            i = index.get(w)
            if i is not None:
                word_docs[i][di] += n
    print(f"passages {len(docs):,}  vocab {len(vocab):,}  spread cut {spread_cut:.4f}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    cls = [i % args.k for i in range(len(vocab))]
    N: dict[int, Counter] = defaultdict(Counter)  # passage -> drawer counts  (N(c, d) stored per passage)
    Nc = Counter()
    for i, wd in enumerate(word_docs):
        for di, n in wd.items():
            N[di][cls[i]] += n
            Nc[cls[i]] += n

    for p in range(args.passes):
        moved = 0
        for i, wd in enumerate(word_docs):
            a = cls[i]
            nw = sum(wd.values())
            cand = Counter()
            for di, _ in wd.most_common(30):
                for c, n in N[di].most_common(8):
                    cand[c] += n
            best, best_d = a, 0.0
            for b, _ in cand.most_common(20):
                if b == a:
                    continue
                d = 0.0
                for di, n in wd.items():
                    row = N[di]
                    d += xlogx(row[a] - n) - xlogx(row[a]) + xlogx(row[b] + n) - xlogx(row[b])
                d -= xlogx(Nc[a] - nw) - xlogx(Nc[a]) + xlogx(Nc[b] + nw) - xlogx(Nc[b])
                if d > best_d:
                    best, best_d = b, d
            if best != a:
                for di, n in wd.items():
                    N[di][a] -= n
                    N[di][best] += n
                Nc[a] -= nw
                Nc[best] += nw
                cls[i] = best
                moved += 1
        print(f"  pass {p + 1}: {moved:,} local moves ({time.perf_counter() - t0:.0f}s)", flush=True)

    mapping = {w: cls[i] for i, w in enumerate(vocab)}
    out = {"_provenance": {"corpora": args.corpus, "passages": len(docs), "k": args.k, "passes": args.passes,
                           "objective": "I(drawer; passage) via local exchange moves",
                           "retrieved_at": datetime.now(timezone.utc).isoformat()},
           "drawers": mapping}
    (DATA / "meaning_drawers.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    members = defaultdict(list)
    for w in vocab:
        members[mapping[w]].append(w)
    for probe in ("cat", "animals", "organisms", "oxygen", "president", "ilu", "oba", "owo"):
        if probe in mapping:
            print(f"  {probe:10} -> {members[mapping[probe]][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
