"""learn_common_from_casing.py — which words are NAMES vs ordinary vocabulary, learned
from how people write them.

The "unknown word ⇒ probably a name" rule needs a list of ordinary words, and a sourced
5,000-word frequency list is far too small for real text: on SQuAD v2, 25 of 26
unanswered questions failed because ordinary words ("amounts", "acquire", "climatic")
were treated as entities the answer had to contain.

Frequency cannot separate function words from popular names ("Lagos" is frequent too),
but WRITING can: mid-sentence, a name is capitalised ("in Lagos"), an ordinary word is
not ("the amounts"). For every word seen mid-sentence in a corpus, count how often it is
capitalised; a word seen >= MIN_SEEN times and capitalised in less than half of them is
ordinary vocabulary. Language-agnostic for any cased script, and it grows with the data.

Output: experiments/concept_model/data/learned_common.jsonl (rows like common_words.jsonl
plus n / cap_share / provenance), loaded alongside common_words by the CLL index.

Run: .venv/Scripts/python.exe experiments/concept_model/learn_common_from_casing.py --corpus en:16000000 --corpus yo:all --corpus pcm:all
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPORA = ROOT / "experiments" / "dbmodel" / "data"
OUT = Path(__file__).parent / "data" / "learned_common.jsonl"
MIN_SEEN = 20  # enough mid-sentence sightings for the capitalisation share to mean something
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def fold(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(ch))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True, help="lang:token_budget|all")
    args = ap.parse_args()
    rows = []
    for spec in args.corpus:
        lang, _, budget = spec.partition(":")
        limit = None if budget in ("", "all") else int(budget)
        seen: Counter = Counter()
        capital: Counter = Counter()
        used = 0
        for line in (CORPORA / f"{lang}.txt").open(encoding="utf-8"):
            for sentence in _SENT.split(unicodedata.normalize("NFC", line.strip())):
                words = _WORD.findall(sentence)
                for w in words[1:]:  # sentence-initial capitals are orthography, not evidence
                    if w.isupper() and len(w) > 1:
                        continue  # ALL-CAPS (acronyms, shouting) says nothing about names
                    k = fold(w)
                    seen[k] += 1
                    capital[k] += w[:1].isupper()
                used += len(words)
            if limit and used >= limit:
                break
        kept = 0
        for k, n in seen.items():
            if n >= MIN_SEEN and capital[k] / n < 0.5:
                rows.append({"lang": lang, "surface": k, "kind": "learned_common", "n": n,
                             "cap_share": round(capital[k] / n, 3),
                             "source": f"casing over experiments/dbmodel/data/{lang}.txt ({used:,} tokens)",
                             "license": "CC-BY-SA (Wikipedia-derived corpus)",
                             "retrieved_at": datetime.now(timezone.utc).isoformat()})
                kept += 1
        print(f"  {lang}: {used:,} tokens, {len(seen):,} word types, {kept:,} learned ordinary words")
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):,} rows -> {OUT}")
    lookup = {(r["lang"], r["surface"]): r for r in rows}
    for lang, w in [("en", "amounts"), ("en", "acquire"), ("en", "climatic"), ("en", "lagos"), ("en", "london"),
                    ("en", "trustees"), ("yo", "ilu"), ("pcm", "wetin"), ("pcm", "dey")]:
        r = lookup.get((lang, w))
        print(f"  {lang}:{w:9} -> {'ordinary' if r else 'not ordinary (name or unseen)'}"
              + (f" (n={r['n']}, cap={r['cap_share']})" if r else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
