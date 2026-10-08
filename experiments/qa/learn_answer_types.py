"""learn_answer_types.py — what KIND of answer each question word asks for, learned from data.

"How many …" wants a quantity, "When …" a date, "Who …" a name. Rather than writing that
down (a per-language rule table), it is LEARNED from real question-answer pairs: for each
question opener (a sourced interrogative from grammar.jsonl in the opening words, plus the
next word when the data supports it, e.g. "how many"), the features of the gold answers:
  p_digit  share of answers containing a digit
  p_cap    share of answers starting with a capital letter (name-like)
  len_med  median answer length in words
Any language's QA data teaches its own question words the same way.

Sources: SQuAD v2 train (Rajpurkar et al., CC-BY-SA-4.0), 130k questions (87k answerable);
plus any extra (question, answer) CSV given with --extra (e.g. NaijaRC Yoruba train:
the correct option text is the answer). Openers are also LEARNED from the data itself —
the first word(s) that recur at the start of real questions — so a language whose
question words Wiktionary does not document ("Kí ni …") still gets its own types.
Output: experiments/concept_model/data/answer_types.json (+ provenance). Publish to R2 with
the other CLL artifacts.

Run: .venv/Scripts/python.exe experiments/qa/learn_answer_types.py
"""

from __future__ import annotations

import json
import re
import statistics
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "concept_model" / "data"
URL = "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/train-00000-of-00001.parquet"
MIN_SPECIFIC = 200  # an opener+next-word key is kept only with this much evidence...
MIN_SMALL_LANG = 5  # ...or this much, so a low-resource language's few examples still count


def _pairs_from_extra(path: Path):
    """(question, answer) from a CSV: NaijaRC-style (options_A..D + Answer letter) or
    plain (question, answer) columns."""
    import csv

    for row in csv.DictReader(path.open(encoding="utf-8")):
        if "Answer" in row and f"options_{row['Answer'].strip()}" in row:
            yield row["question"], row[f"options_{row['Answer'].strip()}"]
        elif "answer" in row:
            yield row["question"], row["answer"]


def main(argv: list[str] | None = None) -> int:
    import argparse

    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[], help="CSV of (question, answer) pairs")
    args = ap.parse_args(argv)

    raw = DATA / "squad_v2_train.parquet"
    if not raw.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "JimsAI-research/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r:
            raw.write_bytes(r.read())
    interrogatives = {
        json.loads(line)["surface"].lower()
        for line in (DATA / "grammar.jsonl").open(encoding="utf-8")
        if json.loads(line).get("role") == "interrogative"
    }
    feats: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    n = 0
    def pairs():
        for row in pq.read_table(raw, columns=["question", "answers"]).to_pylist():
            if row["answers"]["text"]:
                yield row["question"], row["answers"]["text"][0]
        for extra in args.extra:
            yield from _pairs_from_extra(Path(extra))

    for question, answer in pairs():
        words = re.findall(r"[\w']+", question.lower())
        if not words:
            continue
        a = answer.strip()
        f = (int(any(c.isdigit() for c in a)), int(a[:1].isupper()), len(a.split()))
        keys = {words[0]}  # learned opener: whatever word starts real questions
        if len(words) > 1:
            keys.add(f"{words[0]} {words[1]}")
        idx = next((i for i, w in enumerate(words[:3]) if w in interrogatives), None)
        if idx is not None:  # sourced interrogative after a discourse marker
            keys.add(words[idx])
            if idx + 1 < len(words):
                keys.add(f"{words[idx]} {words[idx + 1]}")
        for k in keys:
            feats[k].append(f)
        n += 1
    table = {}
    for key, fs in feats.items():
        if " " in key and len(fs) < MIN_SPECIFIC and len(fs) < MIN_SMALL_LANG:
            continue
        if len(fs) < MIN_SMALL_LANG:
            continue
        table[key] = {
            "n": len(fs),
            "p_digit": round(sum(f[0] for f in fs) / len(fs), 4),
            "p_cap": round(sum(f[1] for f in fs) / len(fs), 4),
            "len_med": statistics.median(f[2] for f in fs),
        }
    out = {"_provenance": {"source": "SQuAD v2 train", "license": "CC-BY-SA-4.0", "url": URL,
                           "questions_used": n, "retrieved_at": datetime.now(timezone.utc).isoformat()},
           "openers": dict(sorted(table.items(), key=lambda kv: -kv[1]["n"]))}
    (DATA / "answer_types.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"learned {len(table)} opener types from {n} answered questions")
    for k, v in list(out["openers"].items())[:14]:
        print(f"  {k:14} n={v['n']:6} digit={v['p_digit']:.2f} cap={v['p_cap']:.2f} len_med={v['len_med']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())  # argv from sys.argv
