"""learn_answer_types.py — what KIND of answer each question word asks for, learned from data.

"How many …" wants a quantity, "When …" a date, "Who …" a name. Rather than writing that
down (a per-language rule table), it is LEARNED from real question-answer pairs: for each
question opener (a sourced interrogative from grammar.jsonl in the opening words, plus the
next word when the data supports it, e.g. "how many"), the features of the gold answers:
  p_digit  share of answers containing a digit
  p_cap    share of answers starting with a capital letter (name-like)
  len_med  median answer length in words
Any language's QA data teaches its own question words the same way.

Source: SQuAD v2 train (Rajpurkar et al., CC-BY-SA-4.0), 130k questions (87k answerable).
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
MIN_SPECIFIC = 200  # an opener+next-word key is kept only with this much evidence


def main() -> int:
    import pyarrow.parquet as pq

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
    for row in pq.read_table(raw, columns=["question", "answers"]).to_pylist():
        answers = row["answers"]["text"]
        if not answers:
            continue
        words = re.findall(r"[\w']+", row["question"].lower())
        idx = next((i for i, w in enumerate(words[:3]) if w in interrogatives), None)
        if idx is None:
            continue
        a = answers[0].strip()
        f = (int(any(c.isdigit() for c in a)), int(a[:1].isupper()), len(a.split()))
        feats[words[idx]].append(f)
        if idx + 1 < len(words):
            feats[f"{words[idx]} {words[idx + 1]}"].append(f)
        n += 1
    table = {}
    for key, fs in feats.items():
        if " " in key and len(fs) < MIN_SPECIFIC:
            continue
        if len(fs) < 50:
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
    raise SystemExit(main())
