"""blimp_eval.py — Stage 1 grounding: grammatical knowledge of the M-DB store (BLiMP).

BLiMP (Warstadt et al., 2020, CC-BY-4.0): 67 phenomena x 1,000 minimal pairs, each a
grammatical and an ungrammatical sentence differing minimally. A model "knows" the
phenomenon if it gives the grammatical sentence the higher probability. Published
references (whole-sentence log-probability): 5-gram 61.2%, LSTM 69.8%, GPT-2 81.5%,
human agreement 88.6%.

Scores each pair with the database-as-model store (store.LanguageStore: counts as rows,
interpolated absolute discounting) built from 1M / 4M / 16M English tokens — code frozen,
only the data changes — to see where count statistics top out at child-scale input.

Run: .venv/Scripts/python.exe experiments/dbmodel/blimp_eval.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from store import BOS, EOS, ORDER, LanguageStore, tokenize  # noqa: E402

DATA = HERE / "data" / "blimp"
API = "https://huggingface.co/api/datasets/nyu-mll/blimp/tree/main"
RAW = "https://huggingface.co/datasets/nyu-mll/blimp/resolve/main/{path}"
REFERENCES = {"5-gram": 61.2, "LSTM": 69.8, "GPT-2": 81.5, "human": 88.6}


def fetch() -> list[Path]:
    DATA.mkdir(parents=True, exist_ok=True)
    folders = [d["path"] for d in json.loads(urllib.request.urlopen(API, timeout=60).read()) if d["type"] == "directory"]
    paths = []
    for folder in folders:
        dest = DATA / f"{folder}.parquet"
        if not dest.exists():
            files = json.loads(urllib.request.urlopen(f"{API}/{folder}", timeout=60).read())
            src = next(f["path"] for f in files if f["path"].endswith(".parquet"))
            dest.write_bytes(urllib.request.urlopen(RAW.format(path=src), timeout=120).read())
        paths.append(dest)
    return paths


def sentence_logprob(store: LanguageStore, text: str) -> float:
    hist = (BOS,) * (ORDER - 1)
    total = 0.0
    for tok in tokenize(text) + [EOS]:
        total += store.logprob(hist, tok)
        hist = (hist + (tok,))[-(ORDER - 1):]
    return total


def main() -> int:
    import pyarrow.parquet as pq

    pairs = []
    for path in fetch():
        for row in pq.read_table(path).to_pylist():
            pairs.append((row["sentence_good"], row["sentence_bad"], row.get("field") or "", row.get("UID") or path.stem))
    print(f"BLiMP: {len(pairs):,} minimal pairs across {len({p[3] for p in pairs})} phenomena")
    results = {}
    for name in ("en_1M", "en_4M", "en_16M"):
        path = HERE / "data" / f"store_{name}.sqlite"
        if not path.exists():
            continue
        store = LanguageStore(path)
        t0 = time.perf_counter()
        by_field: dict[str, list[int]] = defaultdict(list)
        correct = 0
        for good, bad, field, _uid in pairs:
            ok = sentence_logprob(store, good) > sentence_logprob(store, bad)
            correct += ok
            by_field[field].append(ok)
        acc = 100 * correct / len(pairs)
        results[name] = {"accuracy": round(acc, 1),
                         "by_field": {f: round(100 * sum(v) / len(v), 1) for f, v in sorted(by_field.items())},
                         "secs": round(time.perf_counter() - t0)}
        print(f"  {name:7} accuracy {acc:5.1f}%   ({results[name]['secs']}s)   " +
              "  ".join(f"{f}={a}" for f, a in results[name]["by_field"].items()))
    print("  references: " + "  ".join(f"{k} {v}%" for k, v in REFERENCES.items()))
    out = HERE / "results" / "blimp_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"references": REFERENCES, "results": results}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
