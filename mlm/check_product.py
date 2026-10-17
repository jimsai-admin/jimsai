"""check_product.py — the cases a real person tried, run through the real core, before any model ships.

Each case was typed by the project owner in the running app (2026-10-15) or is a basic expectation:
  tell five first-person facts, then ask in their own words
  "Where did i attend my school?" after "I schooled in AUCA"   (the exact-word finder failed this)
  "How old is Iyiola?" after "My brother - Iyiola is 21"
  "What is my name" / "How old am i"
  a personal fact never told -> must not be answered from another memory
  "What is 2 + 7?" -> a general task must still be solved
Prints PASS / FAIL per case; exit code 0 only if every case passes.
Run (Kaggle): ../../mlm/check_product.py --picks ../../mlm/picks.candidate.json
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _num(text: str, n: str) -> bool:
    """The number as a whole number: "19" does not contain the answer 9 (a crowded run passed "19" for 2 + 7)."""
    import re
    return re.search(rf"(?<![\d.]){n}(?!\d|\.\d)", text) is not None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", default="", help="a picks file to test instead of mlm/picks.json")
    ap.add_argument("--crowd", type=int, default=0, help="first store this many things a real LongMemEval user said "
                    "(test half), so the owner's facts sit among many memories, as after weeks of use")
    a = ap.parse_args()
    if a.picks:
        os.environ["JIMS_MLM_PICKS"] = str(Path(a.picks).resolve())
    from mlm.brain import Brain
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        b = Brain("product", Path(d))
        if a.crowd:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "neural"))
            from lme import load
            crowd = []
            for q in load("s"):
                if q["split"] == "test":
                    crowd += [t[len("user: "):] for t in q["memories"] if t.startswith("user: ")]
                if len(crowd) >= a.crowd:
                    break
            for t in crowd[:a.crowd]:
                b.tell(t)
            print(f"stored {len(b.rows)} other memories first", flush=True)
        told_ok = True
        for fact in ["My name is Ajibewa Irekanmi", "I am 23 years old", "My brother - Iyiola is 21",
                     "My mum's name is Asabi", "I schooled in AUCA",
                     # typed by the owner; the first hearing head took it for a question (tell 47% vs ask 48%)
                     "So middle name is Johnson, I am a programmer with about 6+ years of experience. I love to build "
                     "and love build solutions to any problems like and engineer"]:
            r = b.handle(fact)
            told_ok &= r.kind == "tell"
            print(f"{'PASS' if r.kind == 'tell' else 'FAIL'} tell {fact[:60]!r} -> heard as {r.kind}", flush=True)
        cases = [
            ("What is my name", lambda r: r.known and "ajibewa" in r.text.lower()),
            ("Where did i attend my school?", lambda r: r.known and "auca" in r.text.lower()),
            ("How old is Iyiola?", lambda r: r.known and _num(r.text, "21")),
            ("How old am i", lambda r: r.known and _num(r.text, "23")),
            ("What is my sister's name?", lambda r: not r.known or not r.memory_ids),   # never told: no memory may be cited
            ("What is 2 + 7?", lambda r: r.known and _num(r.text, "9") and not r.memory_ids),   # solved, and no false citation
        ]
        cases.append(("What is my middle name?", lambda r: r.known and "johnson" in r.text.lower()))
        # typed by the owner 2026-10-15: an answer that needs two memories, and two questions in one message
        cases.append(("What is my full name?", lambda r: r.known and "ajibewa" in r.text.lower() and "johnson" in r.text.lower()))
        cases.append(("middle name? and what is 2 + 4=?", lambda r: r.known and "johnson" in r.text.lower() and _num(r.text, "6")))
        ok = told_ok
        for q, test in cases:
            r = b.handle(q)
            passed = bool(test(r))
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'} {q!r} -> {'I do not know' if not r.known else repr(r.text)} "
                  f"(cited {r.memory_ids}, source {r.why.get('source')}, {r.why.get('ms_total')} ms)", flush=True)
        b.db.close()
    print("ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
