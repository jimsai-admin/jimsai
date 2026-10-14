"""locomo_recall.py — does JimsAI find the right memory of a long, messy personal conversation?

LoCoMo (Maharana et al. 2024, snap-research/locomo, CC BY-NC 4.0; data kept out of the repo):
10 very long multi-session conversations between two people (~600 turns each), with ~2,000
questions about their lives, each tied to the turn(s) that hold the answer ("evidence").
Every turn is stored as one memory ("<speaker>: <text>"); a question is asked of its own
conversation's memories. Reported per question category, top-1 and top-5:
  1 multi-hop  2 temporal  3 inference  4 single-hop   (5 = adversarial, no answer: refusal test)
and the same finder on the earlier real-world sets (SQuAD, Natural Questions, TriviaQA-web) so a
gain on personal memory cannot hide a loss elsewhere.
Run: .venv/Scripts/python.exe experiments/neural/locomo_recall.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from memory_index import MemoryIndex, background_df  # noqa: E402

LOCOMO = HERE / "data" / "locomo" / "locomo10.json"
CATS = {1: "multi_hop", 2: "temporal", 3: "inference", 4: "single_hop"}


def conversations():
    for conv in json.loads(LOCOMO.read_text(encoding="utf-8")):
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield turns, [q for q in conv["qa"] if q.get("evidence")]


def main() -> int:
    sh = PL.cll()
    bg = background_df()
    finders = {"concept_index": lambda: PL.ConceptIndex(sh), "word_vote": lambda: MemoryIndex(sh, bg)}
    res: dict = {}
    for name, make in finders.items():
        hit1, hit5, cnt = defaultdict(int), defaultdict(int), defaultdict(int)
        for turns, qa in conversations():
            idx = make()
            ids = []
            for t in turns:
                idx.add(f"{t['speaker']}: {t['text']}")
                ids.append(t["dia_id"])
            for q in qa:
                cat = CATS.get(q["category"])
                if not cat:
                    continue
                top = idx.link_top(q["question"], 5)
                ev = set(q["evidence"])
                cnt[cat] += 1
                hit1[cat] += ids[top[0]] in ev
                hit5[cat] += any(ids[j] in ev for j in top)
        n = sum(cnt.values())
        res[name] = {"locomo": {c: {"top1_pct": round(100 * hit1[c] / cnt[c], 1), "top5_pct": round(100 * hit5[c] / cnt[c], 1), "n": cnt[c]} for c in cnt}}
        res[name]["locomo"]["all"] = {"top1_pct": round(100 * sum(hit1.values()) / n, 1), "top5_pct": round(100 * sum(hit5.values()) / n, 1), "n": n}
        print(name, "locomo", json.dumps(res[name]["locomo"]["all"]), flush=True)
        for data in ("squad", "nq", "trivia"):
            items, extra = (real_qa.load("squad", 100), []) if data == "squad" else real_qa.load_chunked(data, 100)
            idx = make()
            for c, _ in items:
                idx.add(c)
            for c in extra:
                idx.add(c)
            right = sum(idx.link(r["question"]) == k for k, (_, r) in enumerate(items))
            res[name][data] = {"top1_pct": round(100 * right / len(items), 1)}
            print(name, data, json.dumps(res[name][data]), flush=True)
    (L.RESULTS / "locomo_recall.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
