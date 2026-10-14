"""finder_ablation.py — does the memory finder need the CLL concept layer (and its hand rules)?

CLL brings meanings, but also hand rules: typo repair by letter anagrams, name guesses from word
length and capitals, sentence-start rules, common/closed word lists. Removing CLL removes them all.
Same held-out questions for every configuration:
  LoCoMo conversations 2-9 (1,305 questions; 0-1 set the fusion weight earlier), every turn a memory
  Natural Questions (300) and TriviaQA-web (300): long documents as ~200-word chunks
  configurations: word vote with CLL | word vote words-only | rule+learned with CLL | rule+learned words-only
Run: .venv/Scripts/python.exe experiments/neural/finder_ablation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from dense_finder import load_finder  # noqa: E402
from memory_index import FusedIndex, MemoryIndex, background_df  # noqa: E402

torch.set_num_threads(4)


def locomo():
    data = json.loads((HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))
    for conv in data[2:]:
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield ([f"{t['speaker']}: {t['text']}" for t in turns], [t["dia_id"] for t in turns],
               [q for q in conv["qa"] if q.get("evidence") and q.get("category") in (1, 2, 3, 4)])


def main() -> int:
    shadow, bg = PL.cll(), background_df()
    finder = load_finder("finder_school2_tune2")
    vocab = torch.load(L.CKPT / "school2.pt", map_location="cpu")["vocab"]
    cache: dict = {}
    configs = {
        "word_vote_with_cll": lambda: MemoryIndex(shadow, bg),
        "word_vote_words_only": lambda: MemoryIndex(None, bg),
        "rule_plus_learned_with_cll": lambda: FusedIndex(shadow, finder, vocab, 0.5, bg, cache),
        "rule_plus_learned_words_only": lambda: FusedIndex(None, finder, vocab, 0.5, bg, cache),
    }
    convs = list(locomo())
    nq = real_qa.load_chunked("nq", 300, seed=71)
    tr = real_qa.load_chunked("trivia", 300, seed=71)
    res = {}
    for name, make in configs.items():
        h1 = h5 = n = 0
        for mems, ids, qa in convs:
            idx = make()
            for m in mems:
                idx.add(m)
            for q in qa:
                top = [j for _, j in idx.rank(q["question"])[:5]]
                ev = set(q["evidence"])
                h1 += ids[top[0]] in ev
                h5 += any(ids[j] in ev for j in top)
                n += 1
        r = {"locomo_top1": round(100 * h1 / n, 1), "locomo_top5": round(100 * h5 / n, 1), "locomo_questions": n}
        for data, (items, extra) in (("nq", nq), ("trivia", tr)):
            idx = make()
            for c, _ in items:
                idx.add(c)
            for c in extra:
                idx.add(c)
            r[f"{data}_top1"] = round(100 * sum(idx.rank(q["question"])[0][1] == k for k, (_, q) in enumerate(items)) / len(items), 1)
        res[name] = r
        print(name, json.dumps(r), flush=True)
    (L.RESULTS / "finder_ablation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
