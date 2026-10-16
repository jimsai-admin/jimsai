"""gate_bench.py — when should the reader be shown NO memories?

The meaning finder always returns the 5 nearest memories, relevant or not. With 200 other memories stored,
"What is 2 + 7?" was shown a stranger's memory with numbers and answered "19" citing it (crowded product
checks, 2026-10-16); the word finder showed nothing and the reader said 9. A person does not search their
memories to add 2 + 7. So: show a memory only if it is close enough to the question, with "close enough"
measured, not chosen:
  personal  LongMemEval questions (full histories): similarity of the question to its evidence memories
  general   GSM8K test questions, terse sums from GSM8K train's calculator steps ("48/2=?"), ARC questions,
            each asked against a real user's history: similarity to the nearest memory (none is evidence)
  gate      the similarity that best separates "evidence for a personal question" from "nearest memory for a
            general question" (balanced accuracy, TRAIN half); TEST half reports both sides; the owner's own
            questions among 279 memories must keep their memory in view
Saves results/gate_bench.json.
Run (Kaggle, internet on): gate_bench.py
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import torch

from finder_bench import MODELS, OWNER_FACTS, OWNER_QS
from lme import load

HERE = Path(__file__).parent
NAME = "BAAI/bge-small-en-v1.5"


def main() -> int:
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    qp, mp = next((q, m) for n, q, m in MODELS if n == NAME)
    m = SentenceTransformer(NAME, device="cuda" if torch.cuda.is_available() else "cpu")
    m.max_seq_length = 256
    enc = lambda xs, p: m.encode([p + x for x in xs], batch_size=256, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)
    rng = random.Random(9)
    qs = [q for q in load("s") if not q["abstention"] and q["evidence"]]
    hists = [[t for t in q["memories"] if t.startswith("user: ")] for q in qs]
    mem_text = list(dict.fromkeys(t for q in qs for t in q["memories"]))
    ME = dict(zip(mem_text, enc(mem_text, mp)))
    QE = dict(zip([q["question"] for q in qs], enc([q["question"] for q in qs], qp)))
    personal = {"train": [], "test": []}
    for q in qs:
        ev = [q["memories"][i] for i in q["evidence"]]
        personal[q["split"]].append(float(max(ME[t] @ QE[q["question"]] for t in ev)))

    gsm_test = load_dataset("openai/gsm8k", "main", split="test").select(range(300))
    terse = []
    for r in load_dataset("openai/gsm8k", "main", split="train"):
        hit = re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"])
        if hit:
            terse.append(f"{hit[0][0].strip()}=?")
        if len(terse) >= 300:
            break
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(300))
    general = [("gsm8k", r["question"]) for r in gsm_test] + [("terse_sum", t) for t in terse] + \
              [("arc", r["question"]) for r in arc] + [("owner_general", "What is 2 + 7?"), ("owner_general", "2 + 6 =?"),
                                                       ("owner_general", "Tell me a story?"), ("owner_general", "hi")]
    GE = enc([t for _, t in general], qp)
    gen = {"train": [], "test": []}
    by_kind = {}
    for i, ((kind, _), e) in enumerate(zip(general, GE)):
        h = hists[rng.randrange(len(hists))]
        top = float(max(ME[t] @ e for t in h)) if h else 0.0
        gen["train" if i % 2 == 0 else "test"].append(top)
        by_kind.setdefault(kind, []).append(top)

    def acc(t, split):
        keep = float(np.mean([s >= t for s in personal[split]]))
        none = float(np.mean([s < t for s in gen[split]]))
        return keep, none
    grid = [round(x / 200, 3) for x in range(0, 201)]
    balanced = max(grid, key=lambda t: (sum(acc(t, "train")) / 2, -t))
    # the goal ranks the two mistakes: losing a memory that answers the person breaks "never forgets you",
    # an extra memory shown to a general question is usually ignored and the evidence margin labels the reply;
    # so: keep >= 95% of real evidence (train), then show general questions as few memories as possible
    ok = [t for t in grid if acc(t, "train")[0] >= 0.95]
    gate = max(ok) if ok else 0.0
    keep, none = acc(gate, "test")
    curve = {str(t): dict(zip(("personal_kept_pct", "general_none_pct"), (round(100 * x, 1) for x in acc(t, "test"))))
             for t in grid[100:150:5]}

    # the owner's questions among a real user's 273 memories
    host = next(q for q in qs if q["split"] == "test")
    owner_mems = [t for t in host["memories"] if t.startswith("user: ")] + [f"user: {f}" for f in OWNER_FACTS]
    OE = enc(owner_mems, mp)
    owner = {}
    for qq, gold in OWNER_QS:
        sims = OE @ enc([qq], qp)[0]
        owner[qq] = {"gold_similarity": round(float(sims[len(owner_mems) - len(OWNER_FACTS) + gold]), 3),
                     "kept_in_view": bool(sims[len(owner_mems) - len(OWNER_FACTS) + gold] >= gate),
                     "memories_passing_gate": int((sims >= gate).sum())}
    res = {"model": NAME, "gate": gate, "rule": "keep >= 95% of evidence on train, then fewest memories for general questions",
           "balanced_gate": balanced, "balanced_test": dict(zip(("personal_kept_pct", "general_none_pct"),
                                                                (round(100 * x, 1) for x in acc(balanced, "test")))),
           "test_curve": curve,
           "test": {"personal_evidence_kept_pct": round(100 * keep, 1), "general_shown_no_memory_pct": round(100 * none, 1)},
           "general_nearest_similarity_by_kind": {k: {"mean": round(float(np.mean(v)), 3), "shown_nothing_pct":
                                                      round(100 * float(np.mean([s < gate for s in v])), 1)} for k, v in by_kind.items()},
           "personal_evidence_similarity_mean": round(float(np.mean(personal["test"])), 3),
           "owner": owner}
    print(json.dumps(res, indent=1), flush=True)
    (HERE / "results" / "gate_bench.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
