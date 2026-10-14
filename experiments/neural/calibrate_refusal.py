"""calibrate_refusal.py — the "I don't know" threshold for a saved answer pointer, set properly.

Held-out questions only (never the console's or any test's): 150 SQuAD validation + 150 real
Natural Questions, each shown with its true memory (should answer) and with an unrelated memory
(should refuse). The threshold maximises balanced accuracy, so neither case can win by size.
Saves checkpoints/<pointer>.threshold.json, which jimsai_console.py reads.
Run: .venv/Scripts/python.exe experiments/neural/calibrate_refusal.py pointer_school2_tune2
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import Pointer, encode, predict  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "pointer_school2_tune2"
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.eval()
    ptr = Pointer(model.embed.weight.shape[1])
    ptr.load_state_dict(ck["pointer"])
    ptr.eval()
    test_docs = {c for c, _ in real_qa.load("squad", 100)} | {c for c, _ in real_qa.load_chunked("nq", 100)[0]}
    held = [x for x in real_qa.load("squad", 400, seed=41) if x[0] not in test_docs][:150]
    held += real_qa.load_chunked("nq", 150, seed=41, exclude=test_docs)[0]
    rng = random.Random(43)
    pos, neg = [], []
    for c, r in held:
        for text, bucket in ((c, pos), (rng.choice([x for x, _ in held if x != c]), neg)):
            ids, null, start, pt = encode(r["question"], text, vocab)
            best, nul, _ = predict(model, ptr, ids, null, start, pt)
            bucket.append(best - nul)
    cands = sorted(set(pos + neg))
    def balanced(t):
        return (sum(m > t for m in pos) / len(pos) + sum(m <= t for m in neg) / len(neg)) / 2
    thr = max(cands, key=balanced)
    out = {"pointer": name, "threshold": round(thr, 3), "balanced_accuracy": round(balanced(thr), 3),
           "answers_true_memory_pct": round(100 * sum(m > thr for m in pos) / len(pos), 1),
           "refuses_unrelated_memory_pct": round(100 * sum(m <= thr for m in neg) / len(neg), 1),
           "held_out_questions": len(held)}
    (L.CKPT / f"{name}.threshold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
