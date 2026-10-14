"""conv_refusal.py — learn "will my answer be right?" on real personal conversations.

End to end on LoCoMo (e2e_eval.py) the "I don't know" model learned on Wikipedia/search data did
not hold: the current pair gave a confident wrong answer to 30.6% of answerable questions and made
up an answer to 34.1% of questions whose answer is not in the conversation. In a long chat a wrong
memory looks plausible; the signals differ from Wikipedia. So the decision is learned where it is
used, from data, no rule:
  train   LoCoMo conversations 0-1 only: every question goes through find -> read; the label is
          whether the answer it would give is right (word F1 >= 0.5 against the gold answer);
          kind-5 questions (the fact is not in the conversation) are always "should refuse"
  model   logistic over the same three signals (meaning covered, lead, answer confidence),
          classes weighted equally
  test    conversations 2-9, never trained on: right / wrong / refused on answerable questions,
          refused / made up on kind-5 questions - the same tally as e2e_eval.py
Saves checkpoints/<pointer>.<finder>.conv_refusal.json; the pick step uses it when it beats the
current decision on the test conversations.
Run: .venv/Scripts/python.exe -m mlm.conv_refusal
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ROOT / "experiments" / "neural"
sys.path.insert(0, str(NEURAL))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
from answer_pointer import Pointer, encode, predict  # noqa: E402
from learned_refusal import fit_logistic  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
from memory_index import FusedIndex, MemoryIndex, background_df  # noqa: E402
from written_answers import f1  # noqa: E402

PAIRS = {"word_vote": ("pointer_school2_tune2", None), "fused": ("pointer_wide_school_conv2", "finder_school2_tune2")}


def conversations():
    data = json.loads((NEURAL / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))
    for ci, conv in enumerate(data):
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield ci, [f"{t['speaker']}: {t['text']}" for t in turns], [q for q in conv["qa"] if q.get("category") in (1, 2, 4, 5)]


def cases(pointer: str, finder_name: str | None, shadow, bg) -> list[dict]:
    ck = torch.load(L.CKPT / f"{pointer}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.cpu().eval()
    ptr = Pointer(model.embed.weight.shape[1])
    ptr.load_state_dict(ck["pointer"])
    ptr.eval()
    finder = None
    if finder_name:
        from dense_finder import load_finder
        finder = load_finder(finder_name)
    out = []
    for ci, mems, qa in conversations():
        idx = FusedIndex(shadow, finder, vocab, 0.5, bg) if finder else MemoryIndex(shadow, bg)
        for m in mems:
            idx.add(m)
        for q in qa:
            j, cov, lead = idx.best(q["question"])
            ids, null, start, pt = encode(q["question"], mems[j], vocab)
            with torch.no_grad():
                best, nul, ans = predict(model, ptr, ids, null, start, pt)
            right = q["category"] != 5 and bool(ans) and f1(ans, [str(q.get("answer", ""))])[1] >= 0.5
            out.append({"conv": ci, "cat": q["category"], "x": [cov, lead, best - nul], "has_answer": bool(ans),
                        "label": int(right)})
    return out


def tally(rows, decide) -> dict:
    a = [r for r in rows if r["cat"] != 5]
    adv = [r for r in rows if r["cat"] == 5]
    said = lambda r: r["has_answer"] and decide(r)
    return {"answerable": {"n": len(a), "right_pct": round(100 * sum(said(r) and r["label"] for r in a) / len(a), 1),
                           "wrong_pct": round(100 * sum(said(r) and not r["label"] for r in a) / len(a), 1),
                           "refused_pct": round(100 * sum(not said(r) for r in a) / len(a), 1)},
            "adversarial": {"n": len(adv), "refused_pct": round(100 * sum(not said(r) for r in adv) / len(adv), 1),
                            "made_up_pct": round(100 * sum(said(r) for r in adv) / len(adv), 1)}}


def main() -> int:
    torch.set_num_threads(4)
    shadow, bg = PL.cll(), background_df()
    res = {}
    for kind, (pointer, finder) in PAIRS.items():
        rows = cases(pointer, finder, shadow, bg)
        tr = [r for r in rows if r["conv"] < 2]
        te = [r for r in rows if r["conv"] >= 2]
        mu = [sum(r["x"][i] for r in tr) / len(tr) for i in range(3)]
        sd = [max((sum((r["x"][i] - mu[i]) ** 2 for r in tr) / len(tr)) ** 0.5, 1e-6) for i in range(3)]
        zx = lambda x: [(a - m) / s for a, m, s in zip(x, mu, sd)]
        w = fit_logistic([zx(r["x"]) for r in tr], [r["label"] for r in tr])
        learned = lambda r: (w[0] + sum(a * b for a, b in zip(w[1:], zx(r["x"])))) > 0
        old = json.loads((L.CKPT / f"{pointer}.{kind}.refusal.json").read_text(encoding="utf-8"))["model"]
        oz = lambda x: [(a - m) / s for a, m, s in zip(x, old["mean"], old["sd"])]
        previous = lambda r: (old["weights"][0] + sum(a * b for a, b in zip(old["weights"][1:], oz(r["x"])))) > 0
        res[kind] = {"pointer": pointer, "finder": finder, "train_cases_conversations_0_1": len(tr),
                     "test_conversations_2_9": {"previous_decision": tally(te, previous),
                                                "learned_on_conversations": tally(te, learned)},
                     "model": {"weights": w, "mean": mu, "sd": sd, "features": ["coverage", "lead", "pointer_margin"]}}
        print(kind, json.dumps(res[kind]["test_conversations_2_9"]), flush=True)
        (L.CKPT / f"{pointer}.{kind}.conv_refusal.json").write_text(json.dumps(res[kind], indent=2), encoding="utf-8")
    (NEURAL / "results" / "conv_refusal.json").write_text(
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in res.items()}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
