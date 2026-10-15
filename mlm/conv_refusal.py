"""conv_refusal.py — learn "will my answer be right?" on real personal conversations.

End to end on LoCoMo (e2e_eval.py) the "I don't know" model learned on Wikipedia/search data did
not hold: the current pair gave a confident wrong answer to 30.6% of answerable questions and made
up an answer to 34.1% of questions whose answer is not in the conversation. In a long chat a wrong
memory looks plausible; the signals differ from Wikipedia. So the decision is learned where it is
used, from data, no rule:
  sizes   a personal brain holds 1 memory on day one and thousands later, so training also uses
          stores of 1, 3, 10 and 30 memories drawn from conversations 0-1 (answer present or
          removed); a decision fit only on ~500-turn stores answered "who is the president of
          france" from a single unrelated memory (check_server.py)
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
from answer_pointer import DEV, Pointer, encode, predict  # noqa: E402
from learned_refusal import fit_logistic  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
from memory_index import FusedIndex, MemoryIndex, background_df  # noqa: E402
from written_answers import f1  # noqa: E402

PAIRS = {"word_vote": ("pointer_school2_tune2", None), "fused": ("pointer_wide_school_conv2", "finder_school2_tune2")}
if "--only-fused" in sys.argv:
    PAIRS = {"fused": PAIRS["fused"]}


def conversations():
    from conv_pointer import LOCOMO_URL, fetch                 # downloads it where it is missing (Kaggle)
    data = json.loads(fetch(LOCOMO_URL, NEURAL / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))
    for ci, conv in enumerate(data):
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield ci, [f"{t['speaker']}: {t['text']}" for t in turns], [q for q in conv["qa"] if q.get("category") in (1, 2, 4, 5)],             [t["dia_id"] for t in turns]


def cases(pointer: str, finder_name: str | None, shadow, bg) -> list[dict]:
    ck = torch.load(L.CKPT / f"{pointer}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.to(DEV).eval()                  # GPU on Kaggle, CPU elsewhere
    ptr = Pointer(model.embed.weight.shape[1])
    ptr.load_state_dict(ck["pointer"])
    ptr.to(DEV).eval()
    finder = None
    if finder_name:
        from dense_finder import load_finder
        finder = load_finder(finder_name)
        if torch.cuda.is_available():
            finder = finder.cuda()
    import random
    out = []
    rng = random.Random(97)
    cache: dict = {}
    def make():
        return FusedIndex(shadow, finder, vocab, 0.5, bg, cache) if finder else MemoryIndex(shadow, bg)
    def run(store: list[str], q: dict, size, ci, present: bool):
        idx = make()
        for m in store:
            idx.add(m)
        j, cov, lead = idx.best(q["question"])
        ids, null, start, pt = encode(q["question"], store[j], vocab)
        with torch.no_grad():
            best, nul, ans = predict(model, ptr, ids, null, start, pt)
        right = present and q["category"] != 5 and bool(ans) and f1(ans, [str(q.get("answer", ""))])[1] >= 0.5
        out.append({"conv": ci, "cat": q["category"], "size": size, "present": present, "x": [cov, lead, best - nul],
                    "has_answer": bool(ans), "label": int(right)})
    for ci, mems, qa, dia in conversations():
        for q in qa:                                          # the full conversation as the store
            run(mems, q, "full", ci, True)
        for q in qa:                                          # small stores (train and test both get them)
            ev = [dia.index(e) for e in (q.get("evidence") or []) if e in dia]
            for size in (1, 3, 10, 30):
                others = rng.sample([i for i in range(len(mems)) if i not in ev], size)
                if q["category"] != 5 and ev and size > len(ev):
                    run([mems[i] for i in ev + others[:size - len(ev)]], q, size, ci, True)
                run([mems[i] for i in others], q, size, ci, False)     # answer absent
    return out


def tally(rows, decide) -> dict:
    # answerable: the fact is in the store; otherwise (kind 5, or the answer removed) any answer is made up
    a = [r for r in rows if r["cat"] != 5 and r.get("present", True)]
    adv = [r for r in rows if r["cat"] == 5 or not r.get("present", True)]
    said = lambda r: r["has_answer"] and decide(r)
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    return {"answerable": {"n": len(a), "right_pct": pc(sum(said(r) and r["label"] for r in a), len(a)),
                           "wrong_pct": pc(sum(said(r) and not r["label"] for r in a), len(a)),
                           "refused_pct": pc(sum(not said(r) for r in a), len(a))},
            "adversarial": {"n": len(adv), "refused_pct": pc(sum(not said(r) for r in adv), len(adv)),
                            "made_up_pct": pc(sum(said(r) for r in adv), len(adv))}}


def main() -> int:
    torch.set_num_threads(4)
    # --words-only: the finder without the CLL concept layer (finder_ablation.py: same quality)
    shadow, bg = (None if "--words-only" in sys.argv else PL.cll()), background_df()
    res = {}
    for kind, (pointer, finder) in PAIRS.items():
        rows = cases(pointer, finder, shadow, bg)
        tr = [r for r in rows if r["conv"] < 2]
        te = [r for r in rows if r["conv"] >= 2 and r["size"] == "full"]
        te_small = [r for r in rows if r["conv"] >= 2 and r["size"] != "full"]
        mu = [sum(r["x"][i] for r in tr) / len(tr) for i in range(3)]
        sd = [max((sum((r["x"][i] - mu[i]) ** 2 for r in tr) / len(tr)) ** 0.5, 1e-6) for i in range(3)]
        zx = lambda x: [(a - m) / s for a, m, s in zip(x, mu, sd)]
        w = fit_logistic([zx(r["x"]) for r in tr], [r["label"] for r in tr])
        learned = lambda r: (w[0] + sum(a * b for a, b in zip(w[1:], zx(r["x"])))) > 0
        old_file = L.CKPT / f"{pointer}.{kind if shadow is not None else ('words' if kind == 'word_vote' else 'fusedwords')}.refusal.json"
        old = json.loads(old_file.read_text(encoding="utf-8"))["model"]
        oz = lambda x: [(a - m) / s for a, m, s in zip(x, old["mean"], old["sd"])]
        previous = lambda r: (old["weights"][0] + sum(a * b for a, b in zip(old["weights"][1:], oz(r["x"])))) > 0
        res[kind] = {"pointer": pointer, "finder": finder, "train_cases_conversations_0_1": len(tr),
                     "test_conversations_2_9": {"previous_decision": tally(te, previous),
                                                "learned_on_conversations": tally(te, learned)},
                     "test_small_stores_conversations_2_9": {
                         str(z): {"previous_decision": tally([r for r in te_small if r["size"] == z], previous),
                                  "learned_on_conversations": tally([r for r in te_small if r["size"] == z], learned)}
                         for z in (1, 3, 10, 30)},
                     "model": {"weights": w, "mean": mu, "sd": sd, "features": ["coverage", "lead", "pointer_margin"]}}
        print(kind, json.dumps(res[kind]["test_conversations_2_9"]), flush=True)
        tag = kind + ("_words" if shadow is None else "")
        res[kind]["finder_concept_layer"] = shadow is not None
        (L.CKPT / f"{pointer}.{tag}.conv_refusal.json").write_text(json.dumps(res[kind], indent=2), encoding="utf-8")
    (NEURAL / "results" / f"conv_refusal{'_words' if shadow is None else ''}.json").write_text(
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in res.items()}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
