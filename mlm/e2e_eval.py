"""e2e_eval.py — the second brain end to end on long personal conversations, per configuration.

LoCoMo conversations 2-9 (conversations 0-1 set the finder's fusion weight, so they are left
out). Every turn is stored as a memory ("<speaker>: <text>"); every question goes through the whole
path: find -> read -> decide. Two kinds of question:
  answerable   kinds 1 multi-hop, 2 temporal, 4 single-hop (3 inference has no single answer span)
               right = answered with word F1 >= 0.5 against the gold answer; wrong = answered
               otherwise (a confident wrong answer); refused = said "I don't know"
  adversarial  kind 5: the asked fact is NOT in the conversation; the only right reply is "I don't
               know"; any answer is made up
A configuration is (answer pointer, finder, its own "I don't know" model).
Run: .venv/Scripts/python.exe -m mlm.e2e_eval
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ROOT / "experiments" / "neural"
sys.path.insert(0, str(NEURAL))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
from answer_pointer import DEV, Pointer, encode, predict  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
from memory_index import FusedIndex, MemoryIndex, background_df  # noqa: E402
from written_answers import f1  # noqa: E402

CONFIGS = {
    "current: school2 pointer + word-vote finder": ("pointer_school2_tune2", None),
    "new: wide conversational pointer + rule+learned finder": ("pointer_wide_school_conv2", "finder_school2_tune2"),
}


if "--only-new" in sys.argv:                 # the run's account may hold only the new pair's models
    CONFIGS = {k: v for k, v in CONFIGS.items() if k.startswith("new")}


def conversations():
    from conv_pointer import LOCOMO_URL, fetch                 # downloads it where it is missing (Kaggle)
    data = json.loads(fetch(LOCOMO_URL, NEURAL / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))
    for ci, conv in enumerate(data):
        if ci < 2:
            continue
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield [f"{t['speaker']}: {t['text']}" for t in turns], conv["qa"]


def main() -> int:
    torch.set_num_threads(4)
    # --words-only: the finder without the CLL concept layer (finder_ablation.py: same quality)
    shadow, bg = (None if "--words-only" in sys.argv else PL.cll()), background_df()
    out = {}
    for label, (pointer, finder_name) in CONFIGS.items():
        ck = torch.load(L.CKPT / f"{pointer}.pt", map_location="cpu")
        model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
        if ck.get("tuned_brain"):
            model.load_state_dict(ck["tuned_brain"])
        model.to(DEV).eval()                  # GPU on Kaggle, CPU elsewhere
        ptr = Pointer(model.embed.weight.shape[1])
        ptr.load_state_dict(ck["pointer"])
        ptr.to(DEV).eval()
        kind = "fused" if finder_name else "word_vote"
        if shadow is None:
            kind = "fusedwords" if finder_name else "words"
        # the "I don't know" model: the conversation-trained one when asked (--conv), else the general one
        conv = L.CKPT / f"{pointer}.{('fused' if finder_name else 'word_vote') + ('_words' if shadow is None else '')}.conv_refusal.json"
        ref_file = conv if "--conv" in sys.argv else L.CKPT / f"{pointer}.{kind}.refusal.json"
        ref = json.loads(ref_file.read_text(encoding="utf-8"))["model"]
        finder = None
        if finder_name:
            from dense_finder import load_finder
            finder = load_finder(finder_name)
            if torch.cuda.is_available():
                finder = finder.cuda()
        def knows(cov, lead, margin):
            z = [(a - m) / s for a, m, s in zip([cov, lead, margin], ref["mean"], ref["sd"])]
            return ref["weights"][0] + sum(w * x for w, x in zip(ref["weights"][1:], z)) > 0
        tally = {"answerable": {"right": 0, "wrong": 0, "refused": 0, "n": 0}, "adversarial": {"refused": 0, "made_up": 0, "n": 0}}
        by_kind: dict[int, dict] = {}
        t0 = time.time()
        for mems, qa in conversations():
            idx = FusedIndex(shadow, finder, vocab, 0.5, bg) if finder else MemoryIndex(shadow, bg)
            for m in mems:
                idx.add(m)
            for q in qa:
                cat = q.get("category")
                if cat not in (1, 2, 4, 5):
                    continue
                j, cov, lead = idx.best(q["question"])
                ids, null, start, pt = encode(q["question"], mems[j], vocab)
                with torch.no_grad():
                    best, nul, ans = predict(model, ptr, ids, null, start, pt)
                answered = bool(ans) and knows(cov, lead, best - nul)
                bk = by_kind.setdefault(cat, {"right": 0, "wrong": 0, "refused": 0, "n": 0})
                bk["n"] += 1
                if cat == 5:
                    tally["adversarial"]["n"] += 1
                    tally["adversarial"]["made_up" if answered else "refused"] += 1
                    bk["wrong" if answered else "refused"] += 1
                    continue
                tally["answerable"]["n"] += 1
                if not answered:
                    res = "refused"
                else:
                    res = "right" if f1(ans, [str(q["answer"])])[1] >= 0.5 else "wrong"
                tally["answerable"][res] += 1
                bk[res] += 1
        pct = lambda d: {k: (round(100 * v / d["n"], 1) if k != "n" else v) for k, v in d.items()}
        out[label] = {"config": {"pointer": pointer, "finder": finder_name, "concept_layer": shadow is not None,
                                 "refusal": ref_file.name},
                      "answerable": pct(tally["answerable"]), "adversarial": pct(tally["adversarial"]),
                      "by_kind": {str(k): pct(v) for k, v in sorted(by_kind.items())},
                      "minutes": round((time.time() - t0) / 60, 1)}
        print(label, json.dumps(out[label]), flush=True)
        del model, finder
    tag = ("_words" if shadow is None else "") + ("_conv" if "--conv" in sys.argv else "")
    (NEURAL / "results" / f"e2e_locomo{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
