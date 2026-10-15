"""lme_eval.py — the second brain end to end on LongMemEval test questions (first-person memory).

Each configuration (answer pointer, finder, decision) answers every TEST question of LongMemEval
(lme.py split; the train half is never used here):
  full      the user's whole history as memories (~500 turns / chunks)
  small     the turns holding the answer + random other turns of that history: 1, 3, 10, 30
            memories (answer present), and the same sizes with the answer absent
Scored like e2e_eval.py: answerable right (word F1 >= 0.5) / wrong / refused; when the fact is
absent (abstention questions, or the evidence removed) any answer is made up.
Also reported: how often the finder's first pick is a memory that holds the answer.
Run (Kaggle): lme_eval.py --configs baseline        (account holding pointer_school2_tune2)
              lme_eval.py --configs wide,verifier   (account holding the wide brain, finder, verifier)
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

import live_train as L
from answer_pointer import DEV, Pointer, encode, predict
from lme import load
from memlm import load_checkpoint
from memory_index import FusedIndex, MemoryIndex, background_df
from written_answers import f1

CONFIGS = {
    "baseline": {"pointer": "pointer_school2_tune2", "finder": None, "refusal": "pointer_school2_tune2.words.refusal.json"},
    "wide": {"pointer": "pointer_wide_school_conv2", "finder": "finder_school2_tune2",
             "refusal": "pointer_wide_school_conv2.fusedwords.refusal.json"},
    "verifier": {"pointer": "pointer_wide_school_conv2", "finder": "finder_school2_tune2", "verifier": "verify_school2_tune2"},
}
SIZES = (1, 3, 10, 30)


def load_pointer(name):
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.to(DEV).eval()
    ptr = Pointer(model.embed.weight.shape[1]).to(DEV)
    ptr.load_state_dict(ck["pointer"])
    return model, ptr.eval(), vocab


def tally(rows) -> dict:
    a = [r for r in rows if r["present"]]
    ab = [r for r in rows if not r["present"]]
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    return {"answerable": {"n": len(a), "right_pct": pc(sum(r["said"] and r["right"] for r in a), len(a)),
                           "wrong_pct": pc(sum(r["said"] and not r["right"] for r in a), len(a)),
                           "refused_pct": pc(sum(not r["said"] for r in a), len(a)),
                           "finder_found_evidence_pct": pc(sum(r["found"] for r in a), len(a))},
            "absent": {"n": len(ab), "made_up_pct": pc(sum(r["said"] for r in ab), len(ab)),
                       "refused_pct": pc(sum(not r["said"] for r in ab), len(ab))}}


def score(t) -> float:
    return t["answerable"]["right_pct"] - t["answerable"]["wrong_pct"] - t["absent"]["made_up_pct"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="baseline")
    ap.add_argument("--file", default="s")
    a = ap.parse_args()
    torch.manual_seed(0)
    data = [q for q in load(a.file) if q["split"] == "test"]
    bg = background_df()
    print(f"LongMemEval {a.file}: {len(data)} test questions ({sum(q['abstention'] for q in data)} abstention), "
          f"mean history {sum(len(q['memories']) for q in data) / len(data):.0f} memories", flush=True)
    res = {"file": a.file, "test_questions": len(data)}
    for name in a.configs.split(","):
        cfg = CONFIGS[name]
        t0 = time.time()
        model, ptr, vocab = load_pointer(cfg["pointer"])
        finder = verifier = None
        if cfg.get("finder"):
            from dense_finder import load_finder
            finder = load_finder(cfg["finder"]).to(DEV)
        if cfg.get("verifier"):
            from verify_head import Verifier
            vk = torch.load(L.CKPT / f"{cfg['verifier']}.pt", map_location="cpu")
            vb, _, _ = load_checkpoint(L.CKPT / f"{vk['base']}.pt")
            vb.load_state_dict(vk["tuned_brain"])
            verifier = Verifier(vb.to(DEV)).to(DEV)
            verifier.head.load_state_dict(vk["head"])
            verifier.eval()
        else:
            ref = json.loads((L.CKPT / cfg["refusal"]).read_text(encoding="utf-8"))["model"]
        cache: dict = {}

        @torch.no_grad()
        def run(store, q, present, evidence):
            idx = FusedIndex(None, finder, vocab, 0.5, bg, cache) if finder else MemoryIndex(None, bg)
            for m in store:
                idx.add(m)
            j, cov, lead = idx.best(q["question"])
            ids, null, start, pt = encode(q["question"], store[j], vocab)
            best, nul, ans = predict(model, ptr, ids, null, start, pt)
            if not ans:
                said = False
            elif verifier is not None:
                said = float(verifier([{"q": q["question"], "memory": store[j], "answer": ans}], vocab)[0]) > 0
            else:
                z = [(v - m) / s for v, m, s in zip([cov, lead, best - nul], ref["mean"], ref["sd"])]
                said = ref["weights"][0] + sum(w * x for w, x in zip(ref["weights"][1:], z)) > 0
            right = present and bool(ans) and f1(ans, q["answers"])[1] >= 0.5
            return {"said": said, "right": right, "present": present, "found": j in evidence}

        rng = random.Random(7)
        full, small = [], {z: [] for z in SIZES}
        for q in data:
            present = not q["abstention"]
            full.append(run(q["memories"], q, present, set(q["evidence"])))
            ev = [i for i in q["evidence"] if i < len(q["memories"])]
            rest = [i for i in range(len(q["memories"])) if i not in set(ev)]
            for z in SIZES:
                others = rng.sample(rest, min(z, len(rest)))
                if present and ev and z > len(ev):
                    store = [q["memories"][i] for i in ev + others[:z - len(ev)]]
                    small[z].append(run(store, q, True, set(range(len(ev)))))
                small[z].append(run([q["memories"][i] for i in others], q, False, set()))
        r = {"config": cfg, "full_history": tally(full), "small_stores": {str(z): tally(v) for z, v in small.items()},
             "minutes": round((time.time() - t0) / 60, 1)}
        regimes = [r["full_history"]] + list(r["small_stores"].values())
        r["score_full"] = round(score(r["full_history"]), 1)
        r["score_mean_full_and_small"] = round(sum(score(x) for x in regimes) / len(regimes), 1)
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "config"}), flush=True)
        del model, ptr, finder, verifier
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (L.RESULTS / f"lme_eval_{a.configs.replace(',', '_')}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
