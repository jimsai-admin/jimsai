"""learned_refusal.py — learn when to say "I don't know" from three signals, on realistic cases.

Pointer confidence alone refuses only half of unrelated memories (balanced accuracy 0.635). A
person decides "do I actually know this?" from several cues; so does this:
  coverage   share of the question's meaning (CLL concept weight) found in the memory it picked
  lead       how far CLL's best memory is ahead of the second best
  pointer    answer confidence (best span vs no-answer)
Realistic cases from held-out questions (never any test's): the question is asked of a memory
store that HOLDS its answer (answer only if the picked memory is the right one) and of the same
store with the answer REMOVED (the true "not in my memory" case). A small logistic model is
trained on half the questions and judged on the other half, against pointer confidence alone.
Saves checkpoints/<pointer>.refusal.json for jimsai_console.py.
Run: .venv/Scripts/python.exe experiments/neural/learned_refusal.py pointer_school2_tune2 [word_vote | fused:<finder>:<weight>]
(word_vote = memory_index.MemoryIndex; fused = memory_index.FusedIndex with a dense_finder.py model;
default = the CLL ConceptIndex)
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import Pointer, encode, predict  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)


def cll_rank(index, q: str, exclude: int | None):
    c, l = index.shadow.encode(q, mode="query")
    qs = set(c) | set(l)
    n = len(index.docs)
    idf = {t: math.log((n + 1) / (index.df[t] + 1)) + 1.0 for t in qs}
    total = sum(idf.values()) or 1.0
    scores = [(sum(idf[t] for t in qs & keys), j) for j, keys in enumerate(index.keys) if j != exclude]
    scores.sort(reverse=True)
    (s1, j1), (s2, _) = scores[0], scores[1]
    return j1, s1 / total, (s1 - s2) / (s1 + 1e-6)


def fit_logistic(X, y, steps=3000, lr=0.1):
    w = [0.0] * (len(X[0]) + 1)
    pos_w = len(y) / (2 * max(sum(y), 1))
    neg_w = len(y) / (2 * max(len(y) - sum(y), 1))
    for _ in range(steps):
        g = [0.0] * len(w)
        for xi, yi in zip(X, y):
            z = w[0] + sum(a * b for a, b in zip(w[1:], xi))
            p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
            cw = pos_w if yi else neg_w                     # balanced: both cases count equally
            g[0] += cw * (p - yi)
            for k, v in enumerate(xi):
                g[k + 1] += cw * (p - yi) * v
        w = [a - lr * b / len(X) for a, b in zip(w, g)]
    return w


def balanced_acc(decide, rows):
    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    return (sum(decide(r) for r in pos) / max(len(pos), 1) + sum(not decide(r) for r in neg) / max(len(neg), 1)) / 2


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "pointer_school2_tune2"
    finder = sys.argv[2] if len(sys.argv) > 2 else "concept_index"
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.eval()
    ptr = Pointer(model.embed.weight.shape[1])
    ptr.load_state_dict(ck["pointer"])
    ptr.eval()
    test_docs = {c for c, _ in real_qa.load("squad", 100)} | {c for c, _ in real_qa.load_chunked("nq", 100)[0]}
    held = [x for x in real_qa.load("squad", 500, seed=51) if x[0] not in test_docs][:150]
    held += real_qa.load_chunked("nq", 150, seed=51, exclude=test_docs)[0]
    if finder == "word_vote":
        from memory_index import MemoryIndex
        index = MemoryIndex(PL.cll())
    elif finder == "words":                                  # words only: no CLL concept layer (finder_ablation.py)
        from memory_index import MemoryIndex
        index = MemoryIndex(None)
    elif finder.startswith(("fused:", "fusedwords:")):
        from dense_finder import load_finder
        from memory_index import FusedIndex
        kind, fname, w = finder.split(":")
        index = FusedIndex(PL.cll() if kind == "fused" else None, load_finder(fname), vocab, float(w))
    else:
        index = PL.ConceptIndex(PL.cll())
    for c, _ in held:
        index.add(c)
    rows = []
    # A personal brain holds 1 memory on day one and thousands later; the decision must hold at
    # every size (a model fit only on 300-memory stores refused "how old am i" with 1 memory).
    # word_vote: stores of 1, 3, 10 and 300 memories; the answer present or removed.
    learned_finder = finder != "concept_index"
    sizes = (1, 3, 10, len(held)) if learned_finder else (len(held),)
    srng = random.Random(57)
    for k, (c, r) in enumerate(held):
        for size in sizes:
            for removed in (False, True):
                if size == len(held):
                    sub, ex = index, (k if removed else None)
                    pick = lambda q: (index.best(q, exclude=ex) if learned_finder else cll_rank(index, q, ex))
                    j, cov, lead = pick(r["question"])
                    text, right = index.docs[j], (not removed and j == k)
                else:
                    others = srng.sample([i for i in range(len(held)) if i != k], size if removed else size - 1)
                    members = others + ([] if removed else [k])
                    sub = index.empty()
                    for i in members:
                        sub.add_keys(index.docs[i], index.keys[i])
                    jj, cov, lead = sub.best(r["question"])
                    text, right = sub.docs[jj], (not removed and members[jj] == k)
                ids, null, start, pt = encode(r["question"], text, vocab)
                best, nul, _ = predict(model, ptr, ids, null, start, pt)
                rows.append({"q": k, "size": size, "label": int(right), "x": [cov, lead, best - nul]})
    rng = random.Random(53)
    qs = list(range(len(held)))
    rng.shuffle(qs)
    train_q = set(qs[: len(qs) // 2])
    tr = [r for r in rows if r["q"] in train_q]
    te = [r for r in rows if r["q"] not in train_q]
    # scale features on the training half only
    mu = [sum(r["x"][i] for r in tr) / len(tr) for i in range(3)]
    sd = [max((sum((r["x"][i] - mu[i]) ** 2 for r in tr) / len(tr)) ** 0.5, 1e-6) for i in range(3)]
    zx = lambda x: [(a - m) / s for a, m, s in zip(x, mu, sd)]
    w = fit_logistic([zx(r["x"]) for r in tr], [r["label"] for r in tr])
    learned = lambda r: (w[0] + sum(a * b for a, b in zip(w[1:], zx(r["x"])))) > 0
    # pointer-only baseline: best threshold on the TRAINING half, judged on the test half
    cands = sorted({r["x"][2] for r in tr})
    thr = max(cands, key=lambda t: balanced_acc(lambda r: r["x"][2] > t, tr))
    pointer_only = lambda r: r["x"][2] > thr
    cov_only_thr = max(sorted({r["x"][0] for r in tr}), key=lambda t: balanced_acc(lambda r: r["x"][0] > t, tr))
    out = {"pointer": name, "finder": finder, "held_out_questions": len(held), "cases": len(rows),
           "test_balanced_accuracy": {"pointer_confidence_only": round(balanced_acc(pointer_only, te), 3),
                                      "cll_coverage_only": round(balanced_acc(lambda r: r["x"][0] > cov_only_thr, te), 3),
                                      "learned_three_signals": round(balanced_acc(learned, te), 3)},
           "test_balanced_accuracy_by_store_size": {str(z): round(balanced_acc(learned, [r for r in te if r["size"] == z]), 3) for z in sizes},
           "test_answers_when_it_should_pct": round(100 * sum(learned(r) for r in te if r["label"]) / max(sum(r["label"] for r in te), 1), 1),
           "test_refuses_when_it_should_pct": round(100 * sum(not learned(r) for r in te if not r["label"]) / max(sum(1 - r["label"] for r in te), 1), 1),
           "model": {"weights": w, "mean": mu, "sd": sd, "features": ["cll_coverage", "cll_lead", "pointer_margin"]}}
    (L.CKPT / f"{name}{'' if finder == 'concept_index' else '.' + finder.split(':')[0]}.refusal.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "model"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
