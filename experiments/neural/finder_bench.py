"""finder_bench.py — which finder puts the right memory in front of the reader as memories grow?

The reader answers well when the memory holding the answer is in view (LongMemEval small stores: right
44-51%, made up 1-3%) and breaks on full histories (score -5.3). The owner's app showed why: the word
finder ranked "I schooled in AUCA" LAST for "Where did i attend my school?" ("school" != "schooled"),
and tied "My mum's name is Asabi" with "My name is ..." for "what is my name?" (2026-10-16 traces).
Same questions for every finder:
  LongMemEval full histories (~50 sessions per question, every turn a memory): did an evidence memory
    land in the top k? hit@k and evidence recall@k, per question type; the fusion weight is chosen on the
    TRAIN half, every number reported is the TEST half
  owner's facts dropped into a LongMemEval user's full history (hundreds of other memories): rank of the
    memory that holds the answer, for the owner's own questions
Finders: words (the shipped word vote) | open embedding models (MIT / Apache-2.0) | words + meaning,
  by z-score fusion (weight measured on train) and by reciprocal rank fusion (standard constant 60).
Saves results/finder_bench.json.
Run (Kaggle GPU, internet on): finder_bench.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from lme import load  # noqa: E402
from memory_index import MemoryIndex, background_df  # noqa: E402

# (name, query prefix, memory prefix) - prefixes as each model's card documents them
MODELS = [("sentence-transformers/all-MiniLM-L6-v2", "", ""),
          ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
          ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
          ("intfloat/e5-small-v2", "query: ", "passage: ")]
KS = (1, 3, 5, 10, 20)
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]          # share of the meaning score in the fusion

OWNER_FACTS = ["My name is Ajibewa Irekanmi", "I am 23 years old", "My brother - Iyiola is 21", "My mum's name is Asabi",
               "I schooled in AUCA", "So middle name is Johnson, I am a programmer with about 6+ years of experience. "
               "I love to build and love build solutions to any problems like and engineer"]
OWNER_QS = [("What is my name", 0), ("what is my name?", 0), ("Where did i attend my school?", 4), ("How old is Iyiola?", 2),
            ("How old am i", 1), ("What is my middle name?", 5), ("Do you know my mum?", 3)]


def embed_all(name: str, qp: str, mp: str, queries: list[str], mems: list[str]) -> tuple[dict, dict]:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")
    m.max_seq_length = 256
    if torch.cuda.is_available():
        m.half()
    enc = lambda xs, p: m.encode([p + x for x in xs], batch_size=256, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)
    return dict(zip(queries, enc(queries, qp))), dict(zip(mems, enc(mems, mp)))


def z(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-9)


def ranks(word: np.ndarray, dense: np.ndarray | None, w: float | str) -> np.ndarray:
    """Memory order, best first."""
    if dense is None or w == 0.0:
        s = word
    elif w == "rrf":
        rw, rd = np.empty(len(word)), np.empty(len(word))
        rw[np.argsort(-word, kind="stable")] = np.arange(len(word))
        rd[np.argsort(-dense, kind="stable")] = np.arange(len(word))
        s = 1 / (60 + rw) + 1 / (60 + rd)
    else:
        s = (1 - w) * z(word) + w * z(dense)
    return np.argsort(-s, kind="stable")


def word_scores(idx: MemoryIndex, q: str) -> np.ndarray:
    out = np.zeros(len(idx.docs))
    for s, j in idx.rank(q):
        out[j] = s
    return out


def main() -> int:
    bg = background_df()
    qs = [q for q in load("s") if not q["abstention"] and q["evidence"]]
    print(f"{len(qs)} LongMemEval questions with evidence ({sum(q['split'] == 'test' for q in qs)} test)", flush=True)
    t_word = {}
    for q in qs:                                           # the shipped word vote, per question's own history
        idx = MemoryIndex(None, bg)
        for t in q["memories"]:
            idx.add(t)
        t_word[q["id"]] = word_scores(idx, q["question"])
    # owner's facts inside a real user's long history (user turns only, as the app stores what you tell it)
    host = next(q for q in qs if q["split"] == "test")
    owner_mems = [t for t in host["memories"] if t.startswith("user: ")] + [f"user: {f}" for f in OWNER_FACTS]
    base = len(owner_mems) - len(OWNER_FACTS)
    oidx = MemoryIndex(None, bg)
    for t in owner_mems:
        oidx.add(t)
    o_word = {q: word_scores(oidx, q) for q, _ in OWNER_QS}
    print(f"owner's {len(OWNER_FACTS)} facts among {base} other memories", flush=True)

    all_mems = list(dict.fromkeys([t for q in qs for t in q["memories"]] + owner_mems))
    all_qs = list(dict.fromkeys([q["question"] for q in qs] + [q for q, _ in OWNER_QS]))
    res = {"questions": len(qs), "test_questions": sum(q["split"] == "test" for q in qs), "owner_store_size": len(owner_mems),
           "finders": {}}

    def score(order_of, split):
        hit = {k: [] for k in KS}
        rec = {k: [] for k in KS}
        by_type = defaultdict(list)
        for q in qs:
            if q["split"] != split:
                continue
            o = order_of(q)
            ev = set(q["evidence"])
            for k in KS:
                got = len(ev & set(o[:k].tolist()))
                hit[k].append(got > 0)
                rec[k].append(got / min(len(ev), k))
            by_type[q["type"]].append(bool(ev & set(o[:5].tolist())))
        return ({f"hit@{k}": round(100 * float(np.mean(hit[k])), 1) for k in KS} |
                {f"recall@{k}": round(100 * float(np.mean(rec[k])), 1) for k in KS} |
                {"hit@5_by_type": {t: round(100 * float(np.mean(v)), 1) for t, v in sorted(by_type.items())}})

    def owner(order_fn):
        out = {}
        for q, gold in OWNER_QS:
            o = order_fn(q).tolist()
            out[q] = o.index(base + gold) + 1
        return out

    res["finders"]["words"] = {"test": score(lambda q: ranks(t_word[q["id"]], None, 0.0), "test"),
                               "owner_gold_rank": owner(lambda q: ranks(o_word[q], None, 0.0))}
    print("words", json.dumps(res["finders"]["words"]), flush=True)
    for name, qp, mp in MODELS:
        try:
            QE, ME = embed_all(name, qp, mp, all_qs, all_mems)
        except Exception as e:                              # a model that cannot be fetched is reported, not fatal
            res["finders"][name] = {"error": repr(e)[:300]}
            print(name, "failed:", e, flush=True)
            continue
        dense = {q["id"]: np.stack([ME[t] for t in q["memories"]]) @ QE[q["question"]] for q in qs}
        o_dense = {q: np.stack([ME[t] for t in owner_mems]) @ QE[q] for q, _ in OWNER_QS}
        short = name.split("/")[-1]
        res["finders"][short] = {"test": score(lambda q: ranks(t_word[q["id"]], dense[q["id"]], 1.0), "test"),
                                 "owner_gold_rank": owner(lambda q: ranks(o_word[q], o_dense[q], 1.0))}
        train = {w: score(lambda q: ranks(t_word[q["id"]], dense[q["id"]], w), "train")["hit@5"] for w in WEIGHTS}
        w_best = max(WEIGHTS, key=lambda w: (train[w], -abs(w - 0.5)))
        res["finders"][f"words+{short}"] = {"weight_from_train": w_best, "train_hit@5_by_weight": train,
                                            "test": score(lambda q: ranks(t_word[q["id"]], dense[q["id"]], w_best), "test"),
                                            "owner_gold_rank": owner(lambda q: ranks(o_word[q], o_dense[q], w_best))}
        res["finders"][f"rrf(words,{short})"] = {"test": score(lambda q: ranks(t_word[q["id"]], dense[q["id"]], "rrf"), "test"),
                                                 "owner_gold_rank": owner(lambda q: ranks(o_word[q], o_dense[q], "rrf"))}
        for k in (short, f"words+{short}", f"rrf(words,{short})"):
            print(k, json.dumps(res["finders"][k]), flush=True)
        del QE, ME
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    out = HERE / "results" / "finder_bench.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nTEST hit@5 / recall@10 / owner ranks", flush=True)
    for k, v in res["finders"].items():
        if "test" in v:
            print(f"  {k:38s} {v['test']['hit@5']:5.1f} {v['test']['recall@10']:5.1f}  {list(v['owner_gold_rank'].values())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
