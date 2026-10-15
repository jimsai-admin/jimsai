"""verify_head.py — the brain judges its own answer: "will this be right?", learned, no hand signals.

The "I don't know" decision so far is a logistic model over three signals I chose (meaning
covered, lead, answer confidence). End to end on LoCoMo it cannot get made-up answers anywhere
near 5%: in a chat, a plausible wrong memory gives the same three numbers as a right one. So the
brain reads the whole situation and learns the judgement itself:
  input   "question : <q> memory : <the memory it chose> answer : <the answer it would give>"
  model   the base brain (top --tune layers adapt) + one linear head on [mean, last] hidden states
  data    the REAL pipeline's answers (rule+learned finder, words only; the wide conversational
          pointer), so the mistakes it learns from are the ones it actually makes:
            SQuAD v2 train and CoQA train questions, asked of stores of 1, 3, 10 and 30 memories
            with the answer present or removed; LoCoMo conversations 0-1 (full and small stores)
          label = the answer is right (word F1 >= 0.5 vs gold); removed / absent -> must refuse
  test    LoCoMo conversations 2-9, never trained on, full conversations and small stores:
          right / wrong / refused on answerable questions, refused / made up when the fact is
          absent - compared with the three-signal decision trained on the same cases
Run (Kaggle, internet on): verify_head.py school2 --tune 2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

import live_train as L
from answer_pointer import DEV, Pointer, encode, find_squad_train, predict
from conv_pointer import COQA, LOCOMO_URL, fetch, window
from dense_finder import load_finder
from learned_refusal import fit_logistic
from memlm import load_checkpoint
from memory_index import FusedIndex, background_df
from written_answers import f1

HERE = Path(__file__).parent
SIZES = (1, 3, 10, 30)
POINTER, FINDER = "pointer_wide_school_conv2", "finder_school2_tune2"


def load_pointer(name):
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.to(DEV).eval()
    ptr = Pointer(model.embed.weight.shape[1]).to(DEV)
    ptr.load_state_dict(ck["pointer"])
    return model, ptr.eval(), vocab


def squad_items(n: int, rng) -> list[tuple[str, str, list[str]]]:
    rows = [r for r in pq.read_table(find_squad_train(), columns=["question", "context", "answers"]).to_pylist() if r["answers"]["text"]]
    rng.shuffle(rows)
    return [(r["question"], r["context"], r["answers"]["text"]) for r in rows[:n]]


def coqa_items(n: int, rng) -> list[tuple[str, str, list[str]]]:
    out = []
    for r in pq.read_table(fetch(COQA["train"], HERE / "data" / "coqa" / "train.parquet")).to_pylist():
        for i, q in enumerate(r["questions"]):
            a0, a1, t = r["answers"]["answer_start"][i], r["answers"]["answer_end"][i], r["answers"]["input_text"][i]
            if a0 is not None and a0 >= 0 and t.strip().lower() != "unknown" and t.lower() in r["story"][a0:a1].lower():
                out.append((q, window(r["story"], a0, a1)[0], [t]))
    rng.shuffle(out)
    return out[:n]


def locomo():
    for ci, conv in enumerate(json.loads(fetch(LOCOMO_URL, HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))):
        c = conv["conversation"]
        turns = [t for k in sorted((k for k in c if k.startswith("session_") and not k.endswith("date_time")),
                                    key=lambda k: int(k.split("_")[1])) for t in c[k]]
        yield ci, [f"{t['speaker']}: {t['text']}" for t in turns], [t["dia_id"] for t in turns], \
            [q for q in conv["qa"] if q.get("category") in (1, 2, 4, 5)]


class Pipeline:
    def __init__(self):
        self.model, self.ptr, self.vocab = load_pointer(POINTER)
        self.finder = load_finder(FINDER).to(DEV)
        self.bg = background_df()
        self.cache: dict = {}

    @torch.no_grad()
    def run(self, store: list[str], q: str, golds: list[str] | None, present: bool) -> dict:
        idx = FusedIndex(None, self.finder, self.vocab, 0.5, self.bg, self.cache)
        for m in store:
            idx.add(m)
        j, cov, lead = idx.best(q)
        ids, null, start, pt = encode(q, store[j], self.vocab)
        best, nul, ans = predict(self.model, self.ptr, ids, null, start, pt)
        right = present and bool(ans) and golds is not None and f1(ans, golds)[1] >= 0.5
        return {"q": q, "memory": store[j], "answer": ans, "x": [cov, lead, best - nul], "has_answer": bool(ans),
                "present": present, "label": int(right)}


def store_cases(pipe, items, pool: list[str], rng, source: str) -> list[dict]:
    out = []
    for q, mem, golds in items:
        for size in SIZES:
            others = [m for m in rng.sample(pool, min(size + 1, len(pool))) if m != mem][:size]
            if not others:
                continue
            out.append({**pipe.run(others[:size - 1] + [mem], q, golds, True), "source": source, "size": size})
            out.append({**pipe.run(others, q, golds, False), "source": source, "size": size})
    return out


def locomo_cases(pipe, rng, convs) -> list[dict]:
    out = []
    for ci, mems, dia, qa in convs:
        for q in qa:
            golds = [str(q["answer"])] if q["category"] != 5 else None
            out.append({**pipe.run(mems, q["question"], golds, q["category"] != 5), "source": "locomo", "conv": ci,
                        "size": "full", "cat": q["category"]})
            ev = [dia.index(e) for e in (q.get("evidence") or []) if e in dia]
            for size in SIZES:
                rest = [i for i in range(len(mems)) if i not in ev]
                others = rng.sample(rest, min(size, len(rest)))
                if q["category"] != 5 and ev and size > len(ev):
                    out.append({**pipe.run([mems[i] for i in ev + others[:size - len(ev)]], q["question"], golds, True),
                                "source": "locomo", "conv": ci, "size": size, "cat": q["category"]})
                out.append({**pipe.run([mems[i] for i in others], q["question"], golds, False),
                            "source": "locomo", "conv": ci, "size": size, "cat": q["category"]})
    return out


def lme_cases(pipe, rng, items) -> list[dict]:
    """LongMemEval (first-person personal memory): the whole history and small stores."""
    out = []
    for q in items:
        present = not q["abstention"]
        golds = q["answers"] if present else None
        out.append({**pipe.run(q["memories"], q["question"], golds, present), "source": "lme", "split": q["split"],
                    "size": "full", "cat": 5 if not present else 1})
        ev = [i for i in q["evidence"] if i < len(q["memories"])]
        rest = [i for i in range(len(q["memories"])) if i not in set(ev)]
        for size in SIZES:
            others = rng.sample(rest, min(size, len(rest)))
            if present and ev and size > len(ev):
                out.append({**pipe.run([q["memories"][i] for i in ev + others[:size - len(ev)]], q["question"], golds, True),
                            "source": "lme", "split": q["split"], "size": size, "cat": 1})
            out.append({**pipe.run([q["memories"][i] for i in others], q["question"], golds, False),
                        "source": "lme", "split": q["split"], "size": size, "cat": 1})
    return out


class Verifier(nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.brain = brain
        self.head = nn.Linear(2 * brain.embed.weight.shape[1], 1)

    def forward(self, rows, vocab) -> torch.Tensor:
        seqs = []
        for r in rows:
            toks = ["question", ":"] + L.tokenize(r["q"])[:40] + ["memory", ":"] + L.tokenize(r["memory"])[:150] + \
                   ["answer", ":"] + L.tokenize(r["answer"])[:12]
            seqs.append([vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in toks])
        n = max(map(len, seqs))
        dev = self.head.weight.device
        ids = torch.tensor([s + [vocab[L.UNK]] * (n - len(s)) for s in seqs], device=dev)
        mask = torch.tensor([[1.0] * len(s) + [0.0] * (n - len(s)) for s in seqs], device=dev)
        h = self.brain.hidden(ids)
        mean = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        last = h[torch.arange(len(seqs), device=dev), torch.tensor([len(s) - 1 for s in seqs], device=dev)]
        return self.head(torch.cat([mean, last], -1))[:, 0]


def tally(rows, decide) -> dict:
    a = [r for r in rows if r["present"] and r.get("cat") != 5]
    adv = [r for r in rows if not r["present"] or r.get("cat") == 5]
    said = lambda r: r["has_answer"] and decide(r)
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    return {"answerable": {"n": len(a), "right_pct": pc(sum(said(r) and r["label"] for r in a), len(a)),
                           "wrong_pct": pc(sum(said(r) and not r["label"] for r in a), len(a)),
                           "refused_pct": pc(sum(not said(r) for r in a), len(a))},
            "absent": {"n": len(adv), "refused_pct": pc(sum(not said(r) for r in adv), len(adv)),
                       "made_up_pct": pc(sum(said(r) for r in adv), len(adv))}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=2)
    ap.add_argument("--squad", type=int, default=6000)
    ap.add_argument("--coqa", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the plumbing")
    ap.add_argument("--lme", default="", help="add LongMemEval (lme.py): 's' or 'oracle' history file")
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = random.Random(101)
    t0 = time.time()
    pipe = Pipeline()
    sq = squad_items(a.squad, rng)
    cq = coqa_items(a.coqa, rng)
    convs = list(locomo())
    if a.smoke:
        convs = [(ci, mems[:40], dia[:40], [q for q in qa if all(e in dia[:40] for e in q.get("evidence") or [])][:3])
                 for ci, mems, dia, qa in convs[:4]]
    rows = store_cases(pipe, sq, [m for _, m, _ in sq], rng, "squad")
    rows += store_cases(pipe, cq, [m for _, m, _ in cq], rng, "coqa")
    rows += locomo_cases(pipe, rng, convs)
    if a.lme:
        from lme import load as lme_load
        rows += lme_cases(pipe, rng, lme_load(a.lme))
    print(f"pipeline cases {len(rows):,} in {(time.time() - t0) / 60:.1f} min", flush=True)
    train = [r for r in rows if (r["source"] == "locomo" and r["conv"] < 2) or (r["source"] == "lme" and r["split"] == "train")
             or r["source"] in ("squad", "coqa")]
    test = [r for r in rows if r["source"] == "locomo" and r["conv"] >= 2]
    test_lme = [r for r in rows if r["source"] == "lme" and r["split"] == "test"]
    del pipe
    torch.cuda.empty_cache()

    # baseline: the three-signal decision trained on the same cases
    mu = [sum(r["x"][i] for r in train) / len(train) for i in range(3)]
    sd = [max((sum((r["x"][i] - mu[i]) ** 2 for r in train) / len(train)) ** 0.5, 1e-6) for i in range(3)]
    w = fit_logistic([[(v - m) / s for v, m, s in zip(r["x"], mu, sd)] for r in train], [r["label"] for r in train], steps=600)
    three = lambda r: w[0] + sum(c * (v - m) / s for c, v, m, s in zip(w[1:], r["x"], mu, sd)) > 0

    brain, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    brain.to(DEV)
    for p in brain.parameters():
        p.requires_grad_(False)
    tuned = [p for blk in list(brain.blocks)[-a.tune:] for n, p in blk.named_parameters()
             if "values" not in n and "personal" not in n]
    for p in tuned:
        p.requires_grad_(True)
    ver = Verifier(brain).to(DEV)
    opt = torch.optim.AdamW(list(ver.head.parameters()) + tuned, lr=2e-4)
    pos = sum(r["label"] for r in train)
    pos_w = torch.tensor((len(train) - pos) / max(pos, 1), device=DEV)
    ver.train()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(train)
        tot = 0.0
        for k in range(0, len(train), 32):
            b = train[k:k + 32]
            y = torch.tensor([float(r["label"]) for r in b], device=DEV)
            loss = F.binary_cross_entropy_with_logits(ver(b, vocab), y, pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        print(f"  epoch {ep + 1}: loss {tot / max(1, len(train) // 32):.3f}", flush=True)
    ver.eval()
    with torch.no_grad():
        for rows_ in (test, test_lme):
            for i in range(0, len(rows_), 64):
                for r, z in zip(rows_[i:i + 64], ver(rows_[i:i + 64], vocab).tolist()):
                    r["p"] = z
    learned = lambda r: r["p"] > 0
    full = [r for r in test if r["size"] == "full"]
    res = {"brain": a.name, "tune": a.tune, "train_cases": len(train), "positives": pos,
           "test_full_conversations_2_9": {"three_signals": tally(full, three), "learned_verifier": tally(full, learned)},
           "test_small_stores_2_9": {str(z): {"three_signals": tally([r for r in test if r["size"] == z], three),
                                              "learned_verifier": tally([r for r in test if r["size"] == z], learned)}
                                     for z in SIZES}}
    if test_lme:
        lf = [r for r in test_lme if r["size"] == "full"]
        res["lme_test_full_history"] = {"three_signals": tally(lf, three), "learned_verifier": tally(lf, learned)}
        res["lme_test_small_stores"] = {str(z): {"three_signals": tally([r for r in test_lme if r["size"] == z], three),
                                                 "learned_verifier": tally([r for r in test_lme if r["size"] == z], learned)}
                                        for z in SIZES}
        print("lme", json.dumps(res["lme_test_full_history"]), flush=True)
    print(json.dumps(res["test_full_conversations_2_9"]), flush=True)
    torch.save({"head": ver.head.state_dict(), "base": a.name, "tune": a.tune,
                "tuned_brain": {k: v.cpu() for k, v in brain.state_dict().items()}, "result": res},
               L.CKPT / f"verify_{a.name}_tune{a.tune}{'_lme' if a.lme else ''}.pt")
    (L.RESULTS / f"verify_head_{a.name}{'_lme' if a.lme else ''}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
