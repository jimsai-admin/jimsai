"""conv_pointer.py — school the answer pointer on how people really ask about each other.

The console's pointer learned only from SQuAD (Wikipedia trivia written by annotators while
reading). On personal memories it picks the wrong piece: "what does tolu do" -> "uch ibadan"
from "my sister tolu is a nurse at uch ibadan". People ask about people, in conversation.

  train   SQuAD v2 train (kept, so the old skill stays) mixed with CoQA train (Reddy et al. 2019:
          7k stories - children's stories, literature, news, exams, Wikipedia - each with a
          conversation of ~15 questions about the people in it). A CoQA answer is used where its
          written answer appears inside the marked rationale; "unknown" -> the no-answer option.
          Half the CoQA questions carry the previous turn (question + answer) so pronouns
          ("what did she do then?") can be read; half are asked alone, as in the console.
  brain   the top --tune layers adapt (as for the first pointer); everything else frozen
  test    held out, never trained on, the RIGHT memory given (this measures reading, not finding):
          squad   300 SQuAD v2 validation questions
          nq      200 real Google queries (Natural Questions), the answer's ~200-word chunk
          coqa    300 CoQA validation questions, asked alone
          locomo  LoCoMo single- and multi-hop questions whose answer is written in the one
                  evidence turn (long personal conversations; the second-brain case)
          The pointer it replaces (--baseline) is scored on exactly the same questions first.
Run (Kaggle, internet on): conv_pointer.py school2 --baseline pointer_school2_tune2
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn

import live_train as L
import real_qa
from answer_pointer import DEV, MAXP, Pointer, encode, find_squad_train, locate, predict
from memlm import load_checkpoint
from written_answers import f1

HERE = Path(__file__).parent
COQA = {s: f"https://huggingface.co/datasets/stanfordnlp/coqa/resolve/refs%2Fconvert%2Fparquet/default/{s}/0000.parquet"
        for s in ("train", "validation")}
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def window(story: str, start: int, end: int, words: int = 200) -> tuple[str, int]:
    """~`words` words of the story around [start, end); returns (text, offset of text in story)."""
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", story)]
    if not toks:
        return story, 0
    mid = next((i for i, (a, b) in enumerate(toks) if b > start), 0)
    lo = max(0, mid - words // 3)
    hi = min(len(toks), lo + words)
    lo = max(0, hi - words)
    return story[toks[lo][0]:toks[hi - 1][1]], toks[lo][0]


def coqa_rows(split: str, history: float, rng: random.Random) -> list[dict]:
    """(question, context, answer, answer_start-in-context) rows; answer '' = no answer."""
    out = []
    for r in pq.read_table(fetch(COQA[split], HERE / "data" / "coqa" / f"{split}.parquet")).to_pylist():
        story, qs, ans = r["story"], r["questions"], r["answers"]
        for i, q in enumerate(qs):
            text, a0, a1 = ans["input_text"][i], ans["answer_start"][i], ans["answer_end"][i]
            if a0 is None or a0 < 0:
                continue
            ctx, off = window(story, a0, a1)
            if text.strip().lower() == "unknown":
                ans_text, at = "", -1
            else:
                rationale = story[a0:a1]
                k = rationale.lower().find(text.strip().lower())
                if k < 0 or not text.strip():
                    continue                               # free-form answer (yes/no, rephrased): not pointable
                ans_text, at = text.strip(), a0 + k - off
            prev = f"{qs[i - 1]} {ans['input_text'][i - 1]} " if i and rng.random() < history else ""
            out.append({"question": prev + q, "context": ctx, "answer": ans_text, "start": at})
    return out


def example(r: dict, vocab):
    ids, null, start, pt = encode(r["question"], r["context"], vocab)
    if not r["answer"]:
        return ids, null, null
    loc = locate(pt, r["answer"], max(r["start"], 0), r["context"])
    return (ids, start + loc[0], start + loc[1]) if loc else None


def test_sets(rng_seed: int = 11) -> dict[str, list[tuple[str, str, list[str]]]]:
    """name -> [(question, memory, gold answers)]"""
    rng = random.Random(rng_seed)
    sets = {}
    val = [r for r in pq.read_table(real_qa.SQUAD).to_pylist() if r["answers"]["text"]]
    rng.shuffle(val)
    sets["squad"] = [(r["question"], r["context"], r["answers"]["text"]) for r in val[:300]]
    sets["nq"] = [(r["question"], c, r["answers"]["text"]) for c, r in real_qa.load_chunked("nq", 200, seed=rng_seed)[0]]
    cv = [r for r in coqa_rows("validation", 0.0, rng) if r["answer"]]
    rng.shuffle(cv)
    sets["coqa"] = [(r["question"], r["context"], [r["answer"]]) for r in cv[:300]]
    loc = []
    for conv in json.loads(fetch(LOCOMO_URL, HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8")):
        turns = {t["dia_id"]: f"{t['speaker']}: {t['text']}" for k, v in conv["conversation"].items()
                 if k.startswith("session_") and not k.endswith("date_time") for t in v}
        for q in conv["qa"]:
            ev = q.get("evidence") or []
            if q.get("category") in (1, 4) and len(ev) == 1 and ev[0] in turns:
                a = str(q["answer"])
                if a.lower() in turns[ev[0]].lower():          # the answer is written in the memory
                    loc.append((q["question"], turns[ev[0]], [a]))
    sets["locomo"] = loc
    return sets


@torch.no_grad()
def score(model, ptr, vocab, items) -> dict:
    em = fs = 0.0
    for q, mem, golds in items:
        ids, null, start, pt = encode(q, mem, vocab)
        _, _, ans = predict(model, ptr, ids, null, start, pt)
        e, f = f1(ans, golds)
        em += e
        fs += f
    n = max(len(items), 1)
    return {"n": len(items), "exact_match_pct": round(100 * em / n, 1), "f1_pct": round(100 * fs / n, 1)}


def load_pointer(name: str):
    ck = torch.load(L.CKPT / f"{name}.pt", map_location="cpu")
    model, vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
    if ck.get("tuned_brain"):
        model.load_state_dict(ck["tuned_brain"])
    model.to(DEV).eval()
    ptr = Pointer(model.embed.weight.shape[1]).to(DEV)
    ptr.load_state_dict(ck["pointer"])
    ptr.eval()
    return model, ptr, vocab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--squad", type=int, default=60000, help="SQuAD train examples kept in the mix")
    ap.add_argument("--baseline", default="", help="the pointer this one would replace, scored on the same tests")
    a = ap.parse_args()
    torch.manual_seed(0)
    tests = test_sets()
    print("tests:", {k: len(v) for k, v in tests.items()}, flush=True)
    res = {"brain": a.name, "tune": a.tune, "tests": {}}
    if a.baseline:
        m0, p0, v0 = load_pointer(a.baseline)
        res["baseline"] = {"pointer": a.baseline, **{k: score(m0, p0, v0, v) for k, v in tests.items()}}
        print("baseline", json.dumps(res["baseline"]), flush=True)
        del m0, p0

    model, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    model.to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    tuned = [p for blk in list(model.blocks)[-a.tune:] for n, p in blk.named_parameters()
             if "values" not in n and "personal" not in n] if a.tune else []
    for p in tuned:
        p.requires_grad_(True)
    ptr = Pointer(model.embed.weight.shape[1]).to(DEV)
    opt = torch.optim.Adam(list(ptr.parameters()) + tuned, lr=1e-3)

    rng = random.Random(5)
    squad = pq.read_table(find_squad_train()).to_pylist()
    rng.shuffle(squad)
    rows = [{"question": r["question"], "context": r["context"],
             "answer": r["answers"]["text"][0] if r["answers"]["text"] else "",
             "start": r["answers"]["answer_start"][0] if r["answers"]["text"] else -1} for r in squad[:a.squad]]
    coqa = coqa_rows("train", 0.5, rng)
    rows += coqa
    examples = [e for e in (example(r, vocab) for r in rows) if e]
    res["train"] = {"squad": min(a.squad, len(squad)), "coqa": len(coqa), "usable_examples": len(examples)}
    print("train", res["train"], "on", DEV, flush=True)
    ce = nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(examples)
        tot = 0.0
        for k, (ids, ys, ye) in enumerate(examples):
            h = model.hidden(torch.tensor(ids, device=DEV)[None])[0]
            s, e = ptr(h)
            loss = ce(s[None], torch.tensor([ys], device=DEV)) + ce(e[None], torch.tensor([ye], device=DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            if (k + 1) % 20000 == 0:
                print(f"  epoch {ep + 1}: {k + 1:,} examples, loss {tot / 20000:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
                tot = 0.0
    model.eval()
    res["tests"] = {k: score(model, ptr, vocab, v) for k, v in tests.items()}
    print("schooled", json.dumps(res["tests"]), flush=True)
    out = f"pointer_{a.name}_conv{a.tune}"
    torch.save({"pointer": ptr.state_dict(), "base": a.name, "tune": a.tune, "maxp": MAXP,
                "tuned_brain": {k: v.cpu() for k, v in model.state_dict().items()} if a.tune else None,
                "trained_on": res["train"], "tests": res["tests"]}, L.CKPT / f"{out}.pt")
    res["saved"] = out
    (L.RESULTS / f"conv_pointer_{a.name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
