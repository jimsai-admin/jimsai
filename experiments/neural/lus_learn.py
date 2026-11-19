"""lus_learn.py — Learn, Understand, Speak: understanding happens when something is learned, not when asked.

The user's design (2026-11-19): a model that sees something, learns it, understands it, and speaks it fluently in
the wanted form. Prediction is fine for SPEAKING (choosing words); it must not decide WHAT is said. Today the reader
only understands a memory when a question arrives, reading five tempting memories at once - and a question is
exactly what pulls a predictor to the plausible (rows_accept: half the made-up answers use real words from the
wrong memory). Here each memory is understood once, alone, when it is learned, with no question in view.

  learn       every memory of the history, read alone with the day it was told; a general instruct model
              (SmolLM2-1.7B-Instruct) writes what it learned about the user (and what the assistant told them)
              in short plain sentences, or "Nothing." Memories that taught nothing leave nothing behind.
  understand  at question time the word finder searches the understood notes, not the raw chat
  speak       the reader (JimsAI-1.7B v2) answers from the top 5 notes, cites, or says "I don't know."

Compared on the same questions (LongMemEval test half; full histories, and full histories with the
evidence memories - and their notes - removed):
  raw         the reader on the raw memories, as shipped in this harness (undated)
  raw_dated   the raw memories with their days (dates were already known to help: -5.3 -> -1.3)
  notes       the understood notes (which carry their days)
Also reported: how often the answer survives understanding (gold answer's words in the evidence memories'
notes vs in the raw evidence), how many memories taught nothing, and right answers by question type.
Score = right - wrong - made up.
Pass   notes beat raw_dated on the full-history score AND halve made up with the evidence removed,
       losing no more than 3 points of right answers
Kill   notes score no better than raw_dated
Run (Kaggle T4 x2, internet on): lus_learn.py --reader /kaggle/jimsai-1b7-v2 [--questions N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

import live_train as L
from llm_reader import SYSTEM, recall_f1
from lme import load

LEARN_SYSTEM = ("You read one short piece of a conversation between a user and an AI assistant, with the day it "
                "happened. Write down what it tells you about the user: what they did, have, own, like, plan, said, "
                "people in their life, and anything the assistant told or recommended to them - with names, numbers "
                "and the day. Short plain sentences, one per line, only things the piece says. If it tells nothing "
                "about the user, write exactly: Nothing.")


def questions(n: int):
    data = [q for q in load("s") if q["split"] == "test"]
    return data[:n] if n else data


def learn(a) -> None:
    """One GPU's share: every unique memory (with its day) -> what it taught."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.learner)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(a.learner, torch_dtype=torch.float16).to("cuda").eval()
    seen = {}
    for q in questions(a.questions):
        for m, d in zip(q["memories"], q["dates"]):
            seen.setdefault((d, m[:1200]), None)
    todo = sorted(seen)[a.shard::a.shards]
    prompts = [tok.apply_chat_template([{"role": "system", "content": LEARN_SYSTEM},
                                        {"role": "user", "content": f"Day: {d or 'unknown'}\n\n{m}"}],
                                       tokenize=False, add_generation_prompt=True) for d, m in todo]
    order = sorted(range(len(todo)), key=lambda i: len(prompts[i]))         # similar lengths together: little padding
    out, t0 = {}, time.time()
    for b in range(0, len(order), a.batch):
        part = order[b:b + a.batch]
        enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=a.note_tokens, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, x in zip(part, g):
            out[i] = tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if b // a.batch % 50 == 0:
            print(f"  shard {a.shard}: {b + len(part)}/{len(todo)} {(time.time() - t0) / 60:.1f} min | {out[part[0]][:80]!r}", flush=True)
    rows = [{"day": todo[i][0], "mem": todo[i][1], "note": out[i]} for i in range(len(todo))]
    (Path(a.work) / f"lus_notes_shard{a.shard}.json").write_text(json.dumps(rows), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--learner", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--questions", type=int, default=0, help="first N test questions (0 = all 260)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--note-tokens", type=int, default=80)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--work", default="/kaggle/working")
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    if a.shard >= 0:
        learn(a)
        return 0

    # ---- learn: one process per GPU, each understands its share of the memories
    t0, gpus = time.time(), max(torch.cuda.device_count(), 1)
    procs = [subprocess.Popen([sys.executable, __file__, "--shard", str(i), "--shards", str(gpus), "--learner", a.learner,
                               "--questions", str(a.questions), "--batch", str(a.batch), "--note-tokens", str(a.note_tokens),
                               "--work", a.work], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(gpus)]
    if any(p.wait() for p in procs):
        raise SystemExit("a learning process failed")
    notes = {}
    for i in range(gpus):
        for r in json.loads((Path(a.work) / f"lus_notes_shard{i}.json").read_text(encoding="utf-8")):
            notes[(r["day"], r["mem"])] = r["note"]
    learn_min = (time.time() - t0) / 60
    taught = lambda n: bool(n) and not re.match(r"\s*nothing\.?\s*$", n, flags=re.I)
    print(f"learned {len(notes)} memories in {learn_min:.1f} min; {sum(map(taught, notes.values()))} taught something", flush=True)

    # ---- understand + speak
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.reader.startswith("/") and not Path(a.reader).exists():
        hits = glob.glob(f"/kaggle/input/**/{Path(a.reader).name}/config.json", recursive=True)
        if hits:
            a.reader = str(Path(hits[0]).parent)
    tok = AutoTokenizer.from_pretrained(a.reader)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(a.reader, torch_dtype=torch.float16).to("cuda").eval()
    import grow_rows
    grow_rows.maybe_attach(lm, a.reader)
    from memory_index import MemoryIndex, background_df
    bg = background_df()
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))

    def speak(prompts_: list[tuple[str, list[str]]]) -> list[str]:
        texts = []
        for q_, ms in prompts_:
            listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(ms)) or "(no memories)"
            texts.append(tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {q_}"}],
                                                 tokenize=False, add_generation_prompt=True))
        out = []
        for i in range(0, len(texts), 8):
            enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=3000).to("cuda")
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            out += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
        return out

    rows, jobs = [], []
    for q in questions(a.questions):
        present = not q["abstention"]
        ev = {i for i in q["evidence"] if i < len(q["memories"])}
        n_ = [notes.get((d, m[:1200]), "") for m, d in zip(q["memories"], q["dates"])]
        stores = [("full", set(), present)] + ([("full_no_evidence", ev, False)] if present and ev else [])
        for size, drop, pres in stores:
            keep = [i for i in range(len(q["memories"])) if i not in drop]
            qd = f"(today {q['question_date']}) {q['question']}" if q.get("question_date") else q["question"]
            for mode in ("raw", "raw_dated", "notes"):
                idx, ids = MemoryIndex(None, bg), []
                for i in keep:
                    if mode == "notes" and not taught(n_[i]):
                        continue                                  # it taught nothing: nothing was kept
                    idx.add(n_[i] if mode == "notes" else q["memories"][i])
                    ids.append(i)
                top = [ids[j] for _, j in idx.rank(q["question"])[:a.k]] if ids else []
                if mode == "raw":
                    shown, qq = [q["memories"][i] for i in top], q["question"]
                elif mode == "raw_dated":
                    shown, qq = [f"({q['dates'][i]}) {q['memories'][i]}" if q["dates"][i] else q["memories"][i] for i in top], qd
                else:
                    shown, qq = [f"({q['dates'][i]}) {n_[i]}" if q["dates"][i] else n_[i] for i in top], qd
                r = {"size": size, "mode": mode, "present": pres, "type": q.get("type", ""), "question": q["question"],
                     "gold": q["answers"][0], "evidence_shown": bool(set(top) & set(q["evidence"]))}
                rows.append(r)
                jobs.append((qq, shown))
        if present and ev:                                        # did the answer survive understanding?
            gold = q["answers"][0]
            rows.append({"size": "survival", "raw": recall_f1(" ".join(q["memories"][i] for i in ev), gold)[0] >= 0.5,
                         "notes": recall_f1(" ".join(n_[i] for i in ev), gold)[0] >= 0.5})
    spoken = [r for r in rows if r["size"] != "survival"]
    print(f"{len(spoken)} answers to speak", flush=True)
    for r, o in zip(spoken, speak(jobs)):
        r["reply"] = o
        r["said"] = bool(o) and not refuses(o)
        r["right"] = r["present"] and r["said"] and recall_f1(o, r["gold"])[0] >= 0.5

    stem = f"lus_learn{'_smoke' if a.questions else ''}"
    (L.RESULTS / f"{stem}_cases.json").write_text(json.dumps(rows), encoding="utf-8")
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    res = {"questions": len(questions(a.questions)), "memories_learned": len(notes),
           "memories_that_taught_something_pct": pc(sum(map(taught, notes.values())), len(notes)),
           "learn_minutes": round(learn_min, 1), "minutes_total": round((time.time() - t0) / 60, 1)}
    sv = [r for r in rows if r["size"] == "survival"]
    res["answer_words_in_evidence_pct"] = {"raw": pc(sum(r["raw"] for r in sv), len(sv)), "notes": pc(sum(r["notes"] for r in sv), len(sv))}
    res["modes"] = {}
    for mode in ("raw", "raw_dated", "notes"):
        full = [r for r in spoken if r["mode"] == mode and r["size"] == "full"]
        gone = [r for r in spoken if r["mode"] == mode and r["size"] == "full_no_evidence"]
        A, B = [r for r in full if r["present"]], [r for r in full if not r["present"]]
        t = {"right_pct": pc(sum(r["right"] for r in A), len(A)), "wrong_pct": pc(sum(r["said"] and not r["right"] for r in A), len(A)),
             "refused_pct": pc(sum(not r["said"] for r in A), len(A)), "made_up_pct": pc(sum(r["said"] for r in B), len(B)), "n": [len(A), len(B)]}
        t["score"] = round(t["right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
        res["modes"][mode] = {"full_history": t,
                              "full_history_with_evidence_removed_made_up_pct": pc(sum(r["said"] for r in gone), len(gone)),
                              "score_full_with_evidence_removed_cases_as_absent": round(
                                  t["right_pct"] - t["wrong_pct"] - pc(sum(r["said"] for r in B + gone), len(B + gone)), 1),
                              "evidence_shown_pct": pc(sum(r["evidence_shown"] for r in A), len(A)),
                              "right_pct_by_type": {ty: pc(sum(r["right"] for r in A if r["type"] == ty), sum(r["type"] == ty for r in A))
                                                    for ty in sorted({r["type"] for r in A})}}
    print(json.dumps(res, indent=1), flush=True)
    (L.RESULTS / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
