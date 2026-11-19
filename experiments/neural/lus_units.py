"""lus_units.py — memory stored in the AI's own language: units of meaning, not text.

The user's idea (2026-11-19): change the unit memory is learned and stored in, so it is the AI's own language and
every human language is translated into and out of it - a person is just as intelligent in English as in French.
What was measured points the same way: raw text as the unit lets a memory about a FRIEND's cat look as good as one
about YOUR cat (half the made-up answers were real words from the wrong memory), and the network's own vectors as
the unit tell right from plausible worse than the model's confidence (rows_accept AUC 0.57). A unit needs parts:

  unit        who | what about them | value  (+ the day, + the memory it came from)
              written by the learner (SmolLM2-1.7B-Instruct) from lus_learn.py's understood notes
  meaning     each part is turned into a meaning vector by a multilingual encoder (multilingual-e5-base),
              so "my cat" / "mon chat" / "ologbo mi" land in the same place
  question    becomes a unit with a gap: who | what is asked | ?
  binding     a stored unit fits the question when its WHO and its WHAT both fit; how the parts weigh is fitted
              on one half of the questions (does the unit come from an evidence memory) and applied to the other
  speak       the reader (JimsAI-1.7B v2) answers from the 5 best-fitting units, or says "I don't know."

Compared (LongMemEval test half; full histories, and with the evidence memories removed):
  notes_words      lus_learn's notes found by the word finder (the LUS baseline)
  units_whole      units, found by one meaning vector of the whole unit (no parts: a vector store)
  units_bound      units, found by binding the parts
Language: every question is also translated into French by the learner and turned into its unit; the evidence
found in the top 5 is compared for English and French questions (same units).
Pass   units_bound beats notes_words on the full-history score and on made up with the evidence removed, and
       finds the evidence for French questions within 5 points of English
Kill   units_bound no better than units_whole (the parts add nothing over a vector store)
Run (Kaggle T4 x2, internet on): lus_units.py --reader /kaggle/jimsai-1b7-v2   (mounts lus_learn's notes)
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
import torch.nn.functional as F

import live_train as L
from llm_reader import SYSTEM, recall_f1
from lme import load

UNIT_SYSTEM = ("Rewrite the notes as facts, one per line, each in exactly this form:\n"
               "who | what about them | value\n"
               "Use 'user' for the user and 'assistant' for the AI assistant. Keep names, numbers and places in the "
               "value. Example:\nuser | adopted a dog, its name | Max\nuser | sister's job | nurse at UCH Ibadan\n"
               "assistant | recommended book to the user | Atomic Habits")
ASK_SYSTEM = ("Turn the question into the fact it asks for, in exactly this form:\nwho | what about them | ?\n"
              "Use 'user' for the person asking and 'assistant' for the AI assistant. Example:\n"
              "Question: What did I name my new puppy?\nuser | adopted a dog, its name | ?")
FR_SYSTEM = "Translate the user's question into French. Reply with the French question only."
taught = lambda n: bool(n) and not re.match(r"\s*nothing\.?\s*$", n, flags=re.I)


def parse(line: str):
    p = [x.strip() for x in line.split("|")]
    return (p[0], p[1], p[2]) if len(p) == 3 and p[0] and p[1] and p[2] else None


def generate(model, system: str, inputs: list[str], tokens: int, batch: int, log: str = "") -> list[str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16).to("cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": x}],
                                       tokenize=False, add_generation_prompt=True) for x in inputs]
    order, out, t0 = sorted(range(len(prompts)), key=lambda i: len(prompts[i])), {}, time.time()
    for b in range(0, len(order), batch):
        part = order[b:b + batch]
        enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=tokens, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, x in zip(part, g):
            out[i] = tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if log and b // batch % 50 == 0:
            print(f"  {log}: {b + len(part)}/{len(order)} {(time.time() - t0) / 60:.1f} min | {out[part[0]][:80]!r}", flush=True)
    del lm
    torch.cuda.empty_cache()
    return [out[i] for i in range(len(inputs))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--learner", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--encoder", default="intfloat/multilingual-e5-base")
    ap.add_argument("--questions", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--work", default="/kaggle/working")
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    data = [q for q in load("s") if q["split"] == "test"]
    data = data[:a.questions] if a.questions else data

    notes = {}
    for f in sorted(glob.glob("/kaggle/input/**/lus_notes_shard*.json", recursive=True)) or sorted(glob.glob(f"{a.work}/lus_notes_shard*.json")):
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            notes[(r["day"], r["mem"])] = r["note"]
    note_of = lambda q, i: notes.get((q["dates"][i], q["memories"][i][:1200]), "")
    todo = sorted({note_of(q, i) for q in data for i in range(len(q["memories"])) if taught(note_of(q, i))})

    if a.shard >= 0:                                   # one GPU's share of the notes -> units
        mine = todo[a.shard::a.shards]
        out = generate(a.learner, UNIT_SYSTEM, mine, 120, a.batch, f"units shard {a.shard}")
        (Path(a.work) / f"lus_units_shard{a.shard}.json").write_text(json.dumps(dict(zip(mine, out))), encoding="utf-8")
        return 0
    print(f"{len(notes)} notes found, {len(todo)} that taught something, for {len(data)} questions", flush=True)
    if not notes:
        raise SystemExit("lus_learn's notes are not mounted")

    # ---- learn: notes -> units (one process per GPU)
    t0, gpus = time.time(), max(torch.cuda.device_count(), 1)
    procs = [subprocess.Popen([sys.executable, __file__, "--shard", str(i), "--shards", str(gpus), "--learner", a.learner,
                               "--questions", str(a.questions), "--batch", str(a.batch), "--work", a.work],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(gpus)]
    if any(p.wait() for p in procs):
        raise SystemExit("a unit-writing process failed")
    written = {}
    for i in range(gpus):
        written.update(json.loads((Path(a.work) / f"lus_units_shard{i}.json").read_text(encoding="utf-8")))
    lines = {n: [u for u in map(parse, w.splitlines()) if u] for n, w in written.items()}
    n_lines = sum(len(w.splitlines()) for w in written.values())
    print(f"units written in {(time.time() - t0) / 60:.1f} min: {sum(map(len, lines.values()))} well-formed of {n_lines} lines", flush=True)

    # ---- questions: their unit with a gap, in English and in French
    asks = [q["question"] for q in data]
    fr = generate(a.learner, FR_SYSTEM, asks, 80, a.batch)
    gaps = generate(a.learner, ASK_SYSTEM, [f"Question: {x}" for x in asks + fr], 40, a.batch)
    gap = lambda s: parse(s.splitlines()[0] if s else "") or ("user", s or "?", "?")
    q_en, q_fr = [gap(s) for s in gaps[:len(asks)]], [gap(s) for s in gaps[len(asks):]]

    # ---- meaning: every part, every whole unit, every question into the multilingual encoder's space
    from transformers import AutoModel, AutoTokenizer
    etok, enc = AutoTokenizer.from_pretrained(a.encoder), AutoModel.from_pretrained(a.encoder, torch_dtype=torch.float16).to("cuda").eval()
    vec = {}

    @torch.no_grad()
    def embed(texts: list[str]) -> None:
        new = sorted({t for t in texts if t not in vec})
        for b in range(0, len(new), 256):
            x = etok([f"query: {t}" for t in new[b:b + 256]], return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
            h = enc(**x).last_hidden_state.float()
            m = x["attention_mask"][..., None].float()
            for t, v in zip(new[b:b + 256], F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu()):
                vec[t] = v
    whole = lambda u: f"{u[0]} {u[1]} {u[2]}"
    all_units = [u for us in lines.values() for u in us]
    embed([u[0] for u in all_units] + [u[1] for u in all_units] + [whole(u) for u in all_units]
          + [g[0] for g in q_en + q_fr] + [g[1] for g in q_en + q_fr] + asks + fr)
    print(f"{len(vec)} meanings encoded at {(time.time() - t0) / 60:.1f} min", flush=True)
    V = lambda ts: torch.stack([vec[t] for t in ts])

    def candidates(q, drop):
        """Every unit of this history (memory index, unit), the evidence memories dropped if asked."""
        return [(i, u) for i in range(len(q["memories"])) if i not in drop for u in lines.get(note_of(q, i), [])]

    def feats(question_text, g, cand):
        us = [u for _, u in cand]
        qv, sv, rv = vec[question_text], vec[g[0]], vec[g[1]]
        s_who, s_what, s_whole = V([u[0] for u in us]) @ sv, V([u[1] for u in us]) @ rv, V([whole(u) for u in us]) @ qv
        return torch.stack([s_who, s_what, s_whole, s_who * s_what], 1).numpy()

    # ---- binding: how the parts weigh, fitted on the other half of the questions (unit from an evidence memory?)
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    fits = {}
    for k in (0, 1):
        X, y = [], []
        for qi, q in enumerate(data):
            if qi % 2 == k or q["abstention"]:
                continue
            cand = candidates(q, set())
            if not cand:
                continue
            f = feats(q["question"], q_en[qi], cand)
            ev = set(q["evidence"])
            lab = np.array([i in ev for i, _ in cand])
            if lab.any():                                 # all positives, and the 200 most similar negatives
                neg = np.where(~lab)[0]
                neg = neg[np.argsort(-f[neg, 2])[:200]]
                X.append(f[np.concatenate([np.where(lab)[0], neg])])
                y.append(np.concatenate([np.ones(lab.sum()), np.zeros(len(neg))]))
        fits[k] = LogisticRegression(max_iter=2000,          # trained without fold k, used only on fold k
 class_weight="balanced").fit(np.concatenate(X), np.concatenate(y))
    print("binding weights (who, what, whole, who*what):", {k: [round(c, 2) for c in m.coef_[0]] for k, m in fits.items()}, flush=True)

    from memory_index import MemoryIndex, background_df
    bg = background_df()
    say = lambda i, q, u: f"({q['dates'][i]}) {u[0]} | {u[1]} | {u[2]}" if q["dates"][i] else f"{u[0]} | {u[1]} | {u[2]}"
    rows, jobs, lang = [], [], {"en": [], "fr": []}
    for qi, q in enumerate(data):
        present, ev = not q["abstention"], {i for i in q["evidence"] if i < len(q["memories"])}
        qd = f"(today {q['question_date']}) {q['question']}" if q.get("question_date") else q["question"]
        for size, drop, pres in [("full", set(), present)] + ([("full_no_evidence", ev, False)] if present and ev else []):
            keep = [i for i in range(len(q["memories"])) if i not in drop and taught(note_of(q, i))]
            idx = MemoryIndex(None, bg)
            for i in keep:
                idx.add(note_of(q, i))
            top = [keep[j] for _, j in idx.rank(q["question"])[:a.k]] if keep else []
            shown = {"notes_words": ([f"({q['dates'][i]}) {note_of(q, i)}" for i in top], top)}
            cand = candidates(q, drop)
            if cand:
                f = feats(q["question"], q_en[qi], cand)
                for mode, score in (("units_whole", f[:, 2]), ("units_bound", fits[qi % 2].predict_proba(f)[:, 1])):
                    best = np.argsort(-score)[:a.k]
                    shown[mode] = ([say(cand[j][0], q, cand[j][1]) for j in best], [cand[j][0] for j in best])
                if size == "full" and present:
                    ff = feats(fr[qi], q_fr[qi], cand)
                    for l_, g_ in (("en", f), ("fr", ff)):
                        best = np.argsort(-fits[qi % 2].predict_proba(g_)[:, 1])[:a.k]
                        lang[l_].append(bool({cand[j][0] for j in best} & ev))
            else:
                shown["units_whole"] = shown["units_bound"] = ([], [])
            for mode, (texts, src) in shown.items():
                rows.append({"size": size, "mode": mode, "present": pres, "type": q.get("type", ""), "gold": q["answers"][0],
                             "evidence_shown": bool(set(src) & ev)})
                jobs.append((qd, texts))

    # ---- speak
    if a.reader.startswith("/") and not Path(a.reader).exists():
        hits = glob.glob(f"/kaggle/input/**/{Path(a.reader).name}/config.json", recursive=True)
        if hits:
            a.reader = str(Path(hits[0]).parent)
    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.reader)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(a.reader, torch_dtype=torch.float16).to("cuda").eval()
    texts = []
    for q_, ms in jobs:
        listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(ms)) or "(no memories)"
        texts.append(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {q_}"}],
                                             tokenize=False, add_generation_prompt=True))
    replies = []
    for i in range(0, len(texts), 8):
        x = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=3000).to("cuda")
        with torch.no_grad():
            g = lm.generate(**x, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        replies += [tok.decode(z[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for z in g]
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))
    for r, o in zip(rows, replies):
        r["reply"], r["said"] = o, bool(o) and not refuses(o)
        r["right"] = r["present"] and r["said"] and recall_f1(o, r["gold"])[0] >= 0.5

    stem = f"lus_units{'_smoke' if a.questions else ''}"
    (L.RESULTS / f"{stem}_cases.json").write_text(json.dumps({"rows": rows, "units_sample": {n: lines[n] for n in list(lines)[:300]},
                                                             "questions": [{"en": e, "fr": f_, "gap_en": g1, "gap_fr": g2}
                                                                           for e, f_, g1, g2 in zip(asks, fr, q_en, q_fr)]}), encoding="utf-8")
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    res = {"questions": len(data), "notes_with_units": len(lines), "units": len(all_units),
           "well_formed_lines_pct": pc(len(all_units), n_lines), "minutes": round((time.time() - t0) / 60, 1),
           "evidence_in_top5_by_question_language": {l_: pc(sum(v), len(v)) for l_, v in lang.items()}, "modes": {}}
    for mode in ("notes_words", "units_whole", "units_bound"):
        full = [r for r in rows if r["mode"] == mode and r["size"] == "full"]
        gone = [r for r in rows if r["mode"] == mode and r["size"] == "full_no_evidence"]
        A, B = [r for r in full if r["present"]], [r for r in full if not r["present"]]
        t = {"right_pct": pc(sum(r["right"] for r in A), len(A)), "wrong_pct": pc(sum(r["said"] and not r["right"] for r in A), len(A)),
             "refused_pct": pc(sum(not r["said"] for r in A), len(A)), "made_up_pct": pc(sum(r["said"] for r in B), len(B)), "n": [len(A), len(B)]}
        t["score"] = round(t["right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
        res["modes"][mode] = {"full_history": t, "full_history_with_evidence_removed_made_up_pct": pc(sum(r["said"] for r in gone), len(gone)),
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
