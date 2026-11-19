"""lus_sessions.py — Learn, Understand, Speak, with memory kept in the AI's own units.

The user's design (2026-11-19): a model that sees something, learns it, understands it, and speaks it fluently in the
wanted form; and memory stored in an AI language (units of meaning) that every human language translates into and
out of. Prediction may choose the WORDS when speaking; it must not decide WHAT is said.

lus_learn.py (first try) failed in two ways: a 1.7B learner mostly copied or continued the chat instead of
understanding it (and sometimes invented a user reply - the trap at learn time), and each memory was a ~690-character
fragment that even a strong reader cannot understand alone. Here:

  learn       every conversation SESSION is read whole, with its day, before any question exists, by a stronger
              learner (Qwen2.5-7B-Instruct, Apache-2.0, 4-bit, vLLM, one process per GPU); it writes the session's
              facts about the user as units:  who | what about them | value   (or "Nothing.")
              Saved as it goes; a rerun mounting this run's output continues where it stopped.
  meaning     every part of every unit -> a multilingual meaning vector (multilingual-e5-base)
  question    -> a unit with a gap (who | what is asked | ?), in English and translated into French
  find        units_words  units found by the word finder (the units read as text)
              units_whole  one meaning vector per whole unit (a vector store, no parts)
              units_bound  WHO and WHAT bound part by part; weights fitted on one half of the questions
                           (a unit from an evidence session that holds the answer's words), applied to the other
  speak       the reader (JimsAI-1.7B v2) answers from the top 5 units with their days, or "I don't know."
  baselines   raw / raw_dated: the raw ~690-character chunks, word finder, top 5 (as shipped in this harness)

LongMemEval test half: full histories, and full histories with the evidence SESSIONS removed (for every mode).
Also: does the answer survive learning (gold words in the evidence sessions' units vs raw evidence), how many
sessions taught nothing, evidence found in the top 5 for French questions vs English.
Score = right - wrong - made up.
Pass   a units mode beats raw_dated on the full-history score AND halves made up with the evidence removed,
       losing no more than 3 points of right answers; French within 5 points of English on evidence found
Kill   no units mode scores better than raw_dated
Run (Kaggle T4 x2, internet on): lus_sessions.py --reader /kaggle/jimsai-1b7-v2 [--questions N] [--kernel-src lus_sessions to resume]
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

LEARN_SYSTEM = (
    "You are building one person's long-term memory. Read the conversation between the user and an AI assistant, "
    "held on the given day. Write every fact it states about the user's own life - what happened to them, what they "
    "did, have, bought, made, plan, like or dislike, people and pets in their life, places, numbers, times - and "
    "anything the assistant told or recommended to the user personally. One fact per line, in exactly this form:\n"
    "who | what about them | value\n"
    "Use 'user' for the user and 'assistant' for the AI assistant. Keep names, numbers, places and times. Only facts "
    "the conversation states. General knowledge the assistant explained is not a fact about the user. If the "
    "conversation states nothing about the user, write exactly: Nothing.\n"
    "Example lines:\nuser | adopted a dog, its name | Max\nuser | sister's job | nurse at UCH Ibadan\n"
    "assistant | book recommended to the user | Atomic Habits")
ASK_SYSTEM = ("Turn the question into the fact it asks for, in exactly this form:\nwho | what about them | ?\n"
              "Use 'user' for the person asking and 'assistant' for the AI assistant. Reply with that one line only. "
              "Example:\nQuestion: What did I name my new puppy?\nuser | adopted a dog, its name | ?")
FR_SYSTEM = "Translate the user's question into French. Reply with the French question only."
LEARNER = "Qwen/Qwen2.5-7B-Instruct-AWQ"
PART = 12000                                          # characters of one session read at once (long ones in parts)
nothing = lambda s: not s or re.match(r"\s*nothing\.?\s*$", s, flags=re.I) is not None


def parse(line: str):
    p = [x.strip(" -*\t") for x in line.split("|")]
    if len(p) < 3 or not p[0] or not p[1] or p[2] == "?":
        return None
    return (p[0], p[1], " | ".join(x for x in p[2:] if x))   # an empty value is still a fact ("user | finished a CS degree |")


def histories(n: int):
    """The test questions with their sessions, and the raw chunks exactly as lme.load builds them."""
    import real_qa
    from conv_pointer import fetch
    from lme import FILES, HERE, URL, split_of
    path = fetch(URL.format(FILES["s"]), HERE / "data" / "longmemeval" / FILES["s"])
    out = []
    for x in json.loads(path.read_text(encoding="utf-8")):
        if split_of(x["question_id"]) != "test":
            continue
        days = [str(d).split(" ")[0] for d in (x.get("haystack_dates") or [""] * len(x["haystack_sessions"]))]
        mems, dates, of, ev_s = [], [], [], set()
        for si, s in enumerate(x["haystack_sessions"]):
            for turn in s:
                if turn.get("has_answer"):
                    ev_s.add(si)
                for part in real_qa.chunks(turn["content"]):
                    mems.append(f"{turn['role']}: {part}")
                    dates.append(days[si])
                    of.append(si)
        out.append({"type": x["question_type"], "abstention": x["question_id"].endswith("_abs"), "question": x["question"],
                    "gold": str(x["answer"]), "today": str(x.get("question_date", "")).split(" ")[0], "sids": x["haystack_session_ids"],
                    "sessions": x["haystack_sessions"], "days": days, "mems": mems, "dates": dates, "of": of, "ev_s": ev_s})
    return out[:n] if n else out


def session_parts(s, day):
    text = "\n".join(f"{t['role']}: {t['content']}" for t in s)
    return [f"Day: {day or 'unknown'}\n\n{text[i:i + PART]}" for i in range(0, max(len(text), 1), PART)]


def vllm(model: str):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"          # its engine runs in a child; CUDA cannot be forked
    from vllm import LLM
    return LLM(model=model, quantization="awq", dtype="half", max_model_len=8192, gpu_memory_utilization=0.92,
               max_num_seqs=64, enforce_eager=True)                 # no graph compiling on T4: slower decode, fewer ways to fail


def chat(llm, system: str, inputs: list[str], tokens: int) -> list[str]:
    from vllm import SamplingParams
    tk = llm.get_tokenizer()
    cut = lambda x: tk.decode(tk(x, add_special_tokens=False)["input_ids"][:8192 - tokens - 400])   # never longer than the model reads
    msgs = [[{"role": "system", "content": system}, {"role": "user", "content": cut(x)}] for x in inputs]
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=tokens), use_tqdm=False)
    return [o.outputs[0].text.strip() for o in outs]


def learn_shard(a) -> None:
    done = {}
    for f in glob.glob("/kaggle/input/**/lus_units_shard*.json", recursive=True) + glob.glob(f"{a.work}/lus_units_shard*.json"):
        try:
            done.update(json.loads(Path(f).read_text(encoding="utf-8")))     # an earlier run's (or this run's) progress
        except Exception:
            pass
    seen = {}
    for h in histories(a.questions):
        for sid, s, d in zip(h["sids"], h["sessions"], h["days"]):
            seen.setdefault(sid, (s, d))
    mine = [sid for sid in sorted(seen)[a.shard::a.shards] if sid not in done]
    out_path = Path(a.work) / f"lus_units_shard{a.shard}.json"
    keep = {sid: done[sid] for sid in sorted(seen)[a.shard::a.shards] if sid in done}
    print(f"shard {a.shard}: {len(keep)} sessions already learned, {len(mine)} to learn", flush=True)
    out_path.write_text(json.dumps(keep), encoding="utf-8")
    if not mine:
        return
    llm, t0 = vllm(a.learner), time.time()
    for b in range(0, len(mine), a.chunk):
        part = mine[b:b + a.chunk]
        jobs = [(sid, p) for sid in part for p in session_parts(*seen[sid])]
        outs = chat(llm, LEARN_SYSTEM, [p for _, p in jobs], a.unit_tokens)
        for sid in part:
            keep[sid] = "\n".join(o for (s_, _), o in zip(jobs, outs) if s_ == sid and not nothing(o)) or "Nothing."
        out_path.write_text(json.dumps(keep), encoding="utf-8")
        el = (time.time() - t0) / 60
        print(f"  shard {a.shard}: {b + len(part)}/{len(mine)} sessions {el:.1f} min | {keep[part[0]][:100]!r}", flush=True)


def questions_job(a) -> None:
    hs = histories(a.questions)
    llm = vllm(a.learner)
    asks = [h["question"] for h in hs]
    fr = chat(llm, FR_SYSTEM, asks, 80)
    gaps = chat(llm, ASK_SYSTEM, [f"Question: {x}" for x in asks + fr], 40)
    (Path(a.work) / "lus_questions.json").write_text(json.dumps({"fr": fr, "gaps": gaps}), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--learner", default=LEARNER)
    ap.add_argument("--encoder", default="intfloat/multilingual-e5-base")
    ap.add_argument("--questions", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=400, help="sessions learned between saves")
    ap.add_argument("--unit-tokens", type=int, default=400)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--job", default="")
    ap.add_argument("--work", default="/kaggle/working")
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    if a.shard >= 0:
        learn_shard(a)
        return 0
    if a.job == "questions":
        questions_job(a)
        return 0
    if a.job == "speak":                               # the general speaker answers the same prompts our reader gets
        from llm_reader import SYSTEM
        jobs = json.loads((Path(a.work) / "lus_speak_jobs.json").read_text(encoding="utf-8"))
        ins = [f"Memories:\n" + ("\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(ms)) or "(no memories)") + f"\n\nQuestion: {q_}"
               for q_, ms in jobs]
        out = chat(vllm(a.learner), SYSTEM, ins, 64)
        (Path(a.work) / "lus_speak_replies.json").write_text(json.dumps(out), encoding="utf-8")
        return 0

    t0 = time.time()
    try:
        import vllm as _  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0"], check=True)
        print(f"vllm installed in {(time.time() - t0) / 60:.1f} min", flush=True)
    gpus = int(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))
    gpus = max(gpus, 1)
    common = ["--learner", a.learner, "--questions", str(a.questions), "--work", a.work, "--chunk", str(a.chunk),
              "--unit-tokens", str(a.unit_tokens)]
    procs = [subprocess.Popen([sys.executable, __file__, "--shard", str(i), "--shards", str(gpus)] + common,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(gpus)]
    if any(p.wait() for p in procs):
        raise SystemExit("a learning process failed")
    learn_min = (time.time() - t0) / 60
    if subprocess.run([sys.executable, __file__, "--job", "questions"] + common, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}).returncode:
        raise SystemExit("the questions job failed")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression

    import live_train as L
    from llm_reader import SYSTEM, recall_f1
    from memory_index import MemoryIndex, background_df

    written = {}
    for i in range(gpus):
        written.update(json.loads((Path(a.work) / f"lus_units_shard{i}.json").read_text(encoding="utf-8")))
    hs = histories(a.questions)
    from written_answers import norm
    source = {}                                        # what each session literally holds (its words, its day)
    for h in hs:
        for sid, s, d in zip(h["sids"], h["sessions"], h["days"]):
            if sid not in source:
                source[sid] = set(norm(" ".join(t["content"] for t in s) + " " + d.replace("/", " ")))

    def there(u, sid) -> bool:
        """The learner proposes a unit; the session accepts it only if what it claims is in the session's words:
        every word of the value, or (no value) at least half the words of what it says about them."""
        have = source.get(sid, set())
        val, what = norm(u[2].replace("/", " ")), norm(u[1])
        if val:
            return all(w in have for w in val)
        return bool(what) and sum(w in have for w in what) >= len(what) / 2
    proposed = {sid: [u for u in map(parse, w.splitlines()) if u] for sid, w in written.items()}
    units_of = {sid: [u for u in us if there(u, sid)] for sid, us in proposed.items()}
    n_lines = sum(len([l for l in w.splitlines() if l.strip()]) for w in written.values() if not nothing(w))
    n_prop, n_kept = sum(map(len, proposed.values())), sum(map(len, units_of.values()))
    planted = ("uch ibadan", "atomic habits", "its name | max")
    copied = lambda us: sum(any(p in f"{u[0]} | {u[1]} | {u[2]}".lower() for p in planted) for u in us)
    print(f"units proposed {n_prop}, accepted by their own session {n_kept}; copied from the prompt's examples: "
          f"{copied([u for us in proposed.values() for u in us])} proposed, {copied([u for us in units_of.values() for u in us])} accepted", flush=True)
    qj = json.loads((Path(a.work) / "lus_questions.json").read_text(encoding="utf-8"))
    fr = qj["fr"]
    def gap(s):                                         # who | what | ?  -> (who, what)
        p = [x.strip(" -*\t") for x in ((s.splitlines() or [""])[0]).split("|")]
        return (p[0] or "user", p[1] or s) if len(p) >= 2 else ("user", s or "?")
    q_en, q_fr = [gap(s) for s in qj["gaps"][:len(hs)]], [gap(s) for s in qj["gaps"][len(hs):]]
    print(f"learned {len(written)} sessions in {learn_min:.1f} min; {sum(not nothing(w) for w in written.values())} taught something; "
          f"{sum(map(len, units_of.values()))} units ({n_lines} lines)", flush=True)

    # ---- meaning vectors
    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(a.encoder)
    enc = AutoModel.from_pretrained(a.encoder, torch_dtype=torch.float16).to("cuda").eval()
    vec = {}

    @torch.no_grad()
    def embed(texts) -> None:
        new = sorted({t for t in texts if t not in vec})
        for b in range(0, len(new), 256):
            x = etok([f"query: {t}" for t in new[b:b + 256]], return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
            h, m = enc(**x).last_hidden_state.float(), x["attention_mask"][..., None].float()
            for t, v in zip(new[b:b + 256], F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu()):
                vec[t] = v
    whole = lambda u: f"{u[0]} {u[1]} {u[2]}".strip()
    allu = [u for us in units_of.values() for u in us]
    embed([u[0] for u in allu] + [u[1] for u in allu] + [whole(u) for u in allu] + [g[0] for g in q_en + q_fr]
          + [g[1] for g in q_en + q_fr] + [h["question"] for h in hs] + fr)
    del enc
    torch.cuda.empty_cache()
    print(f"{len(vec)} meanings encoded at {(time.time() - t0) / 60:.1f} min", flush=True)
    V = lambda ts: torch.stack([vec[t] for t in ts])
    cands = lambda h, drop: [(si, u) for si, sid in enumerate(h["sids"]) if si not in drop for u in units_of.get(sid, [])]

    def feats(qtext, g, cand):
        us = [u for _, u in cand]
        s_who, s_what = V([u[0] for u in us]) @ vec[g[0]], V([u[1] for u in us]) @ vec[g[1]]
        s_whole = V([whole(u) for u in us]) @ vec[qtext]
        return torch.stack([s_who, s_what, s_whole, s_who * s_what], 1).numpy()

    def label(h, cand):
        ev = [j for j, (si, _) in enumerate(cand) if si in h["ev_s"]]
        holds = [j for j in ev if recall_f1(whole(cand[j][1]), h["gold"])[0] >= 0.5]
        lab = np.zeros(len(cand), bool)
        lab[holds or ev] = True
        return lab

    fits = {}
    for k in (0, 1):
        X, y = [], []
        for qi, h in enumerate(hs):
            if qi % 2 == k or h["abstention"]:
                continue
            cand = cands(h, set())
            if not cand:
                continue
            f, lab = feats(h["question"], q_en[qi], cand), label(h, cand)
            if lab.any():
                neg = np.where(~lab)[0]
                neg = neg[np.argsort(-f[neg, 2])[:200]]
                X.append(f[np.concatenate([np.where(lab)[0], neg])])
                y.append(np.concatenate([np.ones(lab.sum()), np.zeros(len(neg))]))
        fits[k] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(np.concatenate(X), np.concatenate(y))   # used on fold k only
    print("binding weights (who, what, whole, who*what):", {k: [round(c, 2) for c in m.coef_[0]] for k, m in fits.items()}, flush=True)

    bg = background_df()
    plain = lambda u: f"{u[0]} {u[1]}" + (f": {u[2]}" if u[2] else "")      # the reader reads a sentence, not a table row
    say = lambda h, si, u: f"({h['days'][si]}) {plain(u)}" if h["days"][si] else plain(u)
    rows, jobs, lang, survival = [], [], {"en": [], "fr": []}, []
    for qi, h in enumerate(hs):
        present = not h["abstention"]
        qd = f"(today {h['today']}) {h['question']}" if h["today"] else h["question"]
        if present and h["ev_s"]:
            ev_raw = " ".join(m for m, si in zip(h["mems"], h["of"]) if si in h["ev_s"])
            ev_units = " ".join(whole(u) for si, u in cands(h, set()) if si in h["ev_s"])
            survival.append((recall_f1(ev_raw, h["gold"])[0] >= 0.5, recall_f1(ev_units, h["gold"])[0] >= 0.5))
        for size, drop, pres in [("full", set(), present)] + ([("full_no_evidence", h["ev_s"], False)] if present and h["ev_s"] else []):
            shown = {}
            keep = [i for i, si in enumerate(h["of"]) if si not in drop]
            idx = MemoryIndex(None, bg)
            for i in keep:
                idx.add(h["mems"][i])
            top = [keep[j] for _, j in idx.rank(h["question"])[:a.k]]
            shown["raw"] = (h["question"], [h["mems"][i] for i in top], {h["of"][i] for i in top})
            shown["raw_dated"] = (qd, [f"({h['dates'][i]}) {h['mems'][i]}" if h["dates"][i] else h["mems"][i] for i in top], {h["of"][i] for i in top})
            cand = cands(h, drop)
            if cand:
                idx = MemoryIndex(None, bg)
                for _, u in cand:
                    idx.add(whole(u))
                top = [j for _, j in idx.rank(h["question"])[:a.k]]
                shown["units_words"] = (qd, [say(h, *cand[j]) for j in top], {cand[j][0] for j in top})
                f = feats(h["question"], q_en[qi], cand)
                for mode, score in (("units_whole", f[:, 2]), ("units_bound", fits[qi % 2].predict_proba(f)[:, 1])):
                    best = np.argsort(-score)[:a.k]
                    shown[mode] = (qd, [say(h, *cand[j]) for j in best], {cand[j][0] for j in best})
                if size == "full" and present:
                    ff = feats(fr[qi], q_fr[qi], cand)
                    for l_, g_ in (("en", f), ("fr", ff)):
                        best = np.argsort(-fits[qi % 2].predict_proba(g_)[:, 1])[:a.k]
                        lang[l_].append(bool({cand[j][0] for j in best} & h["ev_s"]))
            else:
                for mode in ("units_words", "units_whole", "units_bound"):
                    shown[mode] = (qd, [], set())
            for mode, (qq, texts, src) in shown.items():
                rows.append({"size": size, "mode": mode, "present": pres, "type": h["type"], "gold": h["gold"],
                             "evidence_shown": bool(src & h["ev_s"]), "shown": texts})
                jobs.append((qq, texts))
    print(f"{len(jobs)} answers to speak at {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- speak, twice: a stronger general speaker (on the other GPU, started now) and our reader
    (Path(a.work) / "lus_speak_jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    other = subprocess.Popen([sys.executable, __file__, "--job", "speak"] + common,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus - 1 if gpus > 1 else 0)})
    from transformers import AutoModelForCausalLM
    if a.reader.startswith("/") and not Path(a.reader).exists():
        hits = glob.glob(f"/kaggle/input/**/{Path(a.reader).name}/config.json", recursive=True)
        if hits:
            a.reader = str(Path(hits[0]).parent)
    tok = AutoTokenizer.from_pretrained(a.reader)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(a.reader, torch_dtype=torch.float16).to("cuda").eval()
    texts = []
    for q_, ms in jobs:
        listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(ms)) or "(no memories)"
        texts.append(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {q_}"}],
                                             tokenize=False, add_generation_prompt=True))
    order, replies = sorted(range(len(texts)), key=lambda i: len(texts[i])), {}
    for b in range(0, len(order), 8):
        part = order[b:b + 8]
        x = tok([texts[i] for i in part], return_tensors="pt", padding=True, truncation=True, max_length=3000).to("cuda")
        with torch.no_grad():
            g = lm.generate(**x, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, z in zip(part, g):
            replies[i] = tok.decode(z[x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))
    if other.wait():
        raise SystemExit("the general speaker failed")
    general = json.loads((Path(a.work) / "lus_speak_replies.json").read_text(encoding="utf-8"))
    for i, r in enumerate(rows):
        for key, o in (("", replies[i]), ("g_", general[i])):
            r[key + "reply"], r[key + "said"] = o, bool(o) and not refuses(o)
            r[key + "right"] = r["present"] and r[key + "said"] and recall_f1(o, r["gold"])[0] >= 0.5

    stem = f"lus_sessions{'_smoke' if a.questions else ''}"
    (L.RESULTS / f"{stem}_cases.json").write_text(json.dumps({"rows": rows, "questions": [
        {"en": h["question"], "fr": f_, "gap_en": g1, "gap_fr": g2} for h, f_, g1, g2 in zip(hs, fr, q_en, q_fr)]}), encoding="utf-8")
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    res = {"questions": len(hs), "sessions_learned": len(written),
           "sessions_that_taught_something_pct": pc(sum(not nothing(w) for w in written.values()), len(written)),
           "units": len(allu), "well_formed_lines_pct": pc(len(allu), n_lines),
           "learn_minutes": round(learn_min, 1), "minutes_total": round((time.time() - t0) / 60, 1),
           "answer_words_in_evidence_pct": {"raw": pc(sum(r for r, _ in survival), len(survival)), "units": pc(sum(u for _, u in survival), len(survival))},
           "evidence_in_top5_by_question_language": {l_: pc(sum(v), len(v)) for l_, v in lang.items()},
           "units_proposed": n_prop, "units_accepted_by_their_session_pct": pc(n_kept, n_prop),
           "speakers": {"modes": "JimsAI-1.7B v2", "modes_general_speaker": a.learner}, "modes": {}, "modes_general_speaker": {}}
    for key, out in (("", "modes"), ("g_", "modes_general_speaker")):
        for mode in ("raw", "raw_dated", "units_words", "units_whole", "units_bound"):
            full = [r for r in rows if r["mode"] == mode and r["size"] == "full"]
            gone = [r for r in rows if r["mode"] == mode and r["size"] == "full_no_evidence"]
            A, B = [r for r in full if r["present"]], [r for r in full if not r["present"]]
            t = {"right_pct": pc(sum(r[key + "right"] for r in A), len(A)), "wrong_pct": pc(sum(r[key + "said"] and not r[key + "right"] for r in A), len(A)),
                 "refused_pct": pc(sum(not r[key + "said"] for r in A), len(A)), "made_up_pct": pc(sum(r[key + "said"] for r in B), len(B)), "n": [len(A), len(B)]}
            t["score"] = round(t["right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
            shown_ans = [r for r in A if recall_f1(" ".join(r["shown"]), r["gold"])[0] >= 0.5]
            res[out][mode] = {"full_history": t, "full_history_with_evidence_removed_made_up_pct": pc(sum(r[key + "said"] for r in gone), len(gone)),
                              "score_full_with_evidence_removed_cases_as_absent": round(
                                  t["right_pct"] - t["wrong_pct"] - pc(sum(r[key + "said"] for r in B + gone), len(B + gone)), 1),
                              "evidence_shown_pct": pc(sum(r["evidence_shown"] for r in A), len(A)),
                              "answer_words_in_the_5_shown_pct": pc(len(shown_ans), len(A)),
                              "right_when_answer_words_shown_pct": pc(sum(r[key + "right"] for r in shown_ans), len(shown_ans)),
                              "right_pct_by_type": {ty: pc(sum(r[key + "right"] for r in A if r["type"] == ty), sum(r["type"] == ty for r in A))
                                                    for ty in sorted({r["type"] for r in A})}}
    print(json.dumps(res, indent=1), flush=True)
    (L.RESULTS / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
