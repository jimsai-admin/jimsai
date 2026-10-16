"""citation_margin.py — how much must a memory raise the answer's likelihood to count as its evidence?

The core keeps a memory as evidence when it makes the reader's own answer more likely than no memory
(llm_reader.citation_gain). At "more than 0" it over-cites ("21" cited "I am 23 years old"), and an
uncited reply that drew on memories (a story about the owner) was labelled general knowledge. The margin
is measured here instead of chosen:
  personal  LongMemEval oracle questions; in view: the user turns holding the answer + other users' turns,
            5 in all, shuffled; the reader answers with the product prompt; each memory in view is
            labelled evidence / not evidence
  general   GSM8K test questions, terse sums from GSM8K train's own calculator steps ("48/2=?"), ARC
            questions, each shown with 5 personal turns: no memory is their evidence
Margin = the value that best separates evidence from non-evidence (F1) on the TRAIN half; precision /
recall reported on the TEST half at 0 and at the margin; plus how often each kind of question is refused
(the owner's "2 + 6 =?" got "I don't know").
Saves results/citation_margin.json.
Run (Kaggle GPU, internet on): citation_margin.py --model /kaggle/jimsai-1b7-v2
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
from pathlib import Path

import torch

from llm_reader import SYSTEM, answer_gain, citation_gain
from lme import load

HERE = Path(__file__).parent


def find_model(path: str) -> str:
    if Path(path, "config.json").exists():
        return path
    hits = glob.glob(f"/kaggle/input/**/{Path(path).name}/config.json", recursive=True)
    return str(Path(hits[0]).parent) if hits else path


def f1_at(rows, m):
    tp = sum(g > m and e for g, e in rows)
    fp = sum(g > m and not e for g, e in rows)
    fn = sum(g <= m and e for g, e in rows)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": round(100 * p, 1), "recall": round(100 * r, 1), "f1": round(100 * 2 * p * r / max(p + r, 1e-9), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--n-general", type=int, default=100)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = find_model(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).to("cuda").eval()
    import grow_rows
    grow_rows.maybe_attach(lm, path)
    rng = random.Random(3)

    qs = [q for q in load("oracle") if not q["abstention"]]
    pool = [t[len("user: "):] for q in qs for t in q["memories"] if t.startswith("user: ")]
    cases = []
    for q in qs:
        ev = list(dict.fromkeys(q["memories"][i][len("user: "):] for i in q["evidence"] if q["memories"][i].startswith("user: ")))[:3]
        if not ev:
            continue
        others = [t for t in rng.sample(pool, 20) if t not in ev][: 5 - len(ev)]
        view = ev + others
        rng.shuffle(view)
        cases.append({"kind": "personal", "split": q["split"], "question": q["question"], "view": view, "evidence": set(ev)})
    gsm_test = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n_general))
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    terse = []
    for r in gsm_train:
        for expr, _ in re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"]):
            terse.append(f"{expr.strip()}=?")
            break
        if len(terse) >= a.n_general:
            break
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(a.n_general))
    general = [("gsm8k", r["question"]) for r in gsm_test] + [("terse_sum", t) for t in terse] + [("arc", r["question"]) for r in arc]
    for i, (kind, text) in enumerate(general):
        cases.append({"kind": kind, "split": "train" if i % 2 == 0 else "test", "question": text,
                      "view": rng.sample(pool, 5), "evidence": set()})
    print(f"{sum(c['kind'] == 'personal' for c in cases)} personal, {len(general)} general cases", flush=True)

    def prompt(c):
        listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(c["view"]))
        c["listed"] = listed
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {c['question']}"}],
                                       tokenize=False, add_generation_prompt=True)

    for i in range(0, len(cases), 16):
        part = cases[i:i + 16]
        enc = tok([prompt(c) for c in part], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        for c, x in zip(part, g):
            c["out"] = tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    rows = {"train": [], "test": []}
    allg = {"train": [], "test": []}
    for c in cases:
        c["refused"] = c["out"].lower().startswith(("i don't know", "i dont know"))
        if c["refused"]:
            continue
        ans = re.sub(r"\s*\[\d+\]", "", c["out"]).strip()
        with torch.no_grad():
            c["all_gain"] = answer_gain(lm, tok, c["question"], ans, c["listed"])
            c["gains"] = [citation_gain(lm, tok, c["question"], ans, m) for m in c["view"]]
        rows[c["split"]] += [(gg, m in c["evidence"]) for gg, m in zip(c["gains"], c["view"])]
        allg[c["split"]].append((c["all_gain"], c["kind"] == "personal"))
    grid = sorted({round(x / 100, 2) for x in range(0, 301, 2)})
    margin = max(grid, key=lambda m: (f1_at(rows["train"], m)["f1"], -m))
    margin_all = max(grid, key=lambda m: (f1_at(allg["train"], m)["f1"], -m))
    res = {"model": path, "margin": margin, "margin_all_memories": margin_all,
           "test_per_memory": {"at_0": f1_at(rows["test"], 0.0), "at_margin": f1_at(rows["test"], margin)},
           "test_source_is_memory": {"at_0": f1_at(allg["test"], 0.0), "at_margin": f1_at(allg["test"], margin_all)},
           "refused_pct": {k: round(100 * sum(c["refused"] for c in cases if c["kind"] == k) /
                                    max(sum(c["kind"] == k for c in cases), 1), 1)
                           for k in ("personal", "gsm8k", "terse_sum", "arc")},
           "samples": [{"kind": c["kind"], "q": c["question"][:120], "out": c["out"][:160]} for c in cases[::40]]}
    print(json.dumps(res, indent=1), flush=True)
    (HERE / "results" / "citation_margin.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if Path("/kaggle/working").exists():
        Path("/kaggle/working/citation_margin.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
