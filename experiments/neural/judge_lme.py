"""judge_lme.py — score our LongMemEval answers the way the paper does, so the gap to frontier systems is real.

Our harness counts an answer right when it holds at least half the reference answer's words. The LongMemEval paper
(Wu et al. 2024) instead asks a judge model "is the model response correct? yes or no" with a prompt per question
type (off-by-one days allowed for temporal questions, the updated value for knowledge updates, a rubric for
preferences, and "did it say it cannot answer" for the unanswerable questions). This script downloads the official
evaluation file from the LongMemEval repository at run time and uses its own get_anscheck_prompt, so the prompts
are exactly the paper's. The judge differs: the paper used GPT-4o (paid); here a free local judge,
Qwen2.5-14B-Instruct (4-bit, vLLM). Its agreement with the word-overlap rule is reported.

Input  lus_sessions_eval2's per-case replies (full histories: 247 answerable + 13 unanswerable test questions;
       5 ways of finding memories x 2 speakers: JimsAI-1.7B v2 and Qwen2.5-7B)
Output per way and speaker: the paper's accuracy (share of all 260 questions judged correct, unanswerable ones
       included), and right / wrong / refused / made up with "right" judged.
Run (Kaggle T4, internet on): judge_lme.py   (mounts lus_sessions_eval2's output)
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/evaluation/evaluate_qa.py"
MODES = ("raw", "raw_dated", "units_words", "units_whole", "units_bound")


def official_prompt():
    """The paper's own get_anscheck_prompt, taken from its repository (only that function is run)."""
    src = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt")
    space = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "evaluate_qa.py", "exec"), space)
    return space["get_anscheck_prompt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    a = ap.parse_args()
    try:
        import vllm  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0"], check=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    import live_train as L
    from llm_reader import recall_f1
    from lus_sessions import histories

    hit = sorted(glob.glob("/kaggle/input/**/lus_sessions_cases.json", recursive=True))
    if not hit:
        raise SystemExit("lus_sessions_eval2's cases are not mounted")
    rows = json.loads(Path(hit[0]).read_text(encoding="utf-8"))["rows"]
    hs, i, todo = histories(0), 0, []
    for h in hs:                                       # rows were written per question, per store, per mode, in this order
        sizes = ["full"] + (["full_no_evidence"] if not h["abstention"] and h["ev_s"] else [])
        for size in sizes:
            for mode in MODES:
                r = rows[i]
                assert r["size"] == size and r["mode"] == mode and r["gold"] == h["gold"], (i, r["size"], r["mode"])
                if size == "full":
                    todo.append((h, r))
                i += 1
    assert i == len(rows)
    get = official_prompt()
    prompts, keys = [], []
    for h, r in todo:
        for sp in ("", "g_"):
            prompts.append(get(h["type"], h["question"], h["gold"], r[sp + "reply"], abstention=h["abstention"]))
            keys.append((id(r), sp))
    print(f"{len(prompts)} answers to judge; example prompt:\n{prompts[0][:600]}", flush=True)

    from vllm import LLM, SamplingParams
    # a 14B judge fills most of a T4 (9.4 GB); short prompts and few at once leave room for its warm-up
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cutlass-dsl"])   # vLLM's start-up warm-up imports it
    try:
        llm = LLM(model=a.judge, quantization="awq", dtype="half", max_model_len=2048, gpu_memory_utilization=0.88,
                  max_num_seqs=32, enforce_eager=True)
    except Exception as e:                             # the 7B model is known to start on these GPUs
        print(f"{a.judge} did not start ({type(e).__name__}); judging with Qwen2.5-7B-Instruct instead", flush=True)
        a.judge = "Qwen/Qwen2.5-7B-Instruct-AWQ"
        llm = LLM(model=a.judge, quantization="awq", dtype="half", max_model_len=2048, gpu_memory_utilization=0.88,
                  max_num_seqs=32, enforce_eager=True)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0, max_tokens=10), use_tqdm=False)
    label = {k: "yes" in o.outputs[0].text.strip().lower() for k, o in zip(keys, outs)}    # the paper's own rule

    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))
    pc = lambda k, n: round(100 * k / max(n, 1), 1)
    res = {"judge": a.judge, "prompts_from": URL, "questions": len(hs), "answers_judged": len(prompts), "speakers": {}}
    agree = []
    for sp, name in (("", "JimsAI-1.7B v2"), ("g_", "Qwen2.5-7B-Instruct")):
        out = {}
        for mode in MODES:
            S = [(h, r) for h, r in todo if r["mode"] == mode]
            A, B = [(h, r) for h, r in S if not h["abstention"]], [(h, r) for h, r in S if h["abstention"]]
            ok = lambda r: label[(id(r), sp)]
            said = lambda r: bool(r[sp + "reply"]) and not refuses(r[sp + "reply"])
            for h, r in A:
                agree.append(ok(r) == (said(r) and recall_f1(r[sp + "reply"], h["gold"])[0] >= 0.5))
            t = {"paper_accuracy_pct": pc(sum(ok(r) for _, r in S), len(S)),
                 "answerable_judged_right_pct": pc(sum(ok(r) for _, r in A), len(A)),
                 "unanswerable_judged_right_pct": pc(sum(ok(r) for _, r in B), len(B)),
                 "wrong_pct": pc(sum(said(r) and not ok(r) for _, r in A), len(A)),
                 "refused_pct": pc(sum(not said(r) for _, r in A), len(A)),
                 "made_up_pct": pc(sum(said(r) for _, r in B), len(B)), "n": [len(A), len(B)],
                 "word_overlap_right_pct": pc(sum(r[sp + "right"] for _, r in A), len(A))}
            t["score"] = round(t["answerable_judged_right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
            t["judged_right_by_type"] = {ty: pc(sum(ok(r) for h, r in A if h["type"] == ty), sum(h["type"] == ty for h, _ in A))
                                         for ty in sorted({h["type"] for h, _ in A})}
            out[mode] = t
        res["speakers"][name] = out
    res["judge_agrees_with_word_overlap_pct"] = pc(sum(agree), len(agree))
    print(json.dumps(res, indent=1), flush=True)
    (L.RESULTS / "judge_lme.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (L.RESULTS / "judge_lme_cases.json").write_text(json.dumps(
        [{"question": h["question"], "type": h["type"], "gold": h["gold"], "mode": r["mode"], "reply": r[sp + "reply"],
          "speaker": sp or "v2", "judged": label[(id(r), sp)]} for h, r in todo for sp in ("", "g_")]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
