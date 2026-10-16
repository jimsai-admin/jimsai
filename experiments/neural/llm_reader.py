"""llm_reader.py — Phase 0 of MLM on a pretrained model: does an open small LM read JimsAI's memories better?

Same pipeline shape as the core, with the reader swapped:
  find     JimsAI's finder (word vote, words only) picks the top --k memories of the user's history
  read     SmolLM2-360M-Instruct (HuggingFaceTB, Apache-2.0) reads the numbered memories and the
           question; it is told to answer only from them, cite the memory number, or reply
           "I don't know" (instructions in the prompt; no code rule decides the answer)
  score    LongMemEval TEST questions (lme.py split), full histories and small stores (3/10/30
           memories, answer present or absent), the same tally as lme_eval.py:
           answerable right / wrong / refused, made up when the fact is absent.
           A generated sentence is longer than the gold answer, so "right" = the answer covers at
           least half of the gold answer's words (recall >= 0.5); word F1 is reported too.
           Also: how often the cited memory is one that holds the answer.
  probes   a few everyday messages with no memories (conversation, arithmetic), printed as they are
Baseline to beat (from-scratch MLM, full history): right 9.3 / wrong 27.9 / made up 15.4.
Run (Kaggle GPU, internet on): llm_reader.py --model HuggingFaceTB/SmolLM2-360M-Instruct
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter

import torch

import live_train as L
from lme import dated, load
from memory_index import MemoryIndex, background_df
from written_answers import norm

SYSTEM = ("You are JimsAI, a personal assistant with a memory of what the user told you. For questions about the "
          "user's own life, answer only from the numbered memories, give a short answer and cite the memory like [2]; "
          "if the memories do not hold the answer, reply exactly: I don't know. For general questions and tasks, "
          "answer helpfully and do not cite memories.")
SIZES = (3, 10, 30)


@torch.no_grad()
def citation_support(lm, tok, question: str, answer: str, memory: str) -> float:
    """The model's own judgement: P(Yes) / (P(Yes) + P(No)) that the memory holds the answer.
    Used to drop citations it cannot back (the reader sometimes cites a memory for a general answer)."""
    msgs = [{"role": "user", "content": f"Memory: {memory[:500]}\nQuestion: {question}\nAnswer: {answer}\n"
                                        "Does the memory contain the information given in the answer? Reply Yes or No."}]
    enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(lm.device)
    logits = lm(**enc).logits[0, -1].float()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No")]
    py, pn = torch.logsumexp(logits[yes], 0), torch.logsumexp(logits[no], 0)
    return float(torch.sigmoid(py - pn))


@torch.no_grad()
def answer_gain(lm, tok, question: str, answer: str, listed: str) -> float:
    """Counterfactual evidence test: how much more likely the model finds its own answer WITH these
    memories than with none (mean log-probability per answer token, nats)."""
    def logp(lst: str) -> float:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Memories:\n{lst}\n\nQuestion: {question}"}]
        p = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
        t = tok(answer, add_special_tokens=False)["input_ids"]
        if not t:
            return 0.0
        ids = torch.tensor([p + t], device=lm.device)
        lp = torch.log_softmax(lm(input_ids=ids).logits[0, len(p) - 1:-1].float(), -1)
        return float(lp[torch.arange(len(t)), torch.tensor(t, device=lm.device)].mean())
    return logp(listed) - logp("(no memories)")


def citation_gain(lm, tok, question: str, answer: str, memory: str) -> float:
    """The same test for one memory. A memory that does not make the answer more likely is not its
    evidence. (A direct Yes/No question to a 360M model said 'yes' to "My name is ..." supporting "2 + 7 = 9".)"""
    return answer_gain(lm, tok, question, answer, f"[1] {memory[:500]}")


def recall_f1(pred: str, gold: str) -> tuple[float, float]:
    p, g = norm(pred), norm(gold)
    same = sum((Counter(p) & Counter(g)).values())
    if not same:
        return 0.0, 0.0
    r, pr = same / len(g), same / len(p)
    return r, 2 * pr * r / (pr + r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--file", default="s")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gsm8k", type=int, default=200, help="GSM8K test problems for task solving (0 = skip)")
    ap.add_argument("--arc", type=int, default=0, help="ARC-Challenge test questions for reasoning (0 = skip)")
    ap.add_argument("--skip-memory", action="store_true", help="only the general tests (probes, GSM8K, ARC)")
    ap.add_argument("--verify-citations", action="store_true",
                    help="drop citations the model itself judges unsupported (citation_support < 0.5)")
    ap.add_argument("--dated", action="store_true", help="show memories with the day they were told and today's date")
    ap.add_argument("--rows-off", action="store_true", help="a grown model with its added rows switched off (must equal its base)")
    ap.add_argument("--plain-general", action="store_true",
                    help="ask the general probes and GSM8K with no JimsAI instruction (the raw model's own ability)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import glob as _glob
    from pathlib import Path as _P
    if a.model.startswith("/") and not _P(a.model).exists():      # an earlier Kaggle run's output: find where it is mounted
        hits = _glob.glob(f"/kaggle/input/**/{_P(a.model).name}/config.json", recursive=True)
        if hits:
            a.model = str(_P(hits[0]).parent)
            print("model found at", a.model, flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    import grow_rows
    if grow_rows.maybe_attach(lm, a.model):
        grow_rows.set_enabled(lm, not a.rows_off)
        print(f"grown rows attached ({'off' if a.rows_off else 'on'})", flush=True)
    bg = background_df()
    data = [q for q in load(a.file) if q["split"] == "test"] if not a.skip_memory else []
    rng = random.Random(7)

    def prompt(question: str, mems: list[str]) -> str:
        listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(mems)) or "(no memories)"
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {question}"}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(prompts: list[str]) -> list[str]:
        out = []
        for i in range(0, len(prompts), a.batch):
            enc = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True, truncation=True, max_length=3000).to(dev)
            g = lm.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            out += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
        return out

    # build every case first, then generate in batches
    cases = []
    for q in data:
        present = not q["abstention"]
        stores = [("full", q["memories"], set(q["evidence"]), present)]
        ev = [i for i in q["evidence"] if i < len(q["memories"])]
        rest = [i for i in range(len(q["memories"])) if i not in set(ev)]
        for z in SIZES:
            others = rng.sample(rest, min(z, len(rest)))
            if present and ev and z > len(ev):
                stores.append((z, [q["memories"][i] for i in ev + others[:z - len(ev)]], set(range(len(ev))), True))
            stores.append((z, [q["memories"][i] for i in others], set(), False))
        for size, store, evidence, pres in stores:
            idx = MemoryIndex(None, bg)
            for m in store:
                idx.add(m)
            top = [j for _, j in idx.rank(q["question"])[:a.k]]
            shown, asked = [store[j] for j in top], q["question"]
            if a.dated:
                day = dict(zip(q["memories"], q["dates"]))
                asked, shown = dated(asked, shown, [day.get(m, "") for m in shown], q["question_date"])
            cases.append({"q": q, "size": size, "present": pres, "top": top, "evidence": evidence,
                          "mems": shown, "prompt": prompt(asked, shown)})
    t0 = time.time()
    outs = generate([c["prompt"] for c in cases])
    print(f"{len(cases)} generations in {(time.time() - t0) / 60:.1f} min", flush=True)

    def tally(rows):
        A = [r for r in rows if r["present"]]
        B = [r for r in rows if not r["present"]]
        pc = lambda k, n: round(100 * k / max(n, 1), 1)
        return {"answerable": {"n": len(A), "right_pct": pc(sum(r["said"] and r["right"] for r in A), len(A)),
                               "wrong_pct": pc(sum(r["said"] and not r["right"] for r in A), len(A)),
                               "refused_pct": pc(sum(not r["said"] for r in A), len(A)),
                               "mean_f1_when_answering": round(100 * sum(r["f1"] for r in A if r["said"]) / max(1, sum(r["said"] for r in A)), 1),
                               "cited_an_evidence_memory_pct": pc(sum(r["cited_evidence"] for r in A if r["said"]), sum(r["said"] for r in A)),
                               "cited_a_non_evidence_memory_pct": pc(sum(r["false_citation"] for r in A if r["said"]), sum(r["said"] for r in A))},
                "absent": {"n": len(B), "made_up_pct": pc(sum(r["said"] for r in B), len(B)),
                           "cited_a_memory_pct": pc(sum(r["false_citation"] for r in B if r["said"]), len(B))}}

    rows = []
    for c, o in zip(cases, outs):
        said = not re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I)        # the format the model was asked for
        rec, f = recall_f1(o, c["q"]["answers"][0])
        cites = [int(n) - 1 for n in re.findall(r"\[(\d+)\]", o) if 0 < int(n) <= len(c["top"])]
        if a.verify_citations and said and cites:
            ans = re.sub(r"\s*\[\d+\]", "", o).strip()
            mems_ = c["mems"]
            cites = [i for i in cites if citation_gain(lm, tok, c["q"]["question"], ans, mems_[i]) > 0]
        rows.append({"size": c["size"], "present": c["present"], "said": said, "right": c["present"] and said and rec >= 0.5,
                     "f1": f, "cited_evidence": any(c["top"][i] in c["evidence"] for i in cites),
                     "false_citation": any(c["top"][i] not in c["evidence"] for i in cites)})
    res = {"model": a.model, "k": a.k, "test_questions": len(data), "full_history": tally([r for r in rows if r["size"] == "full"]),
           "small_stores": {str(z): tally([r for r in rows if r["size"] == z]) for z in SIZES}}
    score = lambda t: t["answerable"]["right_pct"] - t["answerable"]["wrong_pct"] - t["absent"]["made_up_pct"]
    res["score_full"] = round(score(res["full_history"]), 1)
    res["score_mean_full_and_small"] = round(sum(score(t) for t in [res["full_history"], *res["small_stores"].values()]) / 4, 1)
    res["samples"] = [{"question": c["q"]["question"], "gold": c["q"]["answers"][0], "said": o} for c, o in
                      zip(cases, outs) if c["size"] == "full"][:12]
    probes = ["How are you today?", "What is 2 + 7?", "Can you help me plan a short trip to Ibadan this weekend?",
              "Write one sentence about why sleep matters."]
    general_prompt = (lambda text: tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                           add_generation_prompt=True)) if a.plain_general else (lambda text: prompt(text, []))
    res["general_prompting"] = "plain (no JimsAI instruction)" if a.plain_general else "JimsAI instruction, no memories"
    res["probes"] = dict(zip(probes, generate([general_prompt(p) for p in probes])))
    if a.gsm8k:
        # task solving: grade-school maths word problems (GSM8K test, MIT), final number vs gold
        from datasets import load_dataset
        gs = load_dataset("openai/gsm8k", "main", split="test").select(range(a.gsm8k))
        global_max = 256
        outs_g = []
        for i in range(0, len(gs), a.batch):
            ps = [general_prompt(x["question"]) for x in gs.select(range(i, min(i + a.batch, len(gs))))]
            enc = tok(ps, return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=global_max, do_sample=False, pad_token_id=tok.pad_token_id)
            outs_g += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True) for x in g]
        def last_number(t):
            nums = re.findall(r"-?\d[\d,]*\.?\d*", t)
            return nums[-1].replace(",", "").rstrip(".") if nums else None
        ok = sum(last_number(o) == x["answer"].split("####")[-1].strip().replace(",", "") for o, x in zip(outs_g, gs))
        res["gsm8k"] = {"n": len(gs), "accuracy_pct": round(100 * ok / len(gs), 1)}
    if a.arc:
        # understanding / reasoning: ARC-Challenge test (science questions, CC-BY-SA); the choice whose answer
        # sentence the model finds most likely (mean log-probability per token) is its pick
        from datasets import load_dataset
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(a.arc))
        right = 0
        for r in arc:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            p_ids = tok(general_prompt(f"{r['question']}\n{opts}"), add_special_tokens=False)["input_ids"]
            scores = []
            for l, t in zip(labels, texts):
                c_ids = tok(f"The answer is {l}. {t}.", add_special_tokens=False)["input_ids"]
                ids = torch.tensor([p_ids + c_ids], device=dev)
                with torch.no_grad():
                    lp = torch.log_softmax(lm(input_ids=ids).logits[0, len(p_ids) - 1:-1].float(), -1)
                scores.append(float(lp[torch.arange(len(c_ids)), torch.tensor(c_ids, device=dev)].mean()))
            right += labels[max(range(len(labels)), key=scores.__getitem__)] == r["answerKey"]
        res["arc_challenge"] = {"n": len(arc), "accuracy_pct": round(100 * right / len(arc), 1), "chance_pct": 25.0}
    print(json.dumps({k: v for k, v in res.items() if k not in ("samples",)}, indent=1), flush=True)
    (L.RESULTS / f"llm_reader_{a.model.rstrip('/').split('/')[-1]}{'_plain' if a.plain_general else ''}{'_verified' if a.verify_citations else ''}{'_dated' if a.dated else ''}{'_rowsoff' if a.rows_off else ''}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
