"""rows_llm.py — Phase 2: can a pretrained model learn a person INTO per-person rows, live, without
damage, and forget exactly? The claim LLMs do not have; this run is its test, with a kill rule.

Model    a frozen pretrained LM (SmolLM2-360M-Instruct) + one memory-row layer after decoder layer L:
         product keys (two frozen random sets of n sub-keys -> n*n rows), each token fires its top-k rows
         and adds their weighted values to the residual stream. Values start at ZERO, so with no personal
         rows the model is bit-for-bit the base model. A person's rows = the sum of one delta per memory,
         each learned against the base alone, so deleting a memory = summing the others again: the result
         is exactly the model that never saw it.
Learning (per memory = one session of what the user said)
         raw     the user's own words, language-model loss
         notes   the model family's writer (SmolLM2-1.7B-Instruct) first writes questions the user might ask
                 later with short answers, from that text only ("study notes"); the rows learn to answer them.
                 Our small brain could not store a one-shot fact from raw sentences (toronto rank 2,822 -> 19
                 after 50 repeats, 2026-10-12); knowledge-injection work finds varied restatements are what
                 make a stored fact extractable later.
         rows    optional: only rows this memory fires far more than everyday text does (tf-idf of accesses,
                 as in sparse memory finetuning, Lin et al. 2025)
Questions LongMemEval oracle (only the sessions holding the answer), question types where the USER told the
         fact: single-session-user, multi-session, knowledge-update; abstention variants measure made-up.
         Settings (layer, learning rate) chosen on the TRAIN half; all numbers reported are the TEST half.
Arms     none (no rows, no lookup) | rows_raw | rows_notes | lookup (top-5 of the user's turns in the
         prompt, the shipped product's way) | rows_notes+lookup | lora_notes (per-person LoRA on the same notes)
Pass     rows_notes beats none clearly (learns you, no retrieval); rows_notes+lookup beats lookup (adds to
         what the product does); ARC / general perplexity unchanged with a person's rows active while LoRA
         moves them; deleting a memory gives logits identical to never learning it.
Kill     rows_notes+lookup not above lookup -> the in-model claim is dropped at this size, reported as is.
Saves results/rows_llm.json.
Run (Kaggle GPU, internet on): rows_llm.py [--layers 12,20,28 --lrs 3e-3,1e-2,3e-2 --train-n 40]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from lme import FILES, URL, split_of
from conv_pointer import fetch

HERE = Path(__file__).parent
TYPES = ("single-session-user", "multi-session", "knowledge-update")
SYS = ("You are a personal assistant who remembers what the user told you in earlier conversations. Answer the "
       "user's question about their own life in a few words. If you do not know, reply exactly: I don't know.")
NOTE_ASK = ("Below is what a user said to their assistant in one conversation. List only facts the user stated "
            "about THEMSELVES (their life, people, things they own, did, plan or like), not advice or general "
            "knowledge. For each fact write the question the user could ask later, in their own voice (I / my), and "
            "the short answer taken from their words.\n\nExample\nText: I just got back from Lisbon with my sister "
            "Ana. Can you suggest a good camera bag? My old one broke after 3 years.\nQ: Where did I just travel?\n"
            "A: Lisbon\nQ: Who did I travel to Lisbon with?\nA: My sister Ana\nQ: How long did my old camera bag "
            "last?\nA: 3 years\n\nText: {text}\nWrite up to {n} such questions and answers.")


# ── data ────────────────────────────────────────────────────────────────────────────────────────
def norm(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def recall(pred: str, gold: str) -> float:
    p, g = norm(pred), norm(gold)
    return sum((Counter(p) & Counter(g)).values()) / max(len(g), 1)


def questions() -> list[dict]:
    path = fetch(URL.format(FILES["oracle"]), HERE / "data" / "longmemeval" / FILES["oracle"])
    out = []
    for x in json.loads(path.read_text(encoding="utf-8")):
        if x["question_type"] not in TYPES:
            continue
        sessions = [" ".join(t["content"] for t in s if t["role"] == "user") for s in x["haystack_sessions"]]
        sessions = [" ".join(s.split()[:600]) for s in sessions if s.strip()]
        out.append({"id": x["question_id"], "split": split_of(x["question_id"]), "type": x["question_type"],
                    "abstention": x["question_id"].endswith("_abs"), "question": x["question"],
                    "answer": str(x["answer"]), "sessions": sessions})
    return out


# ── the memory-row layer ────────────────────────────────────────────────────────────────────────
class MemoryRows(torch.nn.Module):
    def __init__(self, d: int, n_sub: int = 256, dk: int = 64, topk: int = 16, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("Wq", torch.randn(d, 2 * dk, generator=g) / math.sqrt(d))
        self.register_buffer("K1", F.normalize(torch.randn(n_sub, dk, generator=g), dim=-1))
        self.register_buffer("K2", F.normalize(torch.randn(n_sub, dk, generator=g), dim=-1))
        self.n_sub, self.topk = n_sub, topk
        self.values = torch.nn.Parameter(torch.zeros(n_sub * n_sub, d))
        self.mask = None                      # rows allowed to learn (None = every fired row)
        self.count = None                     # access counting for tf-idf

    def rows(self, h: torch.Tensor):
        x = F.layer_norm(h.float(), h.shape[-1:])
        q1, q2 = (x @ self.Wq).chunk(2, -1)
        t1, i1 = (q1 @ self.K1.T).topk(self.topk, -1)
        t2, i2 = (q2 @ self.K2.T).topk(self.topk, -1)
        s = (t1[..., :, None] + t2[..., None, :]).flatten(-2)
        idx = (i1[..., :, None] * self.n_sub + i2[..., None, :]).flatten(-2)
        top, j = s.topk(self.topk, -1)
        return idx.gather(-1, j), torch.softmax(top, -1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        r, w = self.rows(h)
        self.last = (r, w)                       # rows fired per token and their weights (one-shot write rule)
        if self.count is not None:
            self.count.index_add_(0, r.flatten(), torch.ones(r.numel(), device=r.device))
        v = self.values[r]
        if self.mask is not None:
            v = torch.where(self.mask[r][..., None], v, v.detach())
        return h + (w[..., None] * v).sum(-2).to(h.dtype)


def attach(model, layer: int, mem: MemoryRows):
    def hook(_m, _inp, out):
        if isinstance(out, tuple):
            return (mem(out[0]),) + tuple(out[1:])
        return mem(out)
    return model.model.layers[layer].register_forward_hook(hook)


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────
def chat_ids(tok, user: str, answer: str | None = None, system: str = SYS):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    if answer is None:
        return pi, []
    ai = tok(answer + tok.eos_token, add_special_tokens=False)["input_ids"]
    return pi, ai


def examples(tok, texts: list[tuple[str, str | None]]):
    """[(input ids, labels)]: notes (question, answer) -> loss on the answer; raw (text, None) -> loss on the text."""
    out = []
    for u, a in texts:
        if a is None:
            ids = tok(u, add_special_tokens=False)["input_ids"][:384]
            out.append((ids, ids))
        else:
            pi, ai = chat_ids(tok, u, a)
            out.append((pi + ai, [-100] * len(pi) + ai))
    return out


def batch_loss(model, exs, dev):
    n = max(len(i) for i, _ in exs)
    ids = torch.tensor([i + [0] * (n - len(i)) for i, _ in exs], device=dev)
    lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in exs], device=dev)
    att = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in exs], device=dev)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)


LEARN_LOG: list = []                      # (loss before, loss after, rows changed, delta size) per memory


def learn_delta(model, mem, exs, lr, steps, dev, allowed=None):
    """One memory's delta against the base alone (all other personal rows off)."""
    with torch.no_grad():
        mem.values.zero_()
    mem.mask = allowed
    opt = torch.optim.Adam([mem.values], lr=lr)
    first = last = float("nan")
    for i in range(steps):
        opt.zero_grad()
        loss = batch_loss(model, exs, dev)
        first = float(loss) if i == 0 else first
        last = float(loss)
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
    mem.mask = None
    with torch.no_grad():
        nz = mem.values.abs().sum(-1).nonzero().flatten()
        LEARN_LOG.append((round(first, 3), round(last, 3), int(nz.numel()), round(float(mem.values[nz].norm()), 2)))
        return nz.cpu(), mem.values[nz].detach().cpu().clone()


def set_rows(mem, deltas):
    with torch.no_grad():
        mem.values.zero_()
        for rows, vals in deltas:                          # summed in memory order, always the same way
            mem.values.index_add_(0, rows.to(mem.values.device), vals.to(mem.values.device))


def generate(model, tok, users: list[str], dev, max_new=40) -> list[str]:
    outs = []
    for u in users:
        pi, _ = chat_ids(tok, u)
        with torch.no_grad():
            g = model.generate(input_ids=torch.tensor([pi], device=dev), max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(g[0][len(pi):], skip_special_tokens=True).strip())
    return outs


def lookup_prompt(q, k=5):
    from memory_index import MemoryIndex
    turns = [p for s in q["sessions"] for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]
    idx = MemoryIndex(None)
    for t in turns:
        idx.add(t)
    top = [turns[j] for _, j in idx.rank(q["question"])[:k]]
    listed = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(top))
    return f"What I told you before:\n{listed}\n\nQuestion: {q['question']}"


def tally(rows):
    A = [r for r in rows if not r["abstention"]]
    B = [r for r in rows if r["abstention"]]
    pc = lambda a, b: round(100 * a / max(b, 1), 1)
    right = pc(sum(r["said"] and r["right"] for r in A), len(A))
    wrong = pc(sum(r["said"] and not r["right"] for r in A), len(A))
    made = pc(sum(r["said"] for r in B), len(B))
    lp = [r["gold_logp"] for r in A if r.get("gold_logp") is not None]
    return {"answerable": len(A), "right_pct": right, "wrong_pct": wrong, "absent": len(B), "made_up_pct": made,
            "score": round(right - wrong - made, 1), "gold_logp": round(sum(lp) / len(lp), 3) if lp else None}


def gold_logp(model, tok, user: str, answer: str, dev) -> float:
    """Mean log-probability per token of the true answer after the question: rises when the fact is stored,
    even before it is strong enough to change the generated text (knowledge-injection measure)."""
    pi, ai = chat_ids(tok, user, answer)
    ai = ai[:-1]                                           # without the end token
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([pi + ai], device=dev)).logits[0, len(pi) - 1:-1].float(), -1)
    return float(lp[torch.arange(len(ai)), torch.tensor(ai, device=dev)].mean())


def judged(q, out):
    said = not re.match(r"\s*i\s*don'?t\s*know", out, flags=re.I)
    return {"abstention": q["abstention"], "said": said, "right": (not q["abstention"]) and said and recall(out, q["answer"]) >= 0.5,
            "out": out[:200]}


# ── main ────────────────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--writer", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--layers", default="12,20,28")
    ap.add_argument("--lrs", default="1e-2,3e-2,1e-1")       # 3e-3 moved the loss only 1.9 -> 1.6 in 40 steps (debug run)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--notes", type=int, default=10)
    ap.add_argument("--top-rows", type=int, default=0, help="learn only this many rows per memory by tf-idf (0 = all fired)")
    ap.add_argument("--train-n", type=int, default=40)
    ap.add_argument("--test-n", type=int, default=0, help="0 = every test question")
    ap.add_argument("--lora-n", type=int, default=60)
    ap.add_argument("--damage-n", type=int, default=5)
    ap.add_argument("--debug", action="store_true", help="a few questions: writer output, losses, rows changed, answers")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    rng = random.Random(5)
    qs = questions()
    train = [q for q in qs if q["split"] == "train"]
    test = [q for q in qs if q["split"] == "test"]
    rng.shuffle(train)
    rng.shuffle(test)
    train = train[:a.train_n]
    test = test[:a.test_n] if a.test_n else test
    if a.debug:
        train, test = train[:2], test[:6]
    print(f"questions: train {len(train)} (for settings) | test {len(test)} ({sum(q['abstention'] for q in test)} never told)", flush=True)

    # study notes, written once per session by the writer model
    t0 = time.time()
    wtok = AutoTokenizer.from_pretrained(a.writer)
    wtok.padding_side = "left"
    writer = AutoModelForCausalLM.from_pretrained(a.writer, torch_dtype=torch.float16).to(dev).eval()
    sessions = list(dict.fromkeys(s for q in train + test for s in q["sessions"]))
    notes: dict[str, list[tuple[str, str]]] = {}
    for i in range(0, len(sessions), 16):
        part = sessions[i:i + 16]
        ps = [wtok.apply_chat_template([{"role": "user", "content": NOTE_ASK.format(text=s, n=a.notes)}], tokenize=False,
                                       add_generation_prompt=True) for s in part]
        enc = wtok(ps, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            g = writer.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=wtok.eos_token_id)
        for s, x in zip(part, g):
            txt = wtok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            if a.debug and i == 0:
                print("WRITER RAW:", repr(txt[:600]), flush=True)
            pairs = [(qq.strip(), aa.strip()) for qq, aa in re.findall(r"Q:\s*(.+?)\s*\n\s*A:\s*(.+)", txt)]
            # grounded: a note is kept only if its answer comes from the user's own words (the writer cannot add facts)
            notes[s] = [(qq, aa) for qq, aa in pairs if recall(s, aa) >= 0.6][: a.notes]
    del writer
    torch.cuda.empty_cache()
    n_notes = [len(v) for v in notes.values()] or [0]
    print(f"notes: {len(sessions)} sessions, {sum(n_notes)} question/answer notes ({min(n_notes)}-{max(n_notes)} per session), "
          f"{time.time() - t0:.0f}s", flush=True)
    for sample in list(notes.items())[:3]:
        print("  sample:", sample[0][:160], "->", sample[1][:4], flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d = model.config.hidden_size
    mem = MemoryRows(d).to(dev)

    # background access counts (everyday text) for tf-idf row choice
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t.split()) > 30][:200]
    bg = None
    if a.top_rows:
        mem.count = torch.zeros(mem.values.shape[0], device=dev)
        h = attach(model, int(a.layers.split(",")[0]), mem)
        with torch.no_grad():
            for t in wiki[:100]:
                model(input_ids=torch.tensor([tok(t)["input_ids"][:256]], device=dev))
        h.remove()
        bg, mem.count = mem.count.clone(), None

    def allowed_rows(model, exs):
        if not a.top_rows:
            return None
        mem.count = torch.zeros(mem.values.shape[0], device=dev)
        with torch.no_grad():
            batch_loss(model, exs, dev)
        tf = mem.count
        mem.count = None
        score = tf * torch.log((bg.sum() + 1) / (bg + 1))
        m = torch.zeros_like(tf, dtype=torch.bool)
        m[score.topk(a.top_rows).indices] = True
        return m

    def person_deltas(q, layer_lr, kind):
        deltas = []
        for s in q["sessions"]:
            texts = notes.get(s, []) if kind == "notes" else [(s, None)]
            if not texts:
                continue
            exs = examples(tok, texts)
            deltas.append(learn_delta(model, mem, exs, layer_lr, a.steps, dev, allowed_rows(model, exs)))
        return deltas

    def run_arm(qset, layer, lr, kind, with_lookup=False):
        h = attach(model, layer, mem)
        rows = []
        for q in qset:
            set_rows(mem, person_deltas(q, lr, kind) if kind else [])
            u = lookup_prompt(q) if with_lookup else q["question"]
            rows.append(judged(q, generate(model, tok, [u], dev)[0]) | {"type": q["type"],
                        "gold_logp": None if q["abstention"] else gold_logp(model, tok, u, q["answer"], dev)})
        set_rows(mem, [])
        h.remove()
        return rows

    # settings on TRAIN: layer x learning rate, notes arm
    if a.debug:
        layer, lr = int(a.layers.split(",")[0]), float(a.lrs.split(",")[0])
        for kind in ("raw", "notes"):
            LEARN_LOG.clear()
            rows = run_arm(test, layer, lr, kind)
            print(f"DEBUG {kind}: {tally(rows)} learning (loss before, after, rows, size) {LEARN_LOG}", flush=True)
            for q, r in zip(test, rows):
                print(f"  {q['question'][:70]!r} gold {q['answer'][:40]!r} -> {r['out'][:100]!r}", flush=True)
        rows = run_arm(test, layer, lr, None)
        print("DEBUG none:", tally(rows), flush=True)
        for q, r in zip(test, rows):
            print(f"  NONE {q['question'][:70]!r} -> {r['out'][:100]!r}", flush=True)
        return 0
    res = {"model": a.model, "writer": a.writer, "steps": a.steps, "top_rows": a.top_rows, "rows_per_layer": mem.values.shape[0],
           "train_n": len(train), "test_n": len(test), "sweep": {}}
    best, best_s = None, (-1e9, -1e9)
    for layer in map(int, a.layers.split(",")):
        for lr in map(float, a.lrs.split(",")):
            t = tally(run_arm(train, layer, lr, "notes"))
            res["sweep"][f"layer{layer}_lr{lr}"] = t
            print(f"train layer {layer} lr {lr}: {t}", flush=True)
            if (t["score"], t["gold_logp"] or -1e9) > best_s:      # right - wrong - made up, then the true answer's likelihood
                best, best_s = (layer, lr), (t["score"], t["gold_logp"] or -1e9)
    layer, lr = best
    res["picked"] = {"layer": layer, "lr": lr}
    print("picked", res["picked"], flush=True)

    # TEST arms
    arms = {}
    arms["none"] = run_arm(test, layer, lr, None)
    arms["rows_raw"] = run_arm(test, layer, lr, "raw")
    arms["rows_notes"] = run_arm(test, layer, lr, "notes")
    arms["lookup"] = run_arm(test, layer, lr, None, with_lookup=True)
    arms["rows_notes+lookup"] = run_arm(test, layer, lr, "notes", with_lookup=True)
    for k, v in arms.items():
        print(f"TEST {k:20s} {tally(v)}", flush=True)

    # exact forgetting: delete one memory -> identical logits to never having learned it
    h = attach(model, layer, mem)
    q2 = next((q for q in test if len(q["sessions"]) >= 2 and all(notes.get(s) for s in q["sessions"][:2])), None)
    forget = None
    if q2:
        d_all = person_deltas({"sessions": q2["sessions"][:2]}, lr, "notes")
        probe = torch.tensor([chat_ids(tok, q2["question"])[0]], device=dev)
        with torch.no_grad():
            set_rows(mem, d_all)
            both = model(input_ids=probe).logits.float()
            set_rows(mem, d_all[:1])                    # memory 2 deleted
            after = model(input_ids=probe).logits.float()
            only1 = person_deltas({"sessions": q2["sessions"][:1]}, lr, "notes")   # relearned from scratch without it
            set_rows(mem, only1)
            never = model(input_ids=probe).logits.float()
            set_rows(mem, [])
            base = model(input_ids=probe).logits.float()
        forget = {"max_abs_diff_deleted_vs_never_learned": float((after - never).abs().max()),
                  "memory2_changed_logits_by": float((both - after).abs().max()),
                  "empty_rows_vs_base_model_diff": None}
    h.remove()
    with torch.no_grad():
        plain = model(input_ids=probe).logits.float() if q2 else None
    if forget:
        forget["empty_rows_vs_base_model_diff"] = float((base - plain).abs().max())
    res["forgetting"] = forget
    print("forgetting", forget, flush=True)

    # damage: everyday perplexity + ARC with a person's rows active, vs per-person LoRA on the same notes
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(100))

    def general(m):
        nll, n = 0.0, 0
        with torch.no_grad():
            for t in wiki[100:200]:
                ids = torch.tensor([tok(t)["input_ids"][:256]], device=dev)
                out = m(input_ids=ids, labels=ids)
                nll += float(out.loss) * (ids.shape[1] - 1)
                n += ids.shape[1] - 1
            right = 0
            for r in arc:
                labels, texts = r["choices"]["label"], r["choices"]["text"]
                opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                pi, _ = chat_ids(tok, f"{r['question']}\n{opts}", system="You are a helpful assistant.")
                sc = []
                for l, t in zip(labels, texts):
                    ci = tok(f"The answer is {l}. {t}.", add_special_tokens=False)["input_ids"]
                    lp = torch.log_softmax(m(input_ids=torch.tensor([pi + ci], device=dev)).logits[0, len(pi) - 1:-1].float(), -1)
                    sc.append(float(lp[torch.arange(len(ci)), torch.tensor(ci, device=dev)].mean()))
                right += labels[max(range(len(labels)), key=sc.__getitem__)] == r["answerKey"]
        return {"wiki_ppl": round(math.exp(nll / n), 2), "arc_pct": float(right)}

    dmg = {"base": general(model), "rows": [], "lora": []}
    h = attach(model, layer, mem)
    for q in test[:a.damage_n]:
        set_rows(mem, person_deltas(q, lr, "notes"))
        dmg["rows"].append(general(model))
    set_rows(mem, [])
    h.remove()

    # per-person LoRA baseline (same notes, same steps); learning rate picked on train like the rows
    from peft import LoraConfig, get_peft_model
    lora_rows = {}

    def lora_person(q, llr):
        pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
        exs = examples(tok, [n for s in q["sessions"] for n in notes.get(s, [])])
        if exs:
            opt = torch.optim.Adam([p for p in pm.parameters() if p.requires_grad], lr=llr)
            for _ in range(a.steps):
                opt.zero_grad()
                loss = batch_loss(pm, exs, dev)
                loss.backward()
                opt.step()
        return pm

    best_l, best_ls = None, -1e9
    for llr in (3e-4, 1e-3, 3e-3):
        rows = []
        for q in train:
            pm = lora_person(q, llr)
            rows.append(judged(q, generate(pm, tok, [q["question"]], dev)[0]))
            model = pm.unload()
        t = tally(rows)
        res["sweep"][f"lora_lr{llr}"] = t
        print(f"train lora lr {llr}: {t}", flush=True)
        if t["score"] > best_ls:
            best_l, best_ls = llr, t["score"]
    for q in test[:a.lora_n]:
        pm = lora_person(q, best_l)
        lora_rows[q["id"]] = judged(q, generate(pm, tok, [q["question"]], dev)[0])
        if len(dmg["lora"]) < a.damage_n:
            dmg["lora"].append(general(pm))
        model = pm.unload()
    arms["lora_notes"] = list(lora_rows.values())
    res["lora_lr"] = best_l
    ids_l = set(lora_rows)
    res["test"] = {k: tally(v) for k, v in arms.items()}
    res["test_same_questions_as_lora"] = {k: tally([r for q, r in zip(test, v) if q["id"] in ids_l]) for k, v in arms.items()
                                          if k != "lora_notes"} | {"lora_notes": tally(arms["lora_notes"])}
    res["test_by_type"] = {k: {t: tally([r for r in v if r.get("type") == t]) for t in TYPES} for k, v in arms.items() if k != "lora_notes"}
    res["damage"] = dmg
    res["samples"] = {k: [{"q": q["question"], "gold": q["answer"], "out": r["out"]} for q, r in list(zip(test, v))[:12]]
                      for k, v in arms.items() if k != "lora_notes"}
    print(json.dumps({k: res[k] for k in ("picked", "test", "test_same_questions_as_lora", "forgetting", "damage")}, indent=1), flush=True)
    out = HERE / "results" / "rows_llm.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if Path("/kaggle/working").exists():
        Path("/kaggle/working/rows_llm.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
