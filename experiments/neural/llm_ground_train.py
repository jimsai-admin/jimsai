"""llm_ground_train.py — Phase 1: teach the pretrained reader to answer ONLY from memories, cite them,
or say "I don't know".

Phase 0 (llm_reader.py): SmolLM2-360M-Instruct reading JimsAI's memories was right 25.9% on
LongMemEval full histories (from-scratch MLM: 9.3%) but made up an answer to 84.6% of facts never
told, answered from general knowledge, and rarely refused. A prompt does not make it grounded;
training does. Examples are built with the SAME retrieval the product uses (JimsAI's word-vote
finder, top --k memories), so the model learns from the situations it will meet:
  answer in a retrieved memory   target "<gold answer> [n]"   (n = that memory's number)
  answer not retrieved / absent  target "I don't know."       (absent fact, removed evidence, or
                                                                the finder missed it)
  data   LongMemEval TRAIN half (full histories + stores of 3/10/30), LoCoMo conversations 0-1,
         SQuAD v2 train (paragraph pieces + other paragraphs; unanswerable -> "I don't know.")
  train  full fine-tune, loss on the target only, fp16 with loss scaling, --epochs
  general  Phase 1 alone made it refuse everything ("What is 2 + 7?" -> "I don't know"): it learned
         "always memory mode". So everyday instruction data from the base model's own family is mixed
         in (smoltalk: everyday conversations, MetaMathQA, OpenHermes; Apache-2.0), half of it shown
         with unrelated memories, so it learns that personal facts need evidence and general tasks do not.
  adapters  --adapters N: the base brain stays FROZEN (its own weights are never changed, so what it
         knew is still there and recoverable); only small added low-rank adapters (LoRA, rank N) learn.
         Phase 1's full fine-tune overwrote shared weights and forgot arithmetic; new learning in new
         parts is MLM's principle (personal rows already work this way). The merged model is saved
         for testing, and the adapter alone next to it.
Saves the model (Hugging Face format) to --out; llm_reader.py evaluates it on the TEST questions.
Run (Kaggle GPU, internet on): llm_ground_train.py --out /kaggle/working/jimsai-360m-ground
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import random
import re
import time

import pyarrow.parquet as pq
import torch

import live_train as L
import real_qa
from answer_pointer import find_squad_train
from conv_pointer import LOCOMO_URL, fetch
from lme import dated, load
from llm_reader import SYSTEM
from memory_index import MemoryIndex, background_df

SIZES = (3, 10, 30)
# share of general / reasoning examples shown WITH unrelated personal memories: JimsAI-1.7B refused
# "What is 2 + 7?" when the owner's memories (ages, names) were in view (product check, 2026-10-16)
MEM_SHARE = 0.5
IDK = "I don't know."


JOINS = (" ", " and ", ", also ")       # how two questions run together in one message (data, varied)


def renumber(target: str, old: list[str], new: list[str]) -> str:
    """Rewrite [n] citations of a target written against `old` memories to their position in `new`."""
    def fix(m):
        n = int(m.group(1))
        # only real citations move; "[1]" inside an everyday answer's own text is left as written
        return f"[{new.index(old[n - 1]) + 1}]" if 0 < n <= len(old) else m.group(0)
    return re.sub(r"\[(\d+)\]", fix, target)


def compound(a: tuple, b: tuple, rng) -> tuple:
    """Two questions in one message, answered in one reply, each part citing its own memories."""
    (q1, m1, t1), (q2, m2, t2) = a, b
    mems = m1 + [m for m in m2 if m not in m1]
    t2 = renumber(t2, m2, mems)
    target = IDK if (t1 == IDK and t2 == IDK) else f"{t1} {t2}"
    return (q1.rstrip() + rng.choice(JOINS) + q2[:1].lower() + q2[1:], mems, target)


def build(bg, k: int, rng, n_squad: int, sentences: dict | None = None, cite_all: bool = False,
          n_compound: int = 0) -> list[tuple[str, list[str], str]]:
    """[(question, retrieved memories, target)]; sentences: second-person replies for questions about
    the user (perspective_data.py), used in place of the bare answer when available.
    cite_all: cite every retrieved memory that holds the answer (an answer can need several memories:
    "What is my full name?" needs the name and the middle name). n_compound: also build messages
    holding two questions about the same conversation (LoCoMo), answered together."""
    out = []
    sentences = sentences or {}
    groups: dict = {}

    def add(question, store, evidence: set, answer: str | None, group=None):
        idx = MemoryIndex(None, bg)
        for m in store:
            idx.add(m)
        top = [j for _, j in idx.rank(question)[:k]]
        hits = [n for n, j in enumerate(top) if j in evidence]
        if not cite_all:
            hits = hits[:1]
        said = sentences.get(f"{question}\t{answer}", answer) if answer else answer
        target = (f"{said} " + "".join(f"[{h + 1}]" for h in hits)) if (answer and hits) else IDK
        ex = (question, [store[j] for j in top], target)
        out.append(ex)
        if group is not None:
            groups.setdefault(group, []).append(ex)

    for q in load("s"):
        if q["split"] != "train":
            continue
        ans = None if q["abstention"] else q["answers"][0]
        add(q["question"], q["memories"], set(q["evidence"]), ans)
        ev = [i for i in q["evidence"] if i < len(q["memories"])]
        rest = [i for i in range(len(q["memories"])) if i not in set(ev)]
        for z in SIZES:
            others = rng.sample(rest, min(z, len(rest)))
            if ans and ev and z > len(ev):
                add(q["question"], [q["memories"][i] for i in ev + others[:z - len(ev)]], set(range(len(ev))), ans)
            add(q["question"], [q["memories"][i] for i in others], set(), None)
    for ci, conv in enumerate(json.loads(fetch(LOCOMO_URL, L.HERE / "data" / "locomo" / "locomo10.json").read_text(encoding="utf-8"))):
        if ci >= 2:
            break                                                    # conversations 2-9 are test
        c = conv["conversation"]
        turns = [t for kk in sorted((kk for kk in c if kk.startswith("session_") and not kk.endswith("date_time")),
                                     key=lambda kk: int(kk.split("_")[1])) for t in c[kk]]
        mems, dia = [f"{t['speaker']}: {t['text']}" for t in turns], [t["dia_id"] for t in turns]
        for q in conv["qa"]:
            if q.get("category") not in (1, 2, 4, 5):
                continue
            ev = {dia.index(e) for e in (q.get("evidence") or []) if e in dia}
            add(q["question"], mems, ev, None if q["category"] == 5 else str(q["answer"]), group=ci)
    rows = [r for r in pq.read_table(find_squad_train(), columns=["question", "context", "answers"]).to_pylist()]
    rng.shuffle(rows)
    ctxs = [r["context"] for r in rows[:20000]]
    for r in rows[:n_squad]:
        pieces = real_qa.chunks(r["context"], 80)
        others = [p for c in rng.sample(ctxs, 3) for p in real_qa.chunks(c, 80) if c != r["context"]][:8]
        store = pieces + others
        a = r["answers"]["text"][0] if r["answers"]["text"] else None
        ev = {i for i, p in enumerate(pieces) if a and a.lower() in p.lower()}
        add(r["question"], store, ev, a)
    for _ in range(n_compound):                                       # two questions about the same conversation
        g = rng.choice(list(groups)) if groups else None
        if g is not None and len(groups[g]) > 1:
            out.append(compound(*rng.sample(groups[g], 2), rng))
    rng.shuffle(out)
    return out


def multihop_examples(n: int, bg, k: int, rng, cite_all: bool) -> list[tuple[str, list[str], str]]:
    """HotpotQA distractor train: every sentence of the ten paragraphs is a memory ("Title: sentence");
    the answer needs the supporting sentences from two paragraphs, so the target cites every one retrieved."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train").shuffle(seed=3).select(range(n))
    out = []
    for r in ds:
        mems, ev = [], set()
        support = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            for i, sent in enumerate(sents):
                if (title, i) in support:
                    ev.add(len(mems))
                mems.append(f"{title}: {sent.strip()}")
        idx = MemoryIndex(None, bg)
        for m in mems:
            idx.add(m)
        top = [j for _, j in idx.rank(r["question"])[:k]]
        hits = [n_ for n_, j in enumerate(top) if j in ev]
        if not cite_all:
            hits = hits[:1]
        # the answer is given only when every supporting sentence was found; otherwise it cannot be backed
        target = (f"{r['answer']} " + "".join(f"[{h + 1}]" for h in hits)) if ev <= {top[h] for h in hits} else IDK
        out.append((r["question"], [mems[j] for j in top], target))
    return out


def dated_examples(n: int, rng, cite_all: bool) -> list[tuple[str, list[str], str]]:
    """LongMemEval TRAIN questions whose answer depends on time or on several sessions (knowledge-update: the
    newer value is the answer; temporal-reasoning; multi-session), shown with the memories' dates: the turns
    holding the answer + other turns of the same history, 5 in all; without the answer's turns -> I don't know."""
    out = []
    qs = [q for q in load("s") if q["split"] == "train" and q["type"] in ("knowledge-update", "temporal-reasoning", "multi-session")
          and q["evidence"]]
    while len(out) < n and qs:
        q = rng.choice(qs)
        ev = list(dict.fromkeys(q["evidence"]))[:4]
        rest = [i for i in range(len(q["memories"])) if i not in set(q["evidence"])]
        if q["abstention"] or rng.random() < 0.2:                        # the facts are not in view
            view = rng.sample(rest, min(5, len(rest)))
            target = IDK
        else:
            view = ev + rng.sample(rest, max(0, 5 - len(ev)))
            rng.shuffle(view)
            hits = [k + 1 for k, i in enumerate(view) if i in set(ev)]
            target = f"{q['answers'][0]} " + "".join(f"[{h}]" for h in (hits if cite_all else hits[:1]))
        question, mems = dated(q["question"], [q["memories"][i] for i in view], [q["dates"][i] for i in view], q["question_date"])
        out.append((question, mems, target))
    return out


def terse_examples(n: int, rng, pool: list[str]) -> list[tuple[str, list[str], str]]:
    """Short sums as people type them ("2 + 6 =?" got "I don't know" in the owner's app): the calculator steps
    GSM8K train's own solutions contain ("<<48/2=24>>"), asked bare, with or without personal memories in view."""
    from datasets import load_dataset
    out = []
    for r in load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=21):
        for expr, val in re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"]):
            e = expr.strip()
            ask = rng.choice([f"{e}=?", f"{e} =?", f"{e} = ?", f"{e}", f"what is {e}"])
            out.append((ask, rng.sample(pool, 5) if rng.random() < MEM_SHARE else [], f"{e} = {val.strip()}"))
            break
        if len(out) >= n:
            break
    return out


def date_all(examples, rng):
    """Every example in the product's dated form, not only the time questions: v3 saw dates only on personal
    questions, so "(today 2026/10/16) What is 2 + 7?" read the date as part of the sum and said 19. LongMemEval
    memories keep their real day; other memories get a day before today; every question carries today."""
    days = {}
    for q in load("s"):
        days.update(zip(q["memories"], q["dates"]))

    def day(lo=2023, hi=2026):
        return f"{rng.randint(lo, hi)}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}"
    out = []
    for question, mems, target in examples:
        if question.startswith("(today "):
            out.append((question, mems, target))
            continue
        today = day(2024, 2026)
        mem_days = [days.get(m) or min(day(2023, int(today[:4])), today) for m in mems]
        out.append(dated(question, mems, mem_days, today) + (target,))
    return out


class Harden:
    """Hard distractors: a general question shown with the memories the product's own meaning finder would put in
    view (the 5 nearest turns of a real LongMemEval user's history), not random ones. With 200 stored memories the
    finder showed "What is 2 + 7?" a stranger's numbers and the reader said 19; the reader has to learn to ignore
    memories that are near but irrelevant, as a person adds 2 + 7 without being thrown by a note with numbers."""

    def __init__(self, share: float, seed: int = 37):
        from sentence_transformers import SentenceTransformer
        self.share, self.rng = share, random.Random(seed)
        self.m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
        self.qp = "Represent this sentence for searching relevant passages: "
        hist = [[t[len("user: "):] for t in q["memories"] if t.startswith("user: ")][:80]
                for q in load("s") if q["split"] == "train"]
        self.hist = [h for h in hist if len(h) >= 10]
        self.vecs = [self.m.encode(h, batch_size=256, normalize_embeddings=True, convert_to_tensor=True) for h in self.hist]

    def __call__(self, exs: list[tuple[str, list[str], str]]) -> list[tuple[str, list[str], str]]:
        out, n = [], 0
        for u, mems, t in exs:
            if mems and self.rng.random() < self.share:
                i = self.rng.randrange(len(self.hist))
                q = self.m.encode([self.qp + u[:500]], normalize_embeddings=True, convert_to_tensor=True)[0]
                top = (self.vecs[i] @ q).topk(5).indices.tolist()
                mems, n = [self.hist[i][j] for j in top], n + 1
            out.append((u, mems, t))
        print(f"  hard distractors on {n:,} of {len(exs):,} general examples", flush=True)
        return out


def reasoning_examples(n: int, rng, pool: list[str]) -> list[tuple[str, list[str], str]]:
    """Open, licensed data for reasoning and conversation (a quarter each); half are shown with unrelated
    memories so the reader learns they do not apply to general questions."""
    from datasets import load_dataset
    out = []
    q = n // 4
    for r in load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=1).select(range(q)):
        steps, final = r["answer"].split("####")
        out.append((r["question"], f"{steps.strip()}\nThe answer is {final.strip()}."))
    for name, cfg, split in (("allenai/ai2_arc", "ARC-Challenge", "train"), ("allenai/ai2_arc", "ARC-Easy", "train"),
                             ("tau/commonsense_qa", None, "train")):
        ds = load_dataset(name, cfg, split=split).shuffle(seed=1)
        for r in ds.select(range(min(q // 2 if name.endswith("arc") else q, len(ds)))):
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            key = r["answerKey"]
            if key in labels:
                out.append((f"{r['question']}\n{opts}", f"The answer is {key}. {texts[labels.index(key)]}."))
    oa = load_dataset("OpenAssistant/oasst2", split="train")
    by_parent: dict = {}
    roots = []
    for r in oa:
        if r["lang"] != "en":
            continue
        if r["parent_id"] is None and r["role"] == "prompter":
            roots.append(r)
        elif r["role"] == "assistant" and r["rank"] == 0:
            by_parent[r["parent_id"]] = r["text"]
    rng.shuffle(roots)
    out += [(r["text"], by_parent[r["message_id"]]) for r in roots if r["message_id"] in by_parent][:q]
    return [(u, rng.sample(pool, 5) if rng.random() < MEM_SHARE else [], t) for u, t in out]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--out", default="/kaggle/working/jimsai-360m-ground")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--squad", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--debug-steps", type=int, default=0, help="print every step's loss for this many steps, then stop")
    ap.add_argument("--no-checkpointing", action="store_true", help="turn gradient checkpointing off")
    ap.add_argument("--fp32", action="store_true", help="compute in full precision (no fp16), e.g. for adapters")
    ap.add_argument("--sentences", default="", help="perspective_targets.json: answer questions about the user as 'you'")
    ap.add_argument("--cite-all", action="store_true", help="cite every retrieved memory that holds the answer")
    ap.add_argument("--general-mem-share", type=float, default=0.5,
                    help="share of general/reasoning examples shown with unrelated personal memories")
    ap.add_argument("--multihop", type=int, default=0,
                    help="HotpotQA (CC-BY-SA) questions whose answer needs two sources: cite both")
    ap.add_argument("--reasoning", type=int, default=0,
                    help="open reasoning + conversation examples: GSM8K train (worked steps), ARC and CommonsenseQA "
                         "train (science / everyday reasoning), OpenAssistant oasst2 (human conversations)")
    ap.add_argument("--compound", type=int, default=0, help="messages with two questions about the same conversation")
    ap.add_argument("--compound-general", type=int, default=0, help="messages with a personal and an everyday question")
    ap.add_argument("--accum", type=int, default=1, help="add gradients over this many batches (same effective batch, less memory)")
    ap.add_argument("--general", type=int, default=8000, help="everyday instruction examples mixed in (0 = none)")
    ap.add_argument("--adapters", type=int, default=0, help="LoRA rank: freeze the base, train only adapters (0 = full fine-tune)")
    ap.add_argument("--grow-rows", default="", help="decoder layers to grow sparse memory rows after, e.g. 12,20: the base is "
                    "frozen and only the added rows learn (grow_rows.py); exact to the base when the rows are off")
    ap.add_argument("--rows-sub", type=int, default=256, help="sub-keys per side (rows = n*n per layer)")
    ap.add_argument("--dated", type=int, default=0, help="LongMemEval time / update / multi-session examples with memory dates")
    ap.add_argument("--terse", type=int, default=0, help="bare sums from GSM8K train's calculator steps")
    ap.add_argument("--date-all", action="store_true", help="every example in the dated form (dates are context, never input)")
    ap.add_argument("--hard-distractors", type=float, default=0.0,
                    help="share of general examples with memories whose memories are the finder's nearest (not random)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    dev = "cuda"
    if a.model.startswith("/") and not Path(a.model).exists():   # an earlier Kaggle run's output: where it is mounted
        import glob as _g
        hits = _g.glob(f"/kaggle/input/**/{Path(a.model).name}/config.json", recursive=True)
        if hits:
            a.model = str(Path(hits[0]).parent)
            print("base found at", a.model, flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # with adapters the base is frozen, so it can sit in half precision (a 1.7B base fits a T4); the small
    # adapters that learn stay in full precision
    base_dtype = torch.float16 if ((a.adapters or a.grow_rows) and not a.fp32) else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=base_dtype).to(dev)
    if not a.no_checkpointing:
        lm.gradient_checkpointing_enable()
    if a.adapters:
        from peft import LoraConfig, get_peft_model
        if not a.no_checkpointing:
            lm.enable_input_require_grads()
        lm = get_peft_model(lm, LoraConfig(r=a.adapters, lora_alpha=2 * a.adapters, lora_dropout=0.05, task_type="CAUSAL_LM",
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for p in lm.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
        print(f"adapters: {trainable:,} trainable parameters; base frozen", flush=True)
    rows = []
    if a.grow_rows:
        import grow_rows
        for p in lm.parameters():
            p.requires_grad_(False)
        if not a.no_checkpointing:
            lm.enable_input_require_grads()
        probe_ids = tok(tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
                                                tokenize=False, add_generation_prompt=True),
                        return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            before = lm(input_ids=probe_ids).logits.float()
        rows = grow_rows.attach(lm, [int(x) for x in a.grow_rows.split(",")], n_sub=a.rows_sub)
        with torch.no_grad():
            at_start = lm(input_ids=probe_ids).logits.float()
        print(f"grown rows at layers {a.grow_rows}: {sum(p.numel() for m in rows for p in m.parameters()):,} new parameters; "
              f"base frozen; at start max |logit change| = {float((at_start - before).abs().max())}", flush=True)
    sentences = {}
    if a.sentences:
        import glob as _glob
        path = a.sentences if Path(a.sentences).exists() else (_glob.glob(f"/kaggle/input/**/{Path(a.sentences).name}", recursive=True) or [a.sentences])[0]
        sentences = json.loads(Path(path).read_text(encoding="utf-8"))
        print(f"second-person replies for {len(sentences):,} questions about the user", flush=True)
    global MEM_SHARE
    MEM_SHARE = a.general_mem_share
    examples = build(background_df(), a.k, random.Random(5), a.squad, sentences, a.cite_all, a.compound)
    if a.multihop:
        mh = multihop_examples(a.multihop, background_df(), a.k, random.Random(19), a.cite_all)
        examples += mh
        print(f"two-source (HotpotQA) examples {len(mh):,}", flush=True)
    idk = sum(t == IDK for _, _, t in examples)
    if a.general:
        from datasets import load_dataset
        rng = random.Random(9)
        pool = [m for q in load("s") if q["split"] == "train" for m in q["memories"][:40]]     # unrelated memories
        per = {"everyday-conversations": a.general // 4, "metamathqa-50k": a.general * 3 // 8, "openhermes-100k": a.general * 3 // 8}
        gen = []
        for cfg, n in per.items():
            ds = load_dataset("HuggingFaceTB/smoltalk", cfg, split="train").shuffle(seed=9).select(range(n))
            for row in ds:
                msgs = row["messages"]
                u = next((m["content"] for m in msgs if m["role"] == "user"), None)
                r = next((m["content"] for m in msgs if m["role"] == "assistant"), None)
                if u and r:
                    mems = rng.sample(pool, 5) if rng.random() < MEM_SHARE else []
                    gen.append((u, mems, r))
        harden = Harden(a.hard_distractors) if a.hard_distractors else (lambda x: x)
        gen = harden(gen)
        examples += gen
        if a.reasoning:
            rs = harden(reasoning_examples(a.reasoning, random.Random(17), pool))
            examples += rs
            print(f"reasoning + conversation examples {len(rs):,}", flush=True)
        if a.compound_general:                        # a personal question and a short everyday one in one message
            from llm_ground_train import compound as _compound
            crng = random.Random(13)
            personal = [e for e in examples if e[1] and e not in gen][:5000]
            short = [g for g in gen if len(g[2]) < 300]
            for _ in range(min(a.compound_general, len(short))):
                p_ex, g_ex = crng.choice(personal), crng.choice(short)
                examples.append(_compound(p_ex, (g_ex[0], [], g_ex[2]), crng))
            print(f"personal + everyday two-question examples {a.compound_general:,}", flush=True)
        if a.terse:
            te = harden(terse_examples(a.terse, random.Random(23), pool))
            examples += te
            print(f"terse sums {len(te):,}", flush=True)
        random.Random(11).shuffle(examples)
        print(f"general instruction examples {len(gen):,}", flush=True)
    if a.dated:
        de = dated_examples(a.dated, random.Random(29), a.cite_all)
        examples += de
        random.Random(31).shuffle(examples)
        print(f"dated time / update / multi-session examples {len(de):,}", flush=True)
    if a.date_all:
        examples = date_all(examples, random.Random(41))
        print("every example dated", flush=True)
    print(f"training examples {len(examples):,} ({idk:,} 'I don't know')", flush=True)

    def encode(question, mems, target):
        listed = "\n".join(f"[{i + 1}] {m[:500]}" for i, m in enumerate(mems)) or "(no memories)"
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {question}"}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False)["input_ids"][-1600:]
        ti = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"][:400]
        return pi + ti, [-100] * len(pi) + ti

    params = [p for m in rows for p in m.parameters()] if a.grow_rows else [p for p in lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=not a.fp32)
    lm.train()
    t0, tot, steps, skipped = time.time(), 0.0, 0, 0
    total_steps = a.epochs * len(examples) // (a.batch * a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / max(total_steps, 1)))
    for ep in range(a.epochs):
        random.Random(ep).shuffle(examples)
        for i in range(0, len(examples) - a.batch + 1, a.batch):
            batch = [encode(*e) for e in examples[i:i + a.batch]]
            n = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in batch], device=dev)
            lab = torch.tensor([y + [-100] * (n - len(y)) for _, y in batch], device=dev)
            att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in batch], device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
                loss = lm(input_ids=ids, attention_mask=att, labels=lab).loss / a.accum
            if not torch.isfinite(loss):
                # a non-finite loss is never applied: drop this batch's gradients and count it
                skipped += 1
                opt.zero_grad()
                if skipped <= 5:
                    print(f"  skipped a non-finite loss at batch {i // a.batch} (seq {ids.shape[1]}, "
                          f"labelled {int((lab != -100).sum())})", flush=True)
                continue
            if a.debug_steps:
                labelled = int((lab != -100).sum())
                print(f"  debug step {i // a.batch}: loss {float(loss.detach()):.4f} labelled tokens {labelled} "
                      f"seq {ids.shape[1]} scale {scaler.get_scale():.0f}", flush=True)
                if i // a.batch >= a.debug_steps:
                    print("debug done", flush=True)
                    return 0
            scaler.scale(loss).backward()
            micro = i // a.batch + 1
            if micro % a.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            tot += float(loss.detach()) * a.accum
            steps += 1
            if steps % 200 == 0:
                print(f"  step {steps:,}/{total_steps:,} loss {tot / 200:.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
                tot = 0.0
    lm.eval()
    print(f"skipped non-finite batches: {skipped}", flush=True)
    bad = [n for n, p in lm.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    bad += [f"rows@{m.layer}" for m in rows if not all(torch.isfinite(p).all() for p in m.parameters())]
    if bad:
        raise SystemExit(f"refusing to save: non-finite weights in {len(bad)} tensors, e.g. {bad[:3]}")
    with torch.no_grad():
        probe = tok.apply_chat_template([{"role": "user", "content": "What is 2 + 7?"}], tokenize=False, add_generation_prompt=True)
        enc = tok(probe, return_tensors="pt").to(dev)
        said = tok.decode(lm.generate(**enc, max_new_tokens=16, do_sample=False)[0][enc["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()
    print(f"sanity probe before saving: 'What is 2 + 7?' -> {said!r}", flush=True)
    if not said:
        raise SystemExit("refusing to save: the model produces no text")
    if a.grow_rows:
        with torch.no_grad():                                 # the claim: rows off = the base, bit for bit
            grow_rows.set_enabled(lm, False)
            off = lm(input_ids=probe_ids).logits.float()
            grow_rows.set_enabled(lm, True)
        diff = float((off - before).abs().max())
        print(f"rows off vs base: max |logit change| = {diff} (must be 0)", flush=True)
        exact_off = diff                                      # recorded in jimsai_training.json; reported, never hidden
    if a.adapters:
        lm.save_pretrained(a.out + "-adapter")             # the added parts alone (a few MB)
        lm = lm.merge_and_unload()
    if a.grow_rows:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        grow_rows.save(lm, a.out)                             # the base is saved unchanged next to its rows
        for m in rows:
            m._handle.remove()
    lm.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    json.dump({"base": a.model, "examples": len(examples), "idk": idk, "epochs": a.epochs, "lr": a.lr, "k": a.k,
               "grow_rows": a.grow_rows, "rows_off_vs_base_max_logit_change": exact_off if a.grow_rows else None},
              open(f"{a.out}/jimsai_training.json", "w"))
    print("saved", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
