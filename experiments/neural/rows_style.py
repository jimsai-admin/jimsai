"""rows_style.py — can per-person rows learn HOW a person writes and thinks, live, without damage?

Phase 2 put FACTS into personal rows and they made the reader invent (rows + lookup -34.2 vs lookup -24.3):
facts belong in the evidence store. What a second brain adds on top of perfect recall is the person's
PATTERNS - their words, phrasing, subjects, turns of thought - and rows learned patterns whenever measured
(topics in the small brain without damage; a skill in v3). This is the test of that half, with a kill rule.

Data     Blog Authorship Corpus (Schler et al. 2006; ~19k bloggers, dated posts; non-commercial research
         use: evaluation only, nothing here is shipped or committed). Each person's posts in time order:
         the earlier 80% is what the brain lived through, the last 20% is their future.
Model    a frozen pretrained LM + one memory-row layer (rows_llm.MemoryRows: frozen random product keys,
         values start at zero = bit-for-bit the base model). A person's rows learn their earlier posts in
         time order, one pass, a few posts per step (live: no replay of old data, no retraining).
Measure  on the person's FUTURE posts: perplexity and next-word accuracy with
           base        the frozen model
           own rows    this person's rows
           other rows  another person's rows (average of 3): if these help as much, the rows learned
                       "blogs", not the person
           LoRA        per-person low-rank fine-tuning on the same posts (the standard way)
         general ability with a person's rows / LoRA on: WikiText-2 perplexity, ARC-Challenge accuracy
         settings (layer, learning rate) on separate people; reported people never used for settings
Write    --write grad: gradient steps on the rows (a backward pass through the layers above them)
         --write lens: NO backward pass. One forward pass; every row that fired at a token is pushed toward the
                  direction the network itself uses for "the next word is X" (the output embedding of the word
                  that actually came, minus the expected one), weighted by how strongly the row fired. A local
                  write rule at the weight level: learning costs one read of the text.
Pass     own rows clearly below base AND below other rows for most people; general ability within 1% of the
         base with rows on; removing the rows gives back the base exactly (they are only added values)
Kill     other people's rows help as much as one's own -> rows do not learn the person
Saves results/rows_style.json.
Run (Kaggle GPU, internet on): rows_style.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

from rows_llm import MemoryRows, attach

HERE = Path(__file__).parent
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}


def when(s: str):
    try:
        d, m, y = s.split(",")
        return datetime(int(y), MONTHS[m.strip().lower()], int(d))
    except Exception:
        return None


def people(n: int, min_posts: int, rng) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("tasksource/blog_authorship_corpus", split="train")
    by = defaultdict(list)
    for r in ds:
        t = when(r["date"])
        text = re.sub(r"\burlLink\b", " ", r["text"])
        text = " ".join(text.split())
        if t is not None and len(text.split()) >= 30:
            by[r["id"]].append((t, text))
    ids = [i for i, v in by.items() if len(v) >= min_posts]
    rng.shuffle(ids)
    out = []
    for i in ids[:n]:
        posts = [t for _, t in sorted(by[i], key=lambda x: x[0])]
        cut = int(0.8 * len(posts))
        out.append({"id": i, "past": posts[:cut][-200:], "future": posts[cut:][:50]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--layers", default="8,16,24")
    ap.add_argument("--lrs", default="1e-3,3e-3,1e-2")
    ap.add_argument("--lora-lrs", default="1e-4,3e-4,1e-3")
    ap.add_argument("--people", type=int, default=40)
    ap.add_argument("--settings-people", type=int, default=8)
    ap.add_argument("--general-people", type=int, default=8)
    ap.add_argument("--min-posts", type=int, default=80)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--write", default="grad", choices=["grad", "lens"], help="how rows learn: gradient steps, or the one-shot write")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    rng = random.Random(11)
    ppl_all = people(a.people + a.settings_people, a.min_posts, rng)
    tune, test = ppl_all[:a.settings_people], ppl_all[a.settings_people:]
    print(f"people: {len(tune)} for settings, {len(test)} reported; posts per person ~{sum(len(p['past']) for p in test) // len(test)} "
          f"lived, ~{sum(len(p['future']) for p in test) // len(test)} future", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mem = MemoryRows(model.config.hidden_size).to(dev)

    def ids_of(text):
        return tok(text, add_special_tokens=False)["input_ids"][:a.tokens]

    def batch(texts):
        seqs = [s for s in map(ids_of, texts) if len(s) > 1]
        n = max(map(len, seqs))
        x = torch.tensor([s + [0] * (n - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=dev)
        lab = x.masked_fill(att == 0, -100)
        return x, att, lab

    @torch.no_grad()
    def measure(m, texts):
        """(perplexity, next-word accuracy %) over the texts."""
        nll, n, hit = 0.0, 0, 0
        for i in range(0, len(texts), 8):
            x, att, lab = batch(texts[i:i + 8])
            logits = m(input_ids=x, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            keep = tgt != -100
            nll += float(torch.nn.functional.cross_entropy(logits[keep], tgt[keep], reduction="sum"))
            hit += int((logits.argmax(-1)[keep] == tgt[keep]).sum())
            n += int(keep.sum())
        return math.exp(nll / n), 100 * hit / n

    def live(m, params, texts, lr):
        """One pass over the person's posts in time order (live: each post is seen once)."""
        opt = torch.optim.Adam(params, lr=lr)
        t0 = time.time()
        for i in range(0, len(texts), a.batch):
            x, att, lab = batch(texts[i:i + a.batch])
            loss = m(input_ids=x, attention_mask=att, labels=lab).loss
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
        return (time.time() - t0) / max(len(texts), 1)

    W_U = model.get_output_embeddings().weight                     # (vocabulary, d): "the next word is X" directions

    @torch.no_grad()
    def live_lens(texts, lr):
        """One forward pass per batch, no backward pass: rows that fired at a token move toward the output
        direction of the word that actually followed (minus the expected word), scaled by their firing weight."""
        t0 = time.time()
        for i in range(0, len(texts), a.batch):
            x, att, lab = batch(texts[i:i + a.batch])
            logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()
            r, w = mem.last                                           # (B, T, k) rows and weights at the row layer
            tgt = lab[:, 1:]
            keep = tgt != -100
            prob = torch.softmax(logits[keep], -1)
            direction = W_U[tgt[keep]].float() - prob @ W_U.float()   # (tokens, d)
            rows_, w_ = r[:, :-1][keep], w[:, :-1][keep]              # (tokens, k)
            upd = (lr * w_[..., None] * direction[:, None, :]).reshape(-1, direction.shape[-1])
            mem.values.index_add_(0, rows_.reshape(-1), upd.to(mem.values.dtype))
        return (time.time() - t0) / max(len(texts), 1)

    def learn_rows(person, layer, lr):
        with torch.no_grad():
            mem.values.zero_()
        h = attach(model, layer, mem)
        sec = live_lens(person["past"], lr) if a.write == "lens" else live(model, [mem.values], person["past"], lr)
        h.remove()
        nz = mem.values.detach().abs().sum(-1).nonzero().flatten()
        return (nz.cpu(), mem.values.detach()[nz].cpu().clone()), sec

    def with_rows(layer, delta, fn):
        with torch.no_grad():
            mem.values.zero_()
            mem.values.index_add_(0, delta[0].to(dev), delta[1].to(dev))
        h = attach(model, layer, mem)
        out = fn(model)
        h.remove()
        with torch.no_grad():
            mem.values.zero_()
        return out

    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t.split()) > 30][:150]
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(100))

    @torch.no_grad()
    def arc_acc(m):
        right = 0
        for r in arc:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            p = tok.apply_chat_template([{"role": "user", "content": f"{r['question']}\n{opts}"}], tokenize=False, add_generation_prompt=True)
            pi = tok(p, add_special_tokens=False)["input_ids"]
            sc = []
            for l, t in zip(labels, texts):
                ci = tok(f"The answer is {l}. {t}.", add_special_tokens=False)["input_ids"]
                lp = torch.log_softmax(m(input_ids=torch.tensor([pi + ci], device=dev)).logits[0, len(pi) - 1:-1].float(), -1)
                sc.append(float(lp[torch.arange(len(ci)), torch.tensor(ci, device=dev)].mean()))
            right += labels[max(range(len(labels)), key=sc.__getitem__)] == r["answerKey"]
        return float(right)

    base_wiki = measure(model, wiki)[0]
    base_arc = arc_acc(model)
    print(f"base: WikiText ppl {base_wiki:.2f}, ARC {base_arc:.0f}%", flush=True)
    res = {"model": a.model, "write": a.write, "people": len(test), "base_general": {"wiki_ppl": round(base_wiki, 2), "arc_pct": base_arc}, "sweep": {}}

    # settings on separate people: gain on their future posts, and damage to everyday text
    base_tune = [measure(model, p["future"])[0] for p in tune]
    best = {"gain": None, "safe": None}
    for layer in map(int, a.layers.split(",")):
        for lr in map(float, a.lrs.split(",")):
            ratio, dmg = [], []
            for p, b in zip(tune, base_tune):
                delta, _ = learn_rows(p, layer, lr)
                ratio.append(with_rows(layer, delta, lambda m: measure(m, p["future"])[0]) / b)
                dmg.append(with_rows(layer, delta, lambda m: measure(m, wiki[:60])[0]))
            r_, d_ = sum(ratio) / len(ratio), (sum(dmg) / len(dmg)) / measure(model, wiki[:60])[0]
            res["sweep"][f"rows_layer{layer}_lr{lr}"] = {"future_ppl_ratio": round(r_, 4), "wiki_ppl_ratio": round(d_, 4)}
            print(f"settings rows layer {layer} lr {lr}: future ppl x{r_:.4f}, WikiText ppl x{d_:.4f}", flush=True)
            if best["gain"] is None or r_ < best["gain"][0]:
                best["gain"] = (r_, layer, lr)
            if d_ <= 1.01 and (best["safe"] is None or r_ < best["safe"][0]):
                best["safe"] = (r_, layer, lr)
    pick = best["safe"] or best["gain"]
    layer, lr = pick[1], pick[2]
    res["rows_setting"] = {"layer": layer, "lr": lr, "rule": "best gain among settings that keep WikiText within 1% of the base"
                           if best["safe"] else "no setting kept WikiText within 1%; best gain taken"}
    print("rows setting:", res["rows_setting"], flush=True)

    from peft import LoraConfig, get_peft_model

    def learn_lora(person, llr):
        pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
        live(pm, [p for p in pm.parameters() if p.requires_grad], person["past"], llr)
        return pm.eval()
    lbest = {"gain": None, "safe": None}
    for llr in map(float, a.lora_lrs.split(",")):
        ratio, dmg = [], []
        for p, b in zip(tune, base_tune):
            pm = learn_lora(p, llr)
            ratio.append(measure(pm, p["future"])[0] / b)
            dmg.append(measure(pm, wiki[:60])[0])
            model_ = pm.unload()
        r_, d_ = sum(ratio) / len(ratio), (sum(dmg) / len(dmg)) / measure(model, wiki[:60])[0]
        res["sweep"][f"lora_lr{llr}"] = {"future_ppl_ratio": round(r_, 4), "wiki_ppl_ratio": round(d_, 4)}
        print(f"settings LoRA lr {llr}: future ppl x{r_:.4f}, WikiText ppl x{d_:.4f}", flush=True)
        if lbest["gain"] is None or r_ < lbest["gain"][0]:
            lbest["gain"] = (r_, llr)
        if d_ <= 1.01 and (lbest["safe"] is None or r_ < lbest["safe"][0]):
            lbest["safe"] = (r_, llr)
    llr = (lbest["safe"] or lbest["gain"])[1]
    res["lora_setting"] = {"lr": llr, "kept_wikitext_within_1pct": bool(lbest["safe"])}
    print("LoRA setting:", res["lora_setting"], flush=True)

    # reported people
    deltas, secs = [], []
    for p in test:
        d_, s_ = learn_rows(p, layer, lr)
        deltas.append(d_)
        secs.append(s_)
    rows = []
    for i, p in enumerate(test):
        b_ppl, b_acc = measure(model, p["future"])
        o_ppl, o_acc = with_rows(layer, deltas[i], lambda m: measure(m, p["future"]))
        others = [with_rows(layer, deltas[(i + k) % len(test)], lambda m: measure(m, p["future"])[0]) for k in (1, 2, 3)]
        row = {"base_ppl": b_ppl, "own_ppl": o_ppl, "other_ppl": sum(others) / 3, "base_acc": b_acc, "own_acc": o_acc,
               "rows_touched": int(deltas[i][0].numel())}
        pm = learn_lora(p, llr)
        row["lora_ppl"], row["lora_acc"] = measure(pm, p["future"])
        if i < a.general_people:
            row["lora_wiki"], row["lora_arc"] = measure(pm, wiki)[0], arc_acc(pm)
        pm.unload()
        if i < a.general_people:
            row["rows_wiki"] = with_rows(layer, deltas[i], lambda m: measure(m, wiki)[0])
            row["rows_arc"] = with_rows(layer, deltas[i], arc_acc)
        rows.append(row)
        if i % 5 == 0:
            print(f"  person {i}: base {b_ppl:.1f} own {o_ppl:.1f} other {row['other_ppl']:.1f} lora {row['lora_ppl']:.1f}", flush=True)
    with torch.no_grad():                                   # removing the rows = the base, exactly
        probe = torch.tensor([ids_of(test[0]["future"][0])], device=dev)
        plain = model(input_ids=probe).logits
        mem.values.zero_()
        h = attach(model, layer, mem)
        removed = model(input_ids=probe).logits
        h.remove()
    mean = lambda k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows))
    G = [r for r in rows if "rows_wiki" in r]
    res["test"] = {
        "future_ppl": {"base": round(mean("base_ppl"), 2), "own_rows": round(mean("own_ppl"), 2),
                       "other_persons_rows": round(mean("other_ppl"), 2), "lora": round(mean("lora_ppl"), 2)},
        "future_ppl_ratio_to_base": {"own_rows": round(sum(r["own_ppl"] / r["base_ppl"] for r in rows) / len(rows), 4),
                                     "other_persons_rows": round(sum(r["other_ppl"] / r["base_ppl"] for r in rows) / len(rows), 4),
                                     "lora": round(sum(r["lora_ppl"] / r["base_ppl"] for r in rows) / len(rows), 4)},
        "next_word_accuracy_pct": {"base": round(mean("base_acc"), 2), "own_rows": round(mean("own_acc"), 2), "lora": round(mean("lora_acc"), 2)},
        "people_better_with_own_rows_than_base_pct": round(100 * sum(r["own_ppl"] < r["base_ppl"] for r in rows) / len(rows), 1),
        "people_better_with_own_than_other_rows_pct": round(100 * sum(r["own_ppl"] < r["other_ppl"] for r in rows) / len(rows), 1),
        "general_with_persons_layer_on": {
            "wiki_ppl": {"base": round(base_wiki, 2), "rows": round(sum(r["rows_wiki"] for r in G) / len(G), 2),
                         "lora": round(sum(r["lora_wiki"] for r in G) / len(G), 2)},
            "arc_pct": {"base": base_arc, "rows": round(sum(r["rows_arc"] for r in G) / len(G), 1),
                        "lora": round(sum(r["lora_arc"] for r in G) / len(G), 1)}},
        "rows_removed_vs_base_max_logit_change": float((removed - plain).abs().max()),
        "seconds_to_learn_one_post": round(sum(secs) / len(secs), 3),
        "rows_touched_per_person": round(mean("rows_touched")), "rows_in_layer": int(mem.values.shape[0])}
    print(json.dumps({k: res[k] for k in ("rows_setting", "lora_setting", "test")}, indent=1), flush=True)
    (HERE / "results" / f"rows_style_{a.write}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
