"""rows_stream.py — does a lifetime memory add anything to what an LLM already does with its context window?

rows_episodic: a memory keyed by the network's own states, written in one forward pass, matched per-person
LoRA (-6.5% vs -6.4% perplexity on a person's future posts) with no damage and exact removal. But pasting the
person's most recent posts into the context (1,939 tokens) gave -16.8%: attention over the recent past is the
stronger learner. A window is short, a life is long. This is the test of the two together, as the brain would
actually live:

  write   the person's posts arrive in time order; each is read WITH the recent posts in the window (as it
          would be, live) and every word leaves a row: (the network's state at that moment, the word that came).
          One forward pass, no backward pass.
  read    a future post is read with the recent posts in the window AND the rows of the whole past; rows fire
          by closeness to the present state (not normalised: nothing near -> nothing fires).

Measure  on future posts, for a small window (512) and a large one (2048):
           context alone                      what an LLM does
           context + own memory               by how much of the past is remembered (last 25 / 50 / 100 / all posts)
           context + another person's memory  kill test
           context + per-person LoRA          the standard way to learn a person, on top of the window
         WikiText with the memory on (damage), settings on separate people (best gain keeping WikiText within 1%)
Pass     context + memory clearly below context alone for most people, growing with how much is remembered,
         another person's memory not helping, no damage
Kill     the memory adds nothing once the window holds the recent posts
Saves results/rows_stream.json.
Run (Kaggle GPU, internet on): rows_stream.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from rows_style import people

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--keys", default="27,31,22+27+31")
    ap.add_argument("--taus", default="0.05,0.1,0.2")
    ap.add_argument("--cs", default="0.01,0.1,1,10")
    ap.add_argument("--lams", default="0.1,0.2,0.4,0.6")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--ctx", default="512,2048")
    ap.add_argument("--sizes", default="25,50,100,200", help="how many of the latest posts are remembered")
    ap.add_argument("--lora-lr", type=float, default=3e-4)
    ap.add_argument("--people", type=int, default=40)
    ap.add_argument("--settings-people", type=int, default=8)
    ap.add_argument("--general-people", type=int, default=8)
    ap.add_argument("--min-posts", type=int, default=80)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    ppl_all = people(a.people + a.settings_people, a.min_posts, random.Random(11))      # the same people as before
    tune, test = ppl_all[:a.settings_people], ppl_all[a.settings_people:]
    if a.smoke:
        tune, test, a.general_people = tune[:2], test[:4], 1
        a.keys, a.taus, a.cs, a.lams, a.ctx = "27,22+27+31", "0.1", "0.1,1", "0.2,0.4", "256,512"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfgs = [tuple(int(x) for x in c.split("+")) for c in a.keys.split(",")]
    layers = sorted({l for c in cfgs for l in c})
    name = lambda c: "+".join(map(str, c))
    ctxs, sizes = [int(v) for v in a.ctx.split(",")], [int(v) for v in a.sizes.split(",")]
    ids_of = lambda text: tok(text, add_special_tokens=False)["input_ids"][:a.tokens]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    for p in ppl_all[:len(tune)] + test:
        p["past_ids"] = [s for s in map(ids_of, p["past"]) if len(s) > 1]
        p["future_ids"] = [s for s in map(ids_of, p["future"]) if len(s) > 1]
    print(f"people: {len(tune)} for settings, {len(test)} reported", flush=True)

    def prefix(posts, ctx):
        """The most recent posts that fit in the window, oldest first."""
        pre = []
        for ids in reversed(posts):
            if len(pre) + len(ids) + len(sep) > ctx:
                break
            pre = ids + sep + pre
        return pre

    mu, sd = {}, {}

    @torch.no_grad()
    def run(pre, seqs, lm=None, states=True):
        """Posts read after the same window. -> the words that came, log-probabilities of every word, keys(cfg)."""
        Lp, m = len(pre), max(map(len, seqs))
        x = torch.tensor([pre + s + [0] * (m - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * (Lp + len(s)) + [0] * (m - len(s)) for s in seqs], device=dev)
        out = (lm or model)(input_ids=x, attention_mask=att, output_hidden_states=states)
        keep = att[:, Lp + 1:].bool()
        y, lp = x[:, Lp + 1:][keep], torch.log_softmax(out.logits[:, Lp:-1].float()[keep], -1)
        hs = out.hidden_states

        def keys(cfg):
            parts = [F.normalize((hs[l + 1][:, Lp:-1][keep].float() - mu[l]) / sd[l], dim=-1) for l in cfg]
            return (torch.cat(parts, -1) / math.sqrt(len(cfg))).half()
        return y, lp, keys, (hs, keep, Lp)

    wiki = [s for s in map(ids_of, [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t.split()) > 30][:150]) if len(s) > 1]
    general = [s for s in map(ids_of, [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t.split()) > 30][:200]) if len(s) > 1]
    with torch.no_grad():                               # where states sit in general text (shared by everyone)
        tot, sq, cnt = defaultdict(float), defaultdict(float), 0
        for i in range(0, len(general), 8):
            _, _, _, (hs, keep, _) = run([], general[i:i + 8])
            for l in layers:
                z = hs[l + 1][:, :-1][keep].float()
                tot[l], sq[l] = tot[l] + z.sum(0), sq[l] + (z * z).sum(0)
            cnt += int(keep.sum())
        for l in layers:
            mu[l] = tot[l] / cnt
            sd[l] = (sq[l] / cnt - mu[l] ** 2).clamp_min(1e-8).sqrt()

    @torch.no_grad()
    def write(posts, ctx, want):
        """The person's posts in time order, each read with the recent ones in the window: a row per word."""
        t0, K, Y, P = time.time(), {c: [] for c in want}, [], []
        for j, post in enumerate(posts):
            y, _, keys, _ = run(prefix(posts[:j], ctx), [post])
            for c in want:
                K[c].append(keys(c))
            Y.append(y)
            P.append(torch.full_like(y, j))
        return {"keys": {c: torch.cat(K[c]) for c in want}, "y": torch.cat(Y), "post": torch.cat(P), "n_posts": len(posts),
                "sec_per_post": (time.time() - t0) / max(len(posts), 1)}

    def search(q, keys, start=0):
        keys = keys[start:]
        if keys.shape[0] == 0:
            return torch.zeros(q.shape[0], 0, device=dev), torch.zeros(q.shape[0], 0, dtype=torch.long, device=dev)
        s, idx = (q @ keys.T).topk(min(a.topk, keys.shape[0]), -1)
        return s.float(), idx + start

    def prob_y(lp_y, s, match, tau, c, lam):
        f = torch.exp((s - 1) / tau)
        mass = f.sum(-1, keepdim=True)
        l = lam * mass / (c + mass)
        vote = l * (f * match).sum(-1, keepdim=True) / mass.clamp_min(1e-30)
        return torch.logaddexp(lp_y[:, None] + torch.log1p(-l), vote.log()).squeeze(-1)

    def prob_all(lp, s, ny, tau, c, lam):
        f = torch.exp((s - 1) / tau)
        mass = f.sum(-1, keepdim=True)
        l = lam * mass / (c + mass)
        vote = torch.zeros_like(lp).scatter_add_(1, ny, l * f / mass.clamp_min(1e-30))
        return torch.logaddexp(lp + torch.log1p(-l), vote.log())

    def start_of(st, size):
        """First row of the latest `size` posts (rows are in time order)."""
        first = max(st["n_posts"] - size, 0)
        return int((st["post"] < first).sum())

    def read(pre, seqs_all, st=None, pick=None, lm=None, bs=4):
        """-> {"ctx": (nll, hits), size: nll, "acc_all": hits}, n words. Context alone, and with the memory at each size."""
        tot, n = defaultdict(float), 0
        for i in range(0, len(seqs_all), bs):
            y, lp, keys, _ = run(pre, seqs_all[i:i + bs], lm, st is not None)
            lp_y = lp.gather(1, y[:, None]).squeeze(1)
            tot["ctx"] += float(-lp_y.sum())
            tot["ctx_hit"] += int((lp.argmax(-1) == y).sum())
            n += y.numel()
            if st is not None:
                cfg, g = pick
                q = keys(cfg)
                for z in sizes:
                    s, idx = search(q, st["keys"][cfg], start_of(st, z))
                    ny = st["y"][idx]
                    tot[z] += float(-prob_y(lp_y, s, (ny == y[:, None]).float(), *g).sum())
                tot["mem_hit"] += int((prob_all(lp, s, ny, *g).argmax(-1) == y).sum())      # the largest size (last in the list)
        return tot, n

    # ── settings on separate people, per window size ────────────────────────────────────────────
    taus, cs, lams = [[float(v) for v in x.split(",")] for x in (a.taus, a.cs, a.lams)]
    pick, res = {}, {"model": a.model, "people": len(test), "topk": a.topk, "sweep_best": {}}
    t0 = time.time()
    for C in ctxs:
        ratio = defaultdict(lambda: {"future": 0.0, "wiki": 0.0})
        for pn, p in enumerate(tune):
            st = write(p["past_ids"], C, cfgs)
            for which, pre, seqs, bs in (("future", prefix(p["past_ids"], C), p["future_ids"], 4), ("wiki", [], wiki[:60], 8)):
                nll, base, n = defaultdict(float), 0.0, 0
                with torch.no_grad():
                    for i in range(0, len(seqs), bs):
                        y, lp, keys, _ = run(pre, seqs[i:i + bs])
                        lp_y = lp.gather(1, y[:, None]).squeeze(1)
                        base, n = base + float(-lp_y.sum()), n + y.numel()
                        for c_ in cfgs:
                            s, idx = search(keys(c_), st["keys"][c_])
                            match = (st["y"][idx] == y[:, None]).float()
                            for tau in taus:
                                for c in cs:
                                    for lam in lams:
                                        nll[c_, tau, c, lam] += float(-prob_y(lp_y, s, match, tau, c, lam).sum())
                for k_, v in nll.items():
                    ratio[k_][which] += math.exp((v - base) / n) / len(tune)
            print(f"settings window {C} person {pn}: {int(st['y'].numel())} rows, {time.time() - t0:.0f} s", flush=True)
            del st
        safe = [k_ for k_ in ratio if ratio[k_]["wiki"] <= 1.01]
        best = min(safe or list(ratio), key=lambda k_: ratio[k_]["future"])
        pick[C] = (best[0], best[1:])
        show = lambda k_: {"keys": name(k_[0]), "tau": k_[1], "c": k_[2], "lam": k_[3],
                           "future_ppl_vs_context_alone": round(ratio[k_]["future"], 4), "wiki_ppl_ratio": round(ratio[k_]["wiki"], 4)}
        res["sweep_best"][str(C)] = {"picked": show(best), "kept_wikitext_within_1pct": bool(safe),
                                     "top": [show(k_) for k_ in sorted(safe or list(ratio), key=lambda k_: ratio[k_]["future"])[:6]]}
        print(f"window {C}:", json.dumps(res["sweep_best"][str(C)], indent=1), flush=True)

    from peft import LoraConfig, get_peft_model

    def learn_lora(person):
        pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
        opt = torch.optim.Adam([q for q in pm.parameters() if q.requires_grad], lr=a.lora_lr)
        posts = person["past_ids"]
        for i in range(0, len(posts), a.batch):
            seqs = posts[i:i + a.batch]
            m = max(map(len, seqs))
            x = torch.tensor([s + [0] * (m - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * len(s) + [0] * (m - len(s)) for s in seqs], device=dev)
            loss = pm(input_ids=x, attention_mask=att, labels=x.masked_fill(att == 0, -100)).loss
            if torch.isfinite(loss):
                opt.zero_grad()
                loss.backward()
                opt.step()
        return pm.eval()

    # ── reported people ─────────────────────────────────────────────────────────────────────────
    ppl = lambda nll, n: math.exp(nll / n)
    rows = [dict() for _ in test]
    other = defaultdict(lambda: defaultdict(list))
    base_wiki = ppl(*[(t["ctx"], n) for t, n in [read([], wiki, bs=8)]][0])
    for i, p in enumerate(test):
        r = rows[i]
        t, n = read([], p["future_ids"], bs=8)
        r["base"], r["base_acc"] = ppl(t["ctx"], n), 100 * t["ctx_hit"] / n
        for C in ctxs:
            st = write(p["past_ids"], C, [pick[C][0]])
            t, n = read(prefix(p["past_ids"], C), p["future_ids"], st, pick[C])
            r[f"ctx{C}"], r[f"ctx{C}_acc"], r[f"ctx{C}_mem_acc"] = ppl(t["ctx"], n), 100 * t["ctx_hit"] / n, 100 * t["mem_hit"] / n
            for z in sizes:
                r[f"ctx{C}_mem{z}"] = ppl(t[z], n)
            r[f"rows{C}"], r[f"sec{C}"] = int(st["y"].numel()), st["sec_per_post"]
            for k in (1, 2, 3):                          # this person's memory in three other people's heads
                j = (i - k) % len(test)
                o, n_ = read(prefix(test[j]["past_ids"], C), test[j]["future_ids"], st, pick[C])
                other[j][C].append(math.exp((o[sizes[-1]] - o["ctx"]) / n_))
            if i < a.general_people:
                w, n_ = read([], wiki, st, pick[C], bs=8)
                r[f"wiki{C}"] = ppl(w[sizes[-1]], n_)
            del st
        pm = learn_lora(p)
        t, n = read([], p["future_ids"], lm=pm, bs=8)
        r["lora"] = ppl(t["ctx"], n)
        for C in ctxs:
            t, n = read(prefix(p["past_ids"], C), p["future_ids"], lm=pm)
            r[f"ctx{C}_lora"] = ppl(t["ctx"], n)
        pm.unload()
        print(f"  person {i}: base {r['base']:.1f} lora {r['lora']:.1f} | " + " | ".join(
            f"window {C}: {r[f'ctx{C}']:.1f} +memory {r[f'ctx{C}_mem{sizes[-1]}']:.1f} +lora {r[f'ctx{C}_lora']:.1f}" for C in ctxs), flush=True)
    rel = lambda k, to="base": round(sum(r[k] / r[to] for r in rows) / len(rows), 4)
    pct = lambda f: round(100 * sum(map(f, rows)) / len(rows), 1)
    res["base_wiki_ppl"] = round(base_wiki, 2)
    res["test"] = {"lora_alone_vs_base": rel("lora"), "next_word_accuracy_base_pct": round(sum(r["base_acc"] for r in rows) / len(rows), 2)}
    for C in ctxs:
        for j, r in enumerate(rows):
            r[f"ctx{C}_other"] = sum(other[j][C]) / len(other[j][C])
        big = f"ctx{C}_mem{sizes[-1]}"
        G = [r for r in rows if f"wiki{C}" in r]
        res["test"][f"window_{C}"] = {
            "setting": {"keys": name(pick[C][0]), "tau": pick[C][1][0], "c": pick[C][1][1], "lam": pick[C][1][2]},
            "ppl_ratio_to_base_without_window": {"context": rel(f"ctx{C}"), "context_plus_memory": rel(big), "context_plus_lora": rel(f"ctx{C}_lora")},
            "ppl_ratio_to_context_alone": {**{f"memory_of_latest_{z}_posts": rel(f"ctx{C}_mem{z}", f"ctx{C}") for z in sizes},
                                           "another_persons_memory": round(sum(r[f"ctx{C}_other"] for r in rows) / len(rows), 4),
                                           "lora": rel(f"ctx{C}_lora", f"ctx{C}")},
            "next_word_accuracy_pct": {"context": round(sum(r[f"ctx{C}_acc"] for r in rows) / len(rows), 2),
                                       "context_plus_memory": round(sum(r[f"ctx{C}_mem_acc"] for r in rows) / len(rows), 2)},
            "people_pct": {"memory_improves_on_context": pct(lambda r: r[big] < r[f"ctx{C}"]),
                           "own_memory_better_than_another_persons": pct(lambda r: r[big] / r[f"ctx{C}"] < r[f"ctx{C}_other"]),
                           "memory_better_than_lora_on_top_of_context": pct(lambda r: r[big] < r[f"ctx{C}_lora"])},
            "wiki_ppl_with_memory_on": round(sum(r[f"wiki{C}"] for r in G) / max(len(G), 1), 2),
            "rows_per_person": round(sum(r[f"rows{C}"] for r in rows) / len(rows)),
            "seconds_to_learn_one_post": round(sum(r[f"sec{C}"] for r in rows) / len(rows), 3)}
    res["per_person"] = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    print(json.dumps({k: res[k] for k in ("base_wiki_ppl", "test")}, indent=1), flush=True)
    (HERE / "results" / ("rows_stream_smoke.json" if a.smoke else "rows_stream.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
