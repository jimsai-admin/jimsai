"""rows_episodic.py — a personal memory the network addresses with its own state: one row per word a person wrote.

rows_style showed a write with no backward pass works but is weak (own rows -2.0% perplexity, LoRA -6.4%):
~51,000 words of a person were squeezed through random keys into ~6,500 shared rows, and every row fired at
full weight whether or not the situation was familiar. Both are changed here, at the level of the layer.

  address   the key of a row IS the network's own internal state at the moment it was about to predict a word
            the person wrote. One row per word: no hashing, no collisions. States are centred and scaled with
            statistics of general text (measured once, shared by everyone).
  firing    a row fires by how close the present state is to its key, exp((cosine - 1) / tau), and the firing
            is NOT normalised to 1: nothing near -> nothing fires -> the base model, untouched. How familiar
            the present moment is becomes part of the flow (mass = total firing).
  write     one forward pass, no backward pass: (key, the word that came, the error direction).
  read-out  prob    the fired rows vote for their words; the vote is mixed with the base prediction with
                    weight lam * mass / (c + mass)
            resid   the fired rows' error directions (the word that came minus the words expected, in the
                    output-embedding space) are added to the final state, weight 1 / (c + mass)

Data     Blog Authorship Corpus, the same people and split as rows_style (evaluation only, nothing shipped or
         committed): earlier 80% of a person's posts = lived, last 20% = their future.
Measure  on the person's FUTURE posts: perplexity, next-word accuracy with
           base           the frozen model
           own memory     this person's rows (both read-outs)
           other memory   three other people's rows: if these help as much, the memory learned "blogs"
           context        the person's most recent posts pasted before the post (what an LLM does), as many
                          as fit in --ctx-tokens
           LoRA           per-person low-rank fine-tuning on the same posts
         general ability with a person's memory on: WikiText-2 perplexity, ARC-Challenge accuracy
         settings (key layers, tau, c, lam / strength) on separate people, best gain among settings that keep
         WikiText within 1% of the base; reported people never used for settings
Pass     own memory at least as good as LoRA, clearly better than another person's memory, general ability
         within 1% of the base, an empty memory = the base exactly
Kill     other people's memories help as much as one's own
Saves results/rows_episodic.json.
Run (Kaggle GPU, internet on): rows_episodic.py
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
    ap.add_argument("--keys", default="31,27,22,16,22+27+31", help="key layers to try; a+b = states of several layers together")
    ap.add_argument("--taus", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--cs", default="0.01,0.1,1,10")
    ap.add_argument("--lams", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--lrs", default="0.03,0.1,0.3,1", help="resid strength, in units of the typical size of the final state")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--lora-lr", type=float, default=3e-4, help="measured in rows_style (both runs picked it)")
    ap.add_argument("--ctx-tokens", type=int, default=2048)
    ap.add_argument("--people", type=int, default=40)
    ap.add_argument("--settings-people", type=int, default=8)
    ap.add_argument("--general-people", type=int, default=8)
    ap.add_argument("--min-posts", type=int, default=80)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="a few people and settings: does every step run")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    rng = random.Random(11)
    ppl_all = people(a.people + a.settings_people, a.min_posts, rng)          # the same people as rows_style
    tune, test = ppl_all[:a.settings_people], ppl_all[a.settings_people:]
    if a.smoke:
        tune, test, a.general_people, a.ctx_tokens = tune[:2], test[:4], 1, 512
        a.keys, a.taus, a.cs, a.lams, a.lrs = "31,22+31", "0.05,0.1", "0.1,1", "0.4", "0.1,0.3"
    print(f"people: {len(tune)} for settings, {len(test)} reported", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    W_U = model.get_output_embeddings().weight.float()            # (vocabulary, d): "the next word is X" directions
    cfgs = [tuple(int(x) for x in c.split("+")) for c in a.keys.split(",")]
    layers = sorted({l for c in cfgs for l in c})
    name = lambda c: "+".join(map(str, c))

    def ids_of(text):
        return tok(text, add_special_tokens=False)["input_ids"][:a.tokens]

    def batch(texts):
        seqs = [s for s in map(ids_of, texts) if len(s) > 1]
        n = max(map(len, seqs))
        x = torch.tensor([s + [0] * (n - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=dev)
        return x, att

    @torch.no_grad()
    def fwd(x, att, lm=None, states=True):
        out = (lm or model)(input_ids=x, attention_mask=att, output_hidden_states=states)
        return out.logits.float(), out.hidden_states

    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t.split()) > 30][:150]
    general = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t.split()) > 30][:200]
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(10 if a.smoke else 100))

    # shared statistics of general text: where states sit (centre, spread) and how big the final state is
    with torch.no_grad():
        tot, sq, cnt, hn, dn = defaultdict(float), defaultdict(float), 0, 0.0, 0.0
        for i in range(0, len(general), 8):
            x, att = batch(general[i:i + 8])
            logits, hs = fwd(x, att)
            keep = att[:, 1:].bool()
            if i == 0:                      # the final state feeds the output words directly (resid adds to it)
                gap = float((model.lm_head(hs[-1]).float() - logits).abs().max())
                assert gap < 1e-2, f"final state is not what the output layer reads (gap {gap})"
            for l in layers:
                z = hs[l + 1][:, :-1][keep].float()
                tot[l], sq[l] = tot[l] + z.sum(0), sq[l] + (z * z).sum(0)
            y = x[:, 1:][keep]
            d_ = W_U[y] - torch.softmax(logits[:, :-1][keep], -1) @ W_U
            hn, dn, cnt = hn + float(hs[-1][:, :-1][keep].float().norm(dim=-1).sum()), dn + float(d_.norm(dim=-1).sum()), cnt + int(keep.sum())
        mu = {l: tot[l] / cnt for l in layers}
        sd = {l: (sq[l] / cnt - mu[l] ** 2).clamp_min(1e-8).sqrt() for l in layers}
        scale = hn / dn                     # resid strength 1.0 = an error direction as large as a typical final state
    print(f"general-text statistics from {cnt} words; final state / error direction size = {scale:.2f}", flush=True)

    def keys_of(hs, cfg, keep):
        parts = [F.normalize((hs[l + 1][:, :-1][keep].float() - mu[l]) / sd[l], dim=-1) for l in cfg]
        return (torch.cat(parts, -1) / math.sqrt(len(cfg))).half()

    @torch.no_grad()
    def remember(texts, want):
        """One forward pass over what the person wrote, no backward pass: a row per word."""
        t0, K, Y, D = time.time(), {c: [] for c in want}, [], []
        for i in range(0, len(texts), 8):
            x, att = batch(texts[i:i + 8])
            logits, hs = fwd(x, att)
            keep = att[:, 1:].bool()
            y = x[:, 1:][keep]
            for c in want:
                K[c].append(keys_of(hs, c, keep))
            Y.append(y)
            D.append((W_U[y] - torch.softmax(logits[:, :-1][keep], -1) @ W_U).half())
        st = {"keys": {c: torch.cat(K[c]) for c in want}, "y": torch.cat(Y), "dir": torch.cat(D)}
        st["sec_per_post"] = (time.time() - t0) / max(len(texts), 1)
        return st

    def search(q, keys):
        if keys.shape[0] == 0:
            return torch.zeros(q.shape[0], 0, device=dev), torch.zeros(q.shape[0], 0, dtype=torch.long, device=dev)
        s, idx = (q @ keys.T).topk(min(a.topk, keys.shape[0]), -1)
        return s.float(), idx

    def fire(s, tau):
        f = torch.exp((s - 1) / tau)
        return f, f.sum(-1, keepdim=True)

    def prob_y(lp_y, s, match, tau, c, lam):
        """Log-probability of the word that came, base and vote mixed (the vote's weight grows with familiarity)."""
        f, mass = fire(s, tau)
        l = lam * mass / (c + mass)
        vote = l * (f * match).sum(-1, keepdim=True) / mass.clamp_min(1e-30)
        return torch.logaddexp(lp_y[:, None] + torch.log1p(-l), vote.log()).squeeze(-1)

    def prob_all(lp, s, ny, tau, c, lam):
        f, mass = fire(s, tau)
        l = lam * mass / (c + mass)
        vote = torch.zeros_like(lp).scatter_add_(1, ny, l * f / mass.clamp_min(1e-30))
        return torch.logaddexp(lp + torch.log1p(-l), vote.log())

    def resid_shift(s, Dn, tau, c):
        """Change to the output scores per unit strength: fired rows' error directions, read by the output layer."""
        f, mass = fire(s, tau)
        return ((f[..., None] * Dn).sum(1) / (c + mass)) @ W_U.T

    pick = {}

    @torch.no_grad()
    def predict(x, att, st=None, lm=None):
        """The words that came, and per way of predicting the log-probability of every word at each position."""
        logits, hs = fwd(x, att, lm, st is not None)
        keep = att[:, 1:].bool()
        y, lp = x[:, 1:][keep], torch.log_softmax(logits[:, :-1][keep], -1)
        out = {"base": lp}
        if st is not None:
            cfg, g = pick["prob"]
            s, idx = search(keys_of(hs, cfg, keep), st["keys"][cfg])
            out["prob"] = prob_all(lp, s, st["y"][idx], *g)
            cfg, (tau, c, lr) = pick["resid"]
            s, idx = search(keys_of(hs, cfg, keep), st["keys"][cfg])
            out["resid"] = torch.log_softmax(logits[:, :-1][keep] + lr * scale * resid_shift(s, st["dir"][idx].float(), tau, c), -1)
        return y, out

    def evaluate(texts, st=None, lm=None):
        """way -> (perplexity, next-word accuracy %)."""
        nll, hit, n = defaultdict(float), defaultdict(int), 0
        for i in range(0, len(texts), 8):
            x, att = batch(texts[i:i + 8])
            y, out = predict(x, att, st, lm)
            n += y.numel()
            for m, lp in out.items():
                nll[m] += float(-lp.gather(1, y[:, None]).sum())
                hit[m] += int((lp.argmax(-1) == y).sum())
        return {m: (math.exp(nll[m] / n), 100 * hit[m] / n) for m in nll}

    @torch.no_grad()
    def arc_acc(st=None, lm=None):
        right = defaultdict(int)
        for r in arc:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            p = tok.apply_chat_template([{"role": "user", "content": f"{r['question']}\n{opts}"}], tokenize=False, add_generation_prompt=True)
            pi = tok(p, add_special_tokens=False)["input_ids"]
            sc = defaultdict(list)
            for l, t in zip(labels, texts):
                ci = tok(f"The answer is {l}. {t}.", add_special_tokens=False)["input_ids"]
                x = torch.tensor([pi + ci], device=dev)
                _, out = predict(x, torch.ones_like(x), st, lm)
                pos = torch.arange(len(pi) - 1, len(pi) + len(ci) - 1, device=dev)
                for m, lp in out.items():
                    sc[m].append(float(lp[pos, torch.tensor(ci, device=dev)].mean()))
            for m, v in sc.items():
                right[m] += labels[max(range(len(labels)), key=v.__getitem__)] == r["answerKey"]
        return {m: 100 * v / len(arc) for m, v in right.items()}

    @torch.no_grad()
    def context(p):
        """What an LLM does: the person's most recent posts pasted before the post. Same words scored as the base."""
        sep, pre = tok("\n\n", add_special_tokens=False)["input_ids"], []
        for t in reversed(p["past"]):
            ids = ids_of(t) + sep
            if len(pre) + len(ids) > a.ctx_tokens:
                break
            pre = ids + pre
        nll, hit, n, L = 0.0, 0, 0, len(pre)
        for i in range(0, len(p["future"]), 4):
            seqs = [s for s in map(ids_of, p["future"][i:i + 4]) if len(s) > 1]
            m = max(map(len, seqs))
            x = torch.tensor([pre + s + [0] * (m - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * (L + len(s)) + [0] * (m - len(s)) for s in seqs], device=dev)
            lg = model(input_ids=x, attention_mask=att).logits[:, L:-1].float()
            keep = att[:, L + 1:].bool()
            y, lg = x[:, L + 1:][keep], lg[keep]
            nll += float(F.cross_entropy(lg, y, reduction="sum"))
            hit += int((lg.argmax(-1) == y).sum())
            n += y.numel()
        return math.exp(nll / n), 100 * hit / n, L

    base_wiki = evaluate(wiki)["base"][0]
    base_arc = arc_acc()["base"]
    print(f"base: WikiText ppl {base_wiki:.2f}, ARC {base_arc:.0f}%", flush=True)
    res = {"model": a.model, "people": len(test), "base_general": {"wiki_ppl": round(base_wiki, 2), "arc_pct": base_arc},
           "topk": a.topk, "resid_unit": round(scale, 3)}

    # ── settings on separate people: gain on their future posts, damage to everyday text ─────────
    taus, cs = [float(v) for v in a.taus.split(",")], [float(v) for v in a.cs.split(",")]
    lams, lrs = [float(v) for v in a.lams.split(",")], [float(v) for v in a.lrs.split(",")]
    ratio = defaultdict(lambda: {"future": 0.0, "wiki": 0.0})
    t0 = time.time()
    for pn, p in enumerate(tune):
        st = remember(p["past"], cfgs)
        for which, texts in (("future", p["future"]), ("wiki", wiki[:60])):
            nll, base, n = defaultdict(float), 0.0, 0
            with torch.no_grad():
                for i in range(0, len(texts), 8):
                    x, att = batch(texts[i:i + 8])
                    logits, hs = fwd(x, att)
                    keep = att[:, 1:].bool()
                    y, lg = x[:, 1:][keep], logits[:, :-1][keep]
                    lp = torch.log_softmax(lg, -1)
                    lp_y = lp.gather(1, y[:, None]).squeeze(1)
                    base, n = base + float(-lp_y.sum()), n + y.numel()
                    for c_ in cfgs:
                        s, idx = search(keys_of(hs, c_, keep), st["keys"][c_])
                        match = (st["y"][idx] == y[:, None]).float()
                        Dn = st["dir"][idx].float()
                        for tau in taus:
                            for c in cs:
                                for lam in lams:
                                    nll["prob", c_, tau, c, lam] += float(-prob_y(lp_y, s, match, tau, c, lam).sum())
                                Z = resid_shift(s, Dn, tau, c)
                                for lr in lrs:
                                    nll["resid", c_, tau, c, lr] += float(F.cross_entropy(lg + lr * scale * Z, y, reduction="sum"))
                        if a.smoke and i == 0 and c_ == cfgs[0]:      # the two ways of computing the vote agree
                            full = prob_all(lp, s, st["y"][idx], taus[0], cs[0], lams[0]).gather(1, y[:, None]).squeeze(1)
                            print("  vote check, largest difference:", float((full - prob_y(lp_y, s, match, taus[0], cs[0], lams[0])).abs().max()), flush=True)
            for k_, v in nll.items():
                ratio[k_][which] += math.exp((v - base) / n) / len(tune)
        print(f"settings person {pn}: {int(st['y'].numel())} rows, {time.time() - t0:.0f} s", flush=True)
        del st
    res["sweep_best"] = {}
    for m in ("prob", "resid"):
        ks = [k_ for k_ in ratio if k_[0] == m]
        safe = [k_ for k_ in ks if ratio[k_]["wiki"] <= 1.01]
        best = min(safe or ks, key=lambda k_: ratio[k_]["future"])
        pick[m] = (best[1], best[2:])
        show = lambda k_: {"keys": name(k_[1]), "tau": k_[2], "c": k_[3], "lam" if m == "prob" else "strength": k_[4],
                           "future_ppl_ratio": round(ratio[k_]["future"], 4), "wiki_ppl_ratio": round(ratio[k_]["wiki"], 4)}
        res["sweep_best"][m] = {"picked": show(best), "kept_wikitext_within_1pct": bool(safe),
                                "best_per_key_layers": [show(min([k_ for k_ in (safe or ks) if k_[1] == c_] or [k_ for k_ in ks if k_[1] == c_],
                                                                 key=lambda k_: ratio[k_]["future"])) for c_ in cfgs],
                                "top": [show(k_) for k_ in sorted(safe or ks, key=lambda k_: ratio[k_]["future"])[:8]]}
        print(m, json.dumps(res["sweep_best"][m], indent=1), flush=True)
    want = sorted({pick["prob"][0], pick["resid"][0]})

    from peft import LoraConfig, get_peft_model

    def learn_lora(person):
        pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
        opt = torch.optim.Adam([q for q in pm.parameters() if q.requires_grad], lr=a.lora_lr)
        for i in range(0, len(person["past"]), a.batch):
            x, att = batch(person["past"][i:i + a.batch])
            loss = pm(input_ids=x, attention_mask=att, labels=x.masked_fill(att == 0, -100)).loss
            if torch.isfinite(loss):
                opt.zero_grad()
                loss.backward()
                opt.step()
        return pm.eval()

    # ── reported people ─────────────────────────────────────────────────────────────────────────
    rows, other = [], defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(test):
        st = remember(p["past"], want)
        own = evaluate(p["future"], st)
        row = {"base_ppl": own["base"][0], "base_acc": own["base"][1], "rows": int(st["y"].numel()), "sec_per_post": st["sec_per_post"],
               "mb": (st["keys"][pick["prob"][0]].numel() * 2 + st["y"].numel() * 4) / 1e6}      # prob read-out: keys + words
        for m in ("prob", "resid"):
            row[m + "_ppl"], row[m + "_acc"] = own[m]
        for k in (1, 2, 3):                                  # this person's memory in three other people's heads
            j = (i - k) % len(test)
            o = evaluate(test[j]["future"], st)
            for m in ("prob", "resid"):
                other[j][m].append(o[m][0] / o["base"][0])
        if i < a.general_people:
            g, r_ = evaluate(wiki, st), arc_acc(st)
            for m in ("prob", "resid"):
                row[m + "_wiki"], row[m + "_arc"] = g[m][0], r_[m]
        if i == 0:                                           # an empty memory = the base, through the same code
            empty = {"keys": {c: st["keys"][c][:0] for c in want}, "y": st["y"][:0], "dir": st["dir"][:0]}
            x, att = batch(p["future"][:4])
            _, out = predict(x, att, empty)
            res["empty_memory_vs_base_max_change"] = {m: float((out[m] - out["base"]).abs().max()) for m in ("prob", "resid")}
        del st
        row["ctx_ppl"], row["ctx_acc"], row["ctx_tokens"] = context(p)
        pm = learn_lora(p)
        row["lora_ppl"], row["lora_acc"] = evaluate(p["future"], lm=pm)["base"]
        if i < a.general_people:
            row["lora_wiki"], row["lora_arc"] = evaluate(wiki, lm=pm)["base"][0], arc_acc(lm=pm)["base"]
        pm.unload()
        rows.append(row)
        print(f"  person {i}: base {row['base_ppl']:.1f} prob {row['prob_ppl']:.1f} resid {row['resid_ppl']:.1f} "
              f"context {row['ctx_ppl']:.1f} lora {row['lora_ppl']:.1f} ({row['rows']} rows)", flush=True)
    for j, r in enumerate(rows):
        for m in ("prob", "resid"):
            r[m + "_other"] = sum(other[j][m]) / len(other[j][m])
    mean = lambda k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows))
    rel = lambda k: round(sum(r[k] / r["base_ppl"] for r in rows) / len(rows), 4)
    pct = lambda f: round(100 * sum(map(f, rows)) / len(rows), 1)
    res["settings"] = {m: {"keys": name(pick[m][0]), "tau": pick[m][1][0], "c": pick[m][1][1],
                           ("lam" if m == "prob" else "strength"): pick[m][1][2]} for m in pick}
    res["lora_lr"] = a.lora_lr
    res["test"] = {
        "future_ppl": {k: round(mean(k + "_ppl"), 2) for k in ("base", "prob", "resid", "ctx", "lora")},
        "future_ppl_ratio_to_base": {"own_memory_prob": rel("prob_ppl"), "own_memory_resid": rel("resid_ppl"),
                                     "other_persons_memory_prob": round(mean("prob_other"), 4),
                                     "other_persons_memory_resid": round(mean("resid_other"), 4),
                                     "context": rel("ctx_ppl"), "lora": rel("lora_ppl")},
        "next_word_accuracy_pct": {k: round(mean(k + "_acc"), 2) for k in ("base", "prob", "resid", "ctx", "lora")},
        "people_pct": {m: {"own_better_than_base": pct(lambda r: r[m + "_ppl"] < r["base_ppl"]),
                           "own_better_than_other": pct(lambda r: r[m + "_ppl"] / r["base_ppl"] < r[m + "_other"]),
                           "own_better_than_lora": pct(lambda r: r[m + "_ppl"] < r["lora_ppl"]),
                           "own_better_than_context": pct(lambda r: r[m + "_ppl"] < r["ctx_ppl"])} for m in ("prob", "resid")},
        "general_with_persons_layer_on": {
            "wiki_ppl": {"base": round(base_wiki, 2), "prob": round(mean("prob_wiki"), 2), "resid": round(mean("resid_wiki"), 2),
                         "lora": round(mean("lora_wiki"), 2)},
            "arc_pct": {"base": base_arc, "prob": round(mean("prob_arc"), 1), "resid": round(mean("resid_arc"), 1),
                        "lora": round(mean("lora_arc"), 1)}},
        "context_tokens_pasted": round(mean("ctx_tokens")),
        "seconds_to_learn_one_post": round(mean("sec_per_post"), 4),
        "rows_per_person": round(mean("rows")), "megabytes_per_person": round(mean("mb"), 1)}
    res["per_person"] = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    print(json.dumps({k: res[k] for k in ("settings", "empty_memory_vs_base_max_change", "test")}, indent=1), flush=True)
    (HERE / "results" / ("rows_episodic_smoke.json" if a.smoke else "rows_episodic.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
