"""rows_recall.py — the memory decides what the window holds: recall from a whole life, read by attention.

Measured so far on the same 40 people's future posts (perplexity vs the frozen base):
  per-person LoRA -6.4%, state-keyed memory rows -6.5%, the most recent posts in a 2,048-token window -16.8%,
  window + rows -18.8%. Attention over the person's actual text is the strongest learner, but a window only
  holds the most RECENT text. The rows cover the whole life. Here the rows choose the text:

  write    as rows_stream: every post is read live with the recent posts in the window; each word leaves a row
           (the network's state, the word that came, which post it was in). One forward pass.
  recall   the first 32 words of a new post are read; the rows that fire (or the post whose average state is
           closest) say which past posts this moment resembles; those posts go into the window (same window
           size), next to the most recent ones. The rest of the post is then read.
  rows     the fired rows also vote for the next word, as before.

Scored on the words AFTER the first 32 of each future post, for windows of 512 and 2,048 tokens:
  recent                 the window holds the most recent posts (what an LLM does)
  recalled               the window holds recalled posts (+ recent ones, by the share picked on separate people)
  recalled + rows        and the rows vote
  random older posts     same share, random instead of recalled: is it relevance, or just more of the person?
  another person's posts recalled by the same mechanism from someone else's life: kill test
Pass     recalled clearly below recent for most people, and below random / another person's
Kill     recalled is no better than random older posts
Saves results/rows_recall.json.
Run (Kaggle GPU, internet on): rows_recall.py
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
    ap.add_argument("--keys", default="22+27+31")
    ap.add_argument("--tau", type=float, default=0.05)           # rows_stream's measured settings
    ap.add_argument("--c", type=float, default=0.01)
    ap.add_argument("--lams", default="0.05,0.1,0.2")
    ap.add_argument("--shares", default="0.5,1.0", help="part of the window given to recalled posts")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--probe", type=int, default=32)
    ap.add_argument("--ctx", default="512,2048")
    ap.add_argument("--people", type=int, default=40)
    ap.add_argument("--settings-people", type=int, default=8)
    ap.add_argument("--general-people", type=int, default=8)
    ap.add_argument("--min-posts", type=int, default=80)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    ppl_all = people(a.people + a.settings_people, a.min_posts, random.Random(11))      # the same people as before
    tune, test = ppl_all[:a.settings_people], ppl_all[a.settings_people:]
    if a.smoke:
        tune, test, a.general_people, a.ctx = tune[:2], test[:3], 1, "512"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = tuple(int(x) for x in a.keys.split("+"))
    ctxs, lams, shares, P = [int(v) for v in a.ctx.split(",")], [float(v) for v in a.lams.split(",")], [float(v) for v in a.shares.split(",")], a.probe
    ids_of = lambda text: tok(text, add_special_tokens=False)["input_ids"][:a.tokens]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    for p in tune + test:
        p["past_ids"] = [s for s in map(ids_of, p["past"]) if len(s) > 1]
        p["future_ids"] = [s for s in map(ids_of, p["future"]) if len(s) >= P + 2]
        if a.smoke:
            p["past_ids"], p["future_ids"] = p["past_ids"][-60:], p["future_ids"][:8]
    print(f"people: {len(tune)} for settings, {len(test)} reported", flush=True)

    def fit(posts, budget, order, stop):
        """Posts (indices, in the given order of preference) that fit in the budget."""
        chosen, used = [], 0
        for j in order:
            n = len(posts[j]) + len(sep)
            if used + n > budget:
                if stop:
                    break
                continue
            chosen.append(j)
            used += n
        return chosen

    def join(posts, idxs):
        out = []
        for j in sorted(idxs):                                   # oldest first
            out += posts[j] + sep
        return out

    recent = lambda posts, budget: fit(posts, budget, range(len(posts) - 1, -1, -1), True)
    mu, sd = {}, {}

    def kz(hs, rows):
        """Keys from the states at the given positions ((n, d) per layer): centred, unit length, layers together."""
        parts = [F.normalize((rows(hs[l + 1]).float() - mu[l]) / sd[l], dim=-1) for l in cfg]
        return (torch.cat(parts, -1) / math.sqrt(len(cfg))).half()

    @torch.no_grad()
    def read1(pre, post, states=True):
        x = torch.tensor([pre + post], device=dev)
        out = model(input_ids=x, output_hidden_states=states)
        return x[0], out.logits[0].float(), out.hidden_states

    general = [s for s in map(ids_of, [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t.split()) > 30][:200]) if len(s) > 1]
    wiki = [s for s in map(ids_of, [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t.split()) > 30][:60]) if len(s) > 1]
    with torch.no_grad():                                        # where states sit in general text (shared by everyone)
        tot, sq, cnt = defaultdict(float), defaultdict(float), 0
        for s in general:
            _, _, hs = read1([], s)
            for l in cfg:
                z = hs[l + 1][0].float()
                tot[l], sq[l] = tot[l] + z.sum(0), sq[l] + (z * z).sum(0)
            cnt += len(s)
        for l in cfg:
            mu[l] = tot[l] / cnt
            sd[l] = (sq[l] / cnt - mu[l] ** 2).clamp_min(1e-8).sqrt()

    @torch.no_grad()
    def write(posts, C):
        """Posts in time order, each read with the recent ones in the window (4 at a time): a row per word."""
        t0, K, Y, Pi = time.time(), [], [], []
        for i in range(0, len(posts), 4):
            js = list(range(i, min(i + 4, len(posts))))
            pres = [join(posts, recent(posts[:j], C)) for j in js]
            Lm, m = max(map(len, pres)), max(len(posts[j]) for j in js)
            x = torch.tensor([[0] * (Lm - len(pr)) + pr + posts[j] + [0] * (m - len(posts[j])) for pr, j in zip(pres, js)], device=dev)
            att = torch.tensor([[0] * (Lm - len(pr)) + [1] * (len(pr) + len(posts[j])) + [0] * (m - len(posts[j])) for pr, j in zip(pres, js)], device=dev)
            hs = model(input_ids=x, attention_mask=att, output_hidden_states=True).hidden_states
            keep = att[:, Lm + 1:].bool()
            K.append(kz(hs, lambda h: h[:, Lm:-1][keep]))
            Y.append(x[:, Lm + 1:][keep])
            Pi.append(torch.tensor(js, device=dev)[:, None].expand_as(keep)[keep])
        st = {"keys": torch.cat(K), "y": torch.cat(Y), "post": torch.cat(Pi), "posts": posts, "sec_per_post": (time.time() - t0) / max(len(posts), 1)}
        doc = torch.zeros(len(posts), st["keys"].shape[1], device=dev).index_add_(0, st["post"], st["keys"].float())
        st["doc"] = F.normalize(doc, dim=-1)                     # each post's average state
        return st

    def search(q, keys):
        s, idx = (q @ keys.T).topk(min(a.topk, keys.shape[0]), -1)
        return s.float(), idx

    def rank(qp, st, how):
        """Past posts, most like the present moment first."""
        if how == "rows":                                        # the posts whose rows fire
            s, idx = search(qp, st["keys"])
            score = torch.zeros(len(st["posts"]), device=dev).index_add_(0, st["post"][idx].flatten(), torch.exp((s - 1) / a.tau).flatten())
        else:                                                    # the posts whose average state is closest
            score = F.normalize(qp.float().mean(0), dim=-1) @ st["doc"].T
        return score.argsort(descending=True).tolist()

    def vote_nll(lp_y, s, match, lam):
        f = torch.exp((s - 1) / a.tau)
        mass = f.sum(-1, keepdim=True)
        l = lam * mass / (a.c + mass)
        v = l * (f * match).sum(-1, keepdim=True) / mass.clamp_min(1e-30)
        return float(-torch.logaddexp(lp_y[:, None] + torch.log1p(-l), v.log()).sum())

    def score(pre, post, st=None, start=P):
        """Read the post after this window. -> words scored, nll, {lam: nll with the rows voting}, keys of the first words."""
        x, logits, hs = read1(pre, post, True)
        Lp, T = len(pre), len(pre) + len(post)
        y = x[Lp + start:]
        lp_y = torch.log_softmax(logits[Lp + start - 1:T - 1], -1).gather(1, y[:, None]).squeeze(1)
        out = {"n": int(y.numel()), "nll": float(-lp_y.sum()), "probe": kz(hs, lambda h: h[0, Lp:Lp + P])}
        if st is not None:
            s, idx = search(kz(hs, lambda h: h[0, Lp + start - 1:T - 1]), st["keys"])
            match = (st["y"][idx] == y[:, None]).float()
            out["mem"] = {lam: vote_nll(lp_y, s, match, lam) for lam in lams}
        return out

    def window(st, C, share, order, src=None):
        """Recalled posts (from this store, or from another person's) in `share` of the window, recent ones in the rest."""
        posts = st["posts"]
        R = recent(posts, C - int(C * share))
        src = src or st
        taken = set(R) if src is st else set()
        Q = fit(src["posts"], int(C * share), [j for j in order if j not in taken][:60], False)
        return join(src["posts"], Q) + join(posts, R)

    variants = [(how, sh) for how in ("rows", "mean") for sh in shares]
    pick, res = {}, {"model": a.model, "people": len(test), "probe_words": P, "keys": a.keys, "tau": a.tau, "c": a.c, "sweep": {}}
    t0 = time.time()

    # ── settings on separate people: how to recall, how much of the window, how strongly the rows vote ──
    for C in ctxs:
        acc = defaultdict(float)
        for pn, p in enumerate(tune):
            st = write(p["past_ids"], C)
            if a.smoke and pn == 0:                              # rows written four posts at a time = one at a time
                j = min(5, len(p["past_ids"]) - 1)
                pre = join(p["past_ids"], recent(p["past_ids"][:j], C))
                _, _, hs = read1(pre, p["past_ids"][j])
                one = kz(hs, lambda h: h[0, len(pre):-1])
                gap = float((one.float() - st["keys"][st["post"] == j].float()).abs().max())
                print("  write check, largest key difference:", gap, flush=True)
                assert gap < 0.05, "rows written in a batch differ from rows written one post at a time"
            tot = defaultdict(float)
            pre_recent = join(p["past_ids"], recent(p["past_ids"], C))
            with torch.no_grad():
                for post in p["future_ids"]:
                    r = score(pre_recent, post)
                    tot["n"] += r["n"]
                    tot["recent"] += r["nll"]
                    for how, sh in variants:
                        v = score(window(st, C, sh, rank(r["probe"], st, how)), post, st)
                        tot[how, sh] += v["nll"]
                        for lam in lams:
                            tot[how, sh, lam] += v["mem"][lam]
            for k_ in tot:
                if k_ not in ("n", "recent"):
                    acc[k_] += math.exp((tot[k_] - tot["recent"]) / tot["n"]) / len(tune)
            print(f"settings window {C} person {pn}: {int(st['y'].numel())} rows, {time.time() - t0:.0f} s", flush=True)
            del st
        best = min(variants, key=lambda v: acc[v])
        lam = min(lams, key=lambda l: acc[best[0], best[1], l])
        pick[C] = (best[0], best[1], lam)
        res["sweep"][str(C)] = {"picked": {"recall_by": best[0], "share_of_window_recalled": best[1], "lam": lam},
                                "ppl_vs_recent_window": {f"{how}_share{sh}": round(acc[how, sh], 4) for how, sh in variants},
                                "with_rows_voting": {f"{how}_share{sh}_lam{l}": round(acc[how, sh, l], 4) for how, sh in variants for l in lams}}
        print(f"window {C}:", json.dumps(res["sweep"][str(C)], indent=1), flush=True)

    # ── reported people ─────────────────────────────────────────────────────────────────────────
    with torch.no_grad():
        prev = {C: write(tune[-1]["past_ids"], C) for C in ctxs}       # "another person" for the first reported person
        rows = []
        for i, p in enumerate(test):
            r, rng = defaultdict(float), random.Random(i)
            for post in p["future_ids"]:
                x, logits, _ = read1([], post, False)
                r["base"] += float(F.cross_entropy(logits[P - 1:-1], x[P:], reduction="sum"))
                r["n"] += len(post) - P
            for C in ctxs:
                how, sh, lam = pick[C]
                st = write(p["past_ids"], C)
                pre_recent = join(p["past_ids"], recent(p["past_ids"], C))
                for post in p["future_ids"]:
                    v = score(pre_recent, post, st)
                    r[f"recent{C}"] += v["nll"]
                    r[f"recent_rows{C}"] += v["mem"][lam]
                    w = score(window(st, C, sh, rank(v["probe"], st, how)), post, st)
                    r[f"recalled{C}"] += w["nll"]
                    r[f"recalled_rows{C}"] += w["mem"][lam]
                    older = list(range(len(p["past_ids"])))
                    rng.shuffle(older)
                    r[f"random{C}"] += score(window(st, C, sh, older), post)["nll"]
                    r[f"other{C}"] += score(window(st, C, sh, rank(v["probe"], prev[C], how), prev[C]), post)["nll"]
                if i < a.general_people:                         # everyday text with the rows voting (no window)
                    wn = defaultdict(float)
                    for s in wiki:
                        v = score([], s, st, start=1)
                        wn["n"], wn["base"], wn["mem"] = wn["n"] + v["n"], wn["base"] + v["nll"], wn["mem"] + v["mem"][lam]
                    r[f"wiki{C}"] = math.exp((wn["mem"] - wn["base"]) / wn["n"])
                r[f"sec{C}"], r[f"rows{C}"] = st["sec_per_post"], int(st["y"].numel())
                prev[C] = st
            rows.append(r)
            print(f"  person {i} ({time.time() - t0:.0f} s): " + " | ".join(
                f"window {C}: recent {math.exp((r[f'recent{C}'] - r['base']) / r['n']):.3f} recalled {math.exp((r[f'recalled{C}'] - r['base']) / r['n']):.3f} "
                f"+rows {math.exp((r[f'recalled_rows{C}'] - r['base']) / r['n']):.3f} random {math.exp((r[f'random{C}'] - r['base']) / r['n']):.3f} "
                f"other {math.exp((r[f'other{C}'] - r['base']) / r['n']):.3f}" for C in ctxs), flush=True)
    rel = lambda k, to="base": round(sum(math.exp((r[k] - r[to]) / r["n"]) for r in rows) / len(rows), 4)
    pct = lambda k, k2: round(100 * sum(r[k] < r[k2] for r in rows) / len(rows), 1)
    res["test"] = {"base_ppl_on_scored_words": round(sum(math.exp(r["base"] / r["n"]) for r in rows) / len(rows), 2)}
    for C in ctxs:
        G = [r for r in rows if f"wiki{C}" in r]
        res["test"][f"window_{C}"] = {
            "setting": {"recall_by": pick[C][0], "share_of_window_recalled": pick[C][1], "lam": pick[C][2]},
            "ppl_ratio_to_base_without_window": {k: rel(f"{k}{C}") for k in ("recent", "recent_rows", "recalled", "recalled_rows", "random", "other")},
            "ppl_ratio_to_recent_window": {k: rel(f"{k}{C}", f"recent{C}") for k in ("recent_rows", "recalled", "recalled_rows", "random", "other")},
            "people_pct": {"recalled_better_than_recent": pct(f"recalled{C}", f"recent{C}"),
                           "recalled_better_than_random_older_posts": pct(f"recalled{C}", f"random{C}"),
                           "recalled_better_than_another_persons_posts": pct(f"recalled{C}", f"other{C}"),
                           "recalled_plus_rows_better_than_recent": pct(f"recalled_rows{C}", f"recent{C}"),
                           "recalled_plus_rows_better_than_recent_plus_rows": pct(f"recalled_rows{C}", f"recent_rows{C}")},
            "wiki_ppl_ratio_with_rows_voting": round(sum(r[f"wiki{C}"] for r in G) / max(len(G), 1), 4),
            "seconds_to_learn_one_post": round(sum(r[f"sec{C}"] for r in rows) / len(rows), 3),
            "rows_per_person": round(sum(r[f"rows{C}"] for r in rows) / len(rows))}
    res["per_person"] = [{k: round(v, 3) for k, v in r.items()} for r in rows]
    print(json.dumps(res["test"], indent=1), flush=True)
    (HERE / "results" / ("rows_recall_smoke.json" if a.smoke else "rows_recall.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
