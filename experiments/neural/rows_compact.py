"""rows_compact.py — how small can a person's lifetime memory be before it stops helping?

rows_stream: a memory row per word a person wrote (key = the network's own state, value = the word that came)
adds to the context window: -3.8% perplexity on future posts over a 512-token window, for 100% of people.
But a row is 5,762 bytes (three layers of states in 16-bit floats): ~131 MB per person for 200 short posts.
A second brain that never forgets cannot cost that much per page. Two ways to shrink it, both measured:

  smaller keys   one layer instead of three; the main directions of the states in general text (PCA fitted on
                 WikiText, shared by everyone) at 256 / 64 / 32 numbers; 8-bit numbers; one bit per direction
  fewer rows     keep a row only if the word SURPRISED the network when it was read (what the base already
                 predicts needs no memory). The surprise threshold comes from separate people, so writing stays
                 one pass. Against keeping the same share of rows at random: is it surprise, or just count?

Same 40 people, same future posts, same 512-token window as rows_stream. For every variant the firing
settings (tau, c, lam) are picked on 8 separate people, keeping WikiText within 1%.
Measure  perplexity vs the window alone with own memory and with another person's memory, bytes per person,
         share of the full memory's gain that is kept, WikiText with the memory on
Pass     a memory at least 20x smaller keeps at least 80% of the gain, another person's memory still does not
         help, no damage
Kill     the gain falls in step with the bytes
Saves results/rows_compact.json.
Run (Kaggle GPU, internet on): rows_compact.py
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
LAYERS = (22, 27, 31)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--taus", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--cs", default="0.01,0.1,1")
    ap.add_argument("--lams", default="0.1,0.2,0.4")
    ap.add_argument("--keeps", default="0.5,0.25,0.1", help="share of rows kept (most surprising, or at random)")
    ap.add_argument("--topk", type=int, default=32)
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
        tune, test, a.general_people = tune[:2], test[:3], 1
        a.taus, a.cs, a.lams = "0.05,0.1", "0.01,0.1", "0.2"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    D = model.config.hidden_size
    ids_of = lambda text: tok(text, add_special_tokens=False)["input_ids"][:a.tokens]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    for p in tune + test:
        p["past_ids"] = [s for s in map(ids_of, p["past"]) if len(s) > 1]
        p["future_ids"] = [s for s in map(ids_of, p["future"]) if len(s) > 1]
        if a.smoke:
            p["past_ids"], p["future_ids"] = p["past_ids"][-40:], p["future_ids"][:8]
    print(f"people: {len(tune)} for settings, {len(test)} reported", flush=True)

    def prefix(posts, ctx):
        """The most recent posts that fit in the window, oldest first."""
        pre = []
        for ids in reversed(posts):
            if len(pre) + len(ids) + len(sep) > ctx:
                break
            pre = ids + sep + pre
        return pre

    @torch.no_grad()
    def run(pre, seqs):
        """Posts read after the same window. -> the words that came, the log-probability of each, the states (per layer)."""
        Lp, m = len(pre), max(map(len, seqs))
        x = torch.tensor([pre + s + [0] * (m - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * (Lp + len(s)) + [0] * (m - len(s)) for s in seqs], device=dev)
        out = model(input_ids=x, attention_mask=att, output_hidden_states=True)
        keep = att[:, Lp + 1:].bool()
        y = x[:, Lp + 1:][keep]
        lp_y = torch.log_softmax(out.logits[:, Lp:-1].float()[keep], -1).gather(1, y[:, None]).squeeze(1)
        return y, lp_y, [out.hidden_states[l + 1][:, Lp:-1][keep].float() for l in LAYERS]

    text_of = lambda split, n: [s for s in map(ids_of, [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
                                                         if len(t.split()) > 30][:n]) if len(s) > 1]
    general, wiki = text_of("train", 200), text_of("test", 60)

    # where states sit in general text (shared by everyone), and their main directions
    Z = [[] for _ in LAYERS]
    for i in range(0, len(general), 8):
        for z, part in zip(Z, run([], general[i:i + 8])[2]):
            z.append(part)
    Z = [torch.cat(z) for z in Z]
    mu = [z.mean(0) for z in Z]
    sd = [z.var(0, unbiased=False).clamp_min(1e-8).sqrt() for z in Z]

    def key(parts):
        """The full key: each layer's state centred, scaled, unit length; layers side by side."""
        return (torch.cat([F.normalize((z - m_) / s_, dim=-1) for z, m_, s_ in zip(parts, mu, sd)], -1) / math.sqrt(len(LAYERS))).half()

    G = key(Z).float()
    centre = G.mean(0)
    evals, evecs = torch.linalg.eigh((G - centre).T @ (G - centre) / G.shape[0])
    V = evecs.flip(-1)[:, :256].contiguous()                     # largest first
    spread = evals.flip(-1).clamp_min(0)
    explained = {d: round(float(spread[:d].sum() / spread.sum()), 4) for d in (32, 64, 256)}
    print(f"general text: {G.shape[0]} states; share of their spread in the first 32 / 64 / 256 directions: {explained}", flush=True)
    del Z, G

    pca = lambda X, d: F.normalize((X.float() - centre) @ V[:, :d], dim=-1)
    int8 = lambda v: F.normalize(torch.round(v / v.abs().amax(-1, keepdim=True) * 127), dim=-1)       # what 8-bit numbers keep
    bits = lambda v: torch.sign(v) / math.sqrt(v.shape[-1])                                             # what one bit per number keeps
    for_bits = lambda v: v / (v.abs().sum(-1, keepdim=True) / math.sqrt(v.shape[-1]))                   # an identical row scores 1
    same = lambda f: (f, f)
    KEYS = {   # name: (what is stored, what the present moment is compared as, bytes per key)
        "three_layers_fp16": (*same(lambda X: X), 3 * D * 2),
        "layer27_fp16": (*same(lambda X: X[:, D:2 * D] * math.sqrt(3)), D * 2),
        "pca256_fp16": (*same(lambda X: pca(X, 256).half()), 512),
        "pca64_fp16": (*same(lambda X: pca(X, 64).half()), 128),
        "pca32_fp16": (*same(lambda X: pca(X, 32).half()), 64),
        "pca64_int8": (lambda X: int8(pca(X, 64)).half(), lambda X: pca(X, 64).half(), 64),
        "pca256_1bit": (lambda X: bits(pca(X, 256)).half(), lambda X: for_bits(pca(X, 256)).half(), 32),
    }
    keeps = [float(v) for v in a.keeps.split(",")]
    combos = [(k, "all", 1.0) for k in KEYS]
    combos += [("three_layers_fp16", rule, f) for rule in ("surprising", "random") for f in keeps]
    combos += [(k, "surprising", f) for k in ("pca64_int8", "pca256_1bit") for f in keeps[1:]]
    cname = lambda c: f"{c[0]}|{c[1]}|{c[2]}"
    thr = {}

    def live(p, seed):
        """Write the past (each post read with the recent ones in the window: a row per word), then read the future."""
        t0, K, Y, S, posts = time.time(), [], [], [], p["past_ids"]
        for j, post in enumerate(posts):
            y, lp_y, parts = run(prefix(posts[:j], a.ctx), [post])
            K.append(key(parts))
            Y.append(y)
            S.append(-lp_y)                                      # how much each word surprised the network
        st = {"K": torch.cat(K), "y": torch.cat(Y), "sur": torch.cat(S), "seed": seed, "sec": (time.time() - t0) / max(len(posts), 1)}
        return st, moments(prefix(posts, a.ctx), p["future_ids"], 4)

    def moments(pre, seqs, bs):
        Q, Y, Lq = [], [], []
        for i in range(0, len(seqs), bs):
            y, lp_y, parts = run(pre, seqs[i:i + bs])
            Q.append(key(parts))
            Y.append(y)
            Lq.append(lp_y)
        return {"Q": torch.cat(Q), "y": torch.cat(Y), "lp": torch.cat(Lq)}

    def kept(st, rule, f):
        if rule == "surprising":
            return st["sur"] >= thr[f]
        g = torch.Generator().manual_seed(st["seed"])
        return (torch.rand(st["y"].numel(), generator=g) < f).to(dev)

    def hits(combo, st, q):
        """The rows this memory fires for these moments -> closeness, whether each row's word is the word that came, rows kept."""
        name, rule, f = combo
        K, y = st["K"], st["y"]
        if rule != "all":
            m = kept(st, rule, f)
            K, y = K[m], y[m]
        K, Q = KEYS[name][0](K), KEYS[name][1](q["Q"])
        k, S, I = min(a.topk, K.shape[0]), [], []
        for i in range(0, Q.shape[0], 2048):
            s, idx = (Q[i:i + 2048] @ K.T).topk(k, -1)
            S.append(s.float())
            I.append(idx)
        s, idx = torch.cat(S), torch.cat(I)
        return s, (y[idx] == q["y"][:, None]).float(), int(K.shape[0])

    def nll(lp_y, s, match, tau, c, lam):
        f = torch.exp((s - 1) / tau)
        mass = f.sum(-1, keepdim=True)
        l = lam * mass / (c + mass)
        vote = l * (f * match).sum(-1, keepdim=True) / mass.clamp_min(1e-30)
        return float(-torch.logaddexp(lp_y[:, None] + torch.log1p(-l), vote.log()).sum())

    ratio = lambda q, s, match, g: math.exp((nll(q["lp"], s, match, *g) + float(q["lp"].sum())) / q["y"].numel())

    # ── settings on separate people ─────────────────────────────────────────────────────────────
    t0 = time.time()
    with torch.no_grad():
        wq = moments([], wiki, 8)
        T = []
        for n, p in enumerate(tune):
            T.append(live(p, n))
            print(f"settings person {n}: {int(T[-1][0]['y'].numel())} rows, {time.time() - t0:.0f} s", flush=True)
        pooled = torch.cat([st["sur"] for st, _ in T])
        thr.update({f: float(torch.quantile(pooled, 1 - f)) for f in keeps})
        print("surprise thresholds (nats) by share of rows kept:", {f: round(v, 3) for f, v in thr.items()}, flush=True)
        grid = [(t, c, l) for t in map(float, a.taus.split(",")) for c in map(float, a.cs.split(",")) for l in map(float, a.lams.split(","))]
        pick, res = {}, {"model": a.model, "window": a.ctx, "people": len(test), "topk": a.topk,
                         "pca_spread_explained": explained, "surprise_thresholds_nats": {str(f): round(v, 4) for f, v in thr.items()}, "settings": {}}
        for combo in combos:
            acc = defaultdict(lambda: [0.0, 0.0])
            for st, q in T:
                for which, qq in enumerate((q, wq)):
                    s, match, _ = hits(combo, st, qq)
                    for g in grid:
                        acc[g][which] += ratio(qq, s, match, g) / len(T)
            safe = [g for g in grid if acc[g][1] <= 1.01]
            best = min(safe or grid, key=lambda g: acc[g][0])
            pick[combo] = best
            res["settings"][cname(combo)] = {"tau": best[0], "c": best[1], "lam": best[2], "future_ppl_vs_window": round(acc[best][0], 4),
                                             "wiki_ppl_ratio": round(acc[best][1], 4), "kept_wikitext_within_1pct": bool(safe)}
            print(f"settings {cname(combo)}: {res['settings'][cname(combo)]} ({time.time() - t0:.0f} s)", flush=True)

        # ── reported people ─────────────────────────────────────────────────────────────────────
        prev = T[-1][0]                                          # "another person" for the first reported person
        del T
        rows = []
        for i, p in enumerate(test):
            st, q = live(p, 100 + i)
            r = {"rows": int(st["y"].numel()), "sec": st["sec"]}
            for combo in combos:
                c_, g = cname(combo), pick[combo]
                s, match, r[c_, "kept"] = hits(combo, st, q)
                r[c_, "own"] = ratio(q, s, match, g)
                s, match, _ = hits(combo, prev, q)
                r[c_, "other"] = ratio(q, s, match, g)
                if i < a.general_people:
                    s, match, _ = hits(combo, st, wq)
                    r[c_, "wiki"] = ratio(wq, s, match, g)
            prev = st
            rows.append(r)
            full, small = cname(combos[0]), cname(("pca64_int8", "all", 1.0))
            print(f"  person {i} ({time.time() - t0:.0f} s): {r['rows']} rows | full memory {r[full, 'own']:.4f} (other {r[full, 'other']:.4f}) "
                  f"| 64 bytes a row {r[small, 'own']:.4f} (other {r[small, 'other']:.4f})", flush=True)
    mean = lambda k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows))
    full_gain = 1 - mean((cname(combos[0]), "own"))
    full_bytes = mean((cname(combos[0]), "kept")) * (KEYS[combos[0][0]][2] + 2)
    res["rows_per_person"], res["seconds_to_learn_one_post"] = round(mean("rows")), round(mean("sec"), 3)
    res["test"] = {}
    for combo in combos:
        c_, per_row = cname(combo), KEYS[combo[0]][2] + 2        # the key and the word (2 bytes)
        size = mean((c_, "kept")) * per_row
        res["test"][c_] = {
            "bytes_per_row": per_row, "rows_kept_pct": round(100 * mean((c_, "kept")) / mean("rows"), 1),
            "megabytes_per_person": round(size / 1e6, 3), "times_smaller_than_full": round(full_bytes / max(size, 1), 1),
            "ppl_ratio_to_window_alone": {"own_memory": round(mean((c_, "own")), 4), "another_persons_memory": round(mean((c_, "other")), 4)},
            "share_of_full_gain_kept_pct": round(100 * (1 - mean((c_, "own"))) / full_gain, 1),
            "people_pct": {"memory_improves_on_window": round(100 * sum(r[c_, "own"] < 1 for r in rows) / len(rows), 1),
                           "own_better_than_another_persons": round(100 * sum(r[c_, "own"] < r[c_, "other"] for r in rows) / len(rows), 1)},
            "wiki_ppl_ratio_with_memory_on": round(mean((c_, "wiki")), 4)}
    res["per_person"] = [{(k if isinstance(k, str) else f"{k[0]}|{k[1]}"): round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    print(json.dumps({k: res[k] for k in ("rows_per_person", "seconds_to_learn_one_post", "test")}, indent=1), flush=True)
    (HERE / "results" / ("rows_compact_smoke.json" if a.smoke else "rows_compact.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
