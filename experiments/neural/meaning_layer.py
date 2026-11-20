"""meaning_layer.py — step A of converting the house into a factory: a meaning layer inside the network.

The user's breakthrough (2026-11-20) is an AI with its own language: everything it sees, in any human language,
lands in one meaning space it learns, thinks and remembers in, and it speaks out of that space like a translator,
low-resource languages included. Measured so far: the reader's own states are organised to predict the next word
(memory keyed on them told right from plausible at AUC 0.57), and an outside encoder put French questions near
English memories (82.6 vs 85.4 found) - but outside the network.

  base     JimsAI-1.7B v2 (SmolLM2-1.7B fine-tuned), frozen: its reading and speaking skill is kept
  layer    a new trained part that reads the network's own states (mean over a sentence's words at layers
           8 / 12 / 16 / 20, or all four together) and maps them to a 512-number meaning vector; it only READS
           the stream, so everything the network did before is unchanged by construction
  teach    sentence pairs that mean the same in two languages are pulled together, others pushed apart
           (contrastive; OPUS-100 English-French 50k and English-Yoruba ~9k pairs; experiment only, licence
           unknown, never shipped)
  test     held-out pairs never taught: does a sentence find its translation among 1,000 (English<->Yoruba,
           English<->French), and Igbo and Hausa<->English, languages it was NEVER taught (does the space carry to a
           low-resource language it has not seen?)
  against  the network's raw states with no meaning layer, and multilingual-e5-base (an outside encoder trained
           for exactly this on ~100 languages)
Which layer(s) to read is chosen on a validation part of the taught pairs, never on the test.
Pass   the meaning layer finds Yoruba<->English translations at least as well as multilingual-e5-base, and does
       better than the raw states on Igbo and Hausa, never taught
Kill   it does no better than the raw states on held-out Yoruba (it only memorised the taught pairs)
Run (Kaggle T4, internet on): meaning_layer.py --model /kaggle/jimsai-1b7-v2
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import live_train as L

LAYERS = (8, 12, 16, 20)


def pairs(config: str, split: str, n: int, seed: int = 0):
    from datasets import load_dataset
    a, b = config.split("-")
    rows = load_dataset("Helsinki-NLP/opus-100", config, split=split)["translation"]
    rows = [(r[a].strip(), r[b].strip()) for r in rows if 3 <= len(r[a].split()) <= 60 and 3 <= len(r[b].split()) <= 60]
    rows = [(x, y) if a == "en" else (y, x) for x, y in rows]           # always (English, other)
    random.Random(seed).shuffle(rows)
    seen, out = set(), []
    for x, y in rows:                                  # one pair per English sentence: retrieval needs unique targets
        if x.lower() not in seen and y.lower() not in seen:
            seen |= {x.lower(), y.lower()}
            out.append((x, y))
    return out[:n] if n else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--encoder", default="intfloat/multilingual-e5-base")
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--fr-train", type=int, default=50000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="smoke: tiny sizes")
    a = ap.parse_args()
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    if a.model.startswith("/") and not Path(a.model).exists():
        hits = glob.glob(f"/kaggle/input/**/{Path(a.model).name}/config.json", recursive=True)
        if hits:
            a.model = str(Path(hits[0]).parent)
    dev, t0 = "cuda", time.time()
    small = a.limit or 0

    # ---- data: taught pairs, held-out pairs, and a language never taught
    yo = pairs("en-yo", "train", 0)
    fr_test = pairs("en-fr", "test", a.test)
    ig_test, ha_test = pairs("en-ig", "test", a.test), pairs("en-ha", "test", a.test)
    yo_test, yo_rest = yo[:a.test], yo[a.test:]
    fr_rest = pairs("en-fr", "train", small * 5 or a.fr_train, seed=1)
    taught = [(x, y, "yo") for x, y in (yo_rest[:small] if small else yo_rest)] + [(x, y, "fr") for x, y in fr_rest]
    if small:
        yo_test, fr_test, ig_test, ha_test = yo_test[:small], fr_test[:small], ig_test[:small], ha_test[:small]
    random.Random(2).shuffle(taught)
    n_val = max(len(taught) // 20, 50)
    val, train = taught[:n_val], taught[n_val:]
    print(f"taught {len(train)} pairs (+{len(val)} for choosing), test: yo {len(yo_test)}, fr {len(fr_test)}, ig {len(ig_test)}, ha {len(ha_test)} "
          f"| {sum(l == 'yo' for *_, l in train)} Yoruba pairs", flush=True)

    # ---- the network's own states for every sentence (read once; the network is never changed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).to(dev).eval()

    @torch.no_grad()
    def read(texts: list[str]) -> torch.Tensor:
        """-> [n, len(LAYERS), d]: each sentence's mean state at each layer."""
        out = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for b in range(0, len(order), 64):
            part = [texts[i] for i in order[b:b + 64]]
            x = tok(part, return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
            hs = lm(**x, output_hidden_states=True).hidden_states
            m = x["attention_mask"][..., None].float()
            out.append(torch.stack([(hs[l + 1].float() * m).sum(1) / m.sum(1) for l in LAYERS], 1).half().cpu())
        z = torch.cat(out)
        back = torch.empty_like(z)
        back[torch.tensor(order)] = z
        return back

    sets = {"train": train, "val": val, "yo": [(x, y, "yo") for x, y in yo_test], "fr": [(x, y, "fr") for x, y in fr_test],
            "ig": [(x, y, "ig") for x, y in ig_test], "ha": [(x, y, "ha") for x, y in ha_test]}
    S = {k: (read([x for x, *_ in v]), read([y for _, y, _ in v])) for k, v in sets.items()}
    print(f"states read in {(time.time() - t0) / 60:.1f} min", flush=True)
    allz = torch.cat([S["train"][0], S["train"][1]]).float()
    mu, sd = allz.mean(0), allz.std(0) + 1e-4                       # per layer, per dimension
    norm = lambda z: ((z.float() - mu.to(z.device)) / sd.to(z.device))

    def p_at_1(A: torch.Tensor, B: torch.Tensor) -> tuple[float, float]:
        A, B = F.normalize(A.float(), dim=-1), F.normalize(B.float(), dim=-1)
        s = A @ B.T
        idx = torch.arange(len(A))
        return float((s.argmax(1) == idx).float().mean()), float((s.argmax(0) == idx).float().mean())

    # ---- the meaning layer
    class Meaning(torch.nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers
            d = lm.config.hidden_size * len(layers)
            self.net = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 512))

        def forward(self, z):
            return F.normalize(self.net(norm(z)[:, self.layers].flatten(1)), dim=-1)

    def teach(layers) -> Meaning:
        torch.manual_seed(0)
        m = Meaning(layers).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.01)
        X, Y = S["train"]
        n, bs = len(X), 512
        for ep in range(a.epochs):
            perm = torch.randperm(n)
            for b in range(0, n - bs + 1, bs):
                i = perm[b:b + bs]
                u, v = m(X[i].to(dev)), m(Y[i].to(dev))
                s = u @ v.T / 0.05
                lab = torch.arange(len(i), device=dev)
                loss = (F.cross_entropy(s, lab) + F.cross_entropy(s.T, lab)) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
        return m.eval()

    @torch.no_grad()
    def embed(m, z):
        return torch.cat([m(z[b:b + 1024].to(dev)).cpu() for b in range(0, len(z), 1024)])

    res = {"model": a.model, "taught_pairs": len(train), "taught_yoruba_pairs": sum(l == "yo" for *_, l in train),
           "test_sizes": {k: len(sets[k]) for k in ("yo", "fr", "ig", "ha")}, "candidates": "each test sentence among all test sentences of its set",
           "unchanged_network": "the meaning layer only reads the network's states; the network's outputs are untouched by construction"}
    # raw states: no meaning layer (each layer alone, standardised)
    res["raw_states"] = {f"layer{l}": {k: p_at_1(norm(S[k][0])[:, j], norm(S[k][1])[:, j]) for k in ("val", "yo", "fr", "ig", "ha")}
                         for j, l in enumerate(LAYERS)}
    # meaning layer: which layers to read, chosen on the validation pairs
    choices = {f"layer{l}": [j] for j, l in enumerate(LAYERS)} | {"all_four": list(range(len(LAYERS)))}
    trained, val_score = {}, {}
    for name, cols in choices.items():
        m = teach(cols)
        trained[name] = m
        val_score[name] = sum(p_at_1(embed(m, S["val"][0]), embed(m, S["val"][1])))
        print(f"  meaning layer reading {name}: validation P@1 (both ways) {val_score[name] / 2:.3f}", flush=True)
    best = max(val_score, key=val_score.get)
    m = trained[best]
    res["meaning_layer"] = {"reads": best, "validation_p_at_1": {k: round(v / 2, 4) for k, v in val_score.items()},
                            **{k: p_at_1(embed(m, S[k][0]), embed(m, S[k][1])) for k in ("yo", "fr", "ig", "ha")}}
    best_raw = max(res["raw_states"], key=lambda k: sum(res["raw_states"][k]["val"]))
    res["raw_states_best_on_validation"] = best_raw

    # outside encoder for comparison
    del lm
    torch.cuda.empty_cache()
    etok, enc = AutoTokenizer.from_pretrained(a.encoder), AutoModel.from_pretrained(a.encoder, torch_dtype=torch.float16).to(dev).eval()

    @torch.no_grad()
    def e5(texts):
        out = []
        for b in range(0, len(texts), 128):
            x = etok([f"query: {t}" for t in texts[b:b + 128]], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            h, mm = enc(**x).last_hidden_state.float(), x["attention_mask"][..., None].float()
            out.append(((h * mm).sum(1) / mm.sum(1)).cpu())
        return torch.cat(out)
    res["multilingual_e5_base"] = {k: p_at_1(e5([x for x, *_ in sets[k]]), e5([y for _, y, _ in sets[k]])) for k in ("yo", "fr", "ig", "ha")}

    r = lambda t: [round(v, 4) for v in t]
    for key in ("meaning_layer", "multilingual_e5_base"):
        for k in ("yo", "fr", "ig", "ha"):
            res[key][k] = r(res[key][k])
    for l in res["raw_states"]:
        for k in res["raw_states"][l]:
            res["raw_states"][l][k] = r(res["raw_states"][l][k])
    res["note"] = "each pair: [English finds the other language, the other language finds English], share right of the test set"
    res["minutes"] = round((time.time() - t0) / 60, 1)
    print(json.dumps(res, indent=1), flush=True)
    (L.RESULTS / f"meaning_layer{'_smoke' if small else ''}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    torch.save({"reads": best, "layers": [LAYERS[j] for j in choices[best]], "state": m.state_dict(), "mu": mu, "sd": sd},
               Path("/kaggle/working") / "meaning_layer.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
