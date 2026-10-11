"""transfer_test.py — learn a very low-resource language as a separate row table on the English base.

From scratch, 0.47M words of Nigerian Pidgin are too few for MLM - JimsAI (perplexity 253
vs counts 175, drawers 145). Pidgin is English-lexified, so: keep the 16M-word English base
frozen, add a separate row table (same addresses, starts at zero), and let only that table
learn the Pidgin stream in one live pass. Then delete the table.

Measured on IDENTICAL tokens (English vocabulary, in-vocabulary Pidgin held-out tokens):
  zero-shot base        English base, no Pidgin learning
  + Pidgin table        base + language rows learned live (core and base frozen)
  counts / drawers      built from the same Pidgin stream, scored on the same tokens
English held-out perplexity with the table on (interference) and after deleting it (exact).
Contrast: continue training the WHOLE network on Pidgin (no separate table to delete).

Run: .venv/Scripts/python.exe experiments/neural/transfer_test.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402


def ppl(model, vocab, sents) -> tuple[float, list[float]]:
    scores = L.sentence_scores(model, vocab, sents)
    known = [lp for lp, k in scores if k]
    return round(math.exp(-sum(known) / len(known)), 1), [lp for lp, _ in scores]


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))   # English vocabulary
    state = torch.load(L.CKPT / "base_stream16.pt")["state"]
    pcm_train, pcm_held = L.run_mdb.load("pcm")
    pcm_test = pcm_held[len(pcm_held) // 2:][:800]
    _, en_held = L.run_mdb.load("en")
    en_test = en_held[len(en_held) // 2:][:400]
    covered = sum(t in vocab for s in pcm_test for t in L.tokenize(s)) / sum(len(L.tokenize(s)) for s in pcm_test)
    res = {"pcm_tokens_in_english_vocab_pct": round(100 * covered, 1)}

    model = MemLM(len(vocab), max_len=128)
    model.load_state_dict(state)
    res["zero_shot"] = {"pcm": ppl(model, vocab, pcm_test)[0]}
    en0, en0_lp = ppl(model, vocab, en_test)
    res["zero_shot"]["en"] = en0
    res["baselines_same_tokens"] = L.baseline_ppl(vocab, pcm_test, pcm_train, "pcm", 465063)
    print(json.dumps(res), flush=True)

    # Separate Pidgin row table; only it learns, one live pass over the stream.
    model.memory.add_personal()
    for p in model.parameters():
        p.requires_grad_(False)
    model.memory.personal.weight.requires_grad_(True)
    opt = torch.optim.SparseAdam([model.memory.personal.weight], lr=2e-3)
    curve, t0, cps = [], time.perf_counter(), [100_000, 250_000, 465_063]
    for chunk, seen in L.stream_batches(pcm_train, vocab, 64, 16, 465_063):
        loss = model.loss(chunk)
        opt.zero_grad(); loss.backward(); opt.step()
        if cps and seen >= cps[0]:
            curve.append({"words": cps.pop(0), "pcm": ppl(model, vocab, pcm_test)[0]})
            print(json.dumps(curve[-1]), flush=True)
    if cps:
        curve.append({"words": seen, "pcm": ppl(model, vocab, pcm_test)[0]})
    res["pidgin_table"] = {"curve": curve, "en_with_table": ppl(model, vocab, en_test)[0],
                           "rows_written": int((model.memory.personal.weight.abs().sum(1) > 0).sum()),
                           "minutes": round((time.perf_counter() - t0) / 60, 1)}
    model.memory.drop_personal()
    en2, en2_lp = ppl(model, vocab, en_test)
    res["pidgin_table"]["en_after_delete"] = en2
    res["pidgin_table"]["english_bit_for_bit_after_delete"] = en2_lp == en0_lp
    print(json.dumps(res["pidgin_table"]), flush=True)

    # Contrast: continue training the whole network on Pidgin.
    model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad_(True)
    opt_d = torch.optim.Adam(model.dense_parameters(), lr=2e-3)
    opt_r = torch.optim.SparseAdam(list(model.memory.values.parameters()), lr=2e-3)
    for chunk, _ in L.stream_batches(pcm_train, vocab, 64, 16, 465_063):
        loss = model.loss(chunk)
        opt_d.zero_grad(); opt_r.zero_grad(); loss.backward(); opt_d.step(); opt_r.step()
    res["whole_network"] = {"pcm": ppl(model, vocab, pcm_test)[0], "en": ppl(model, vocab, en_test)[0]}
    print(json.dumps(res["whole_network"]), flush=True)
    L.RESULTS.mkdir(exist_ok=True)
    (L.RESULTS / "transfer_pcm.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
