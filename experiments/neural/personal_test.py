"""personal_test.py — live personal learning, no forgetting, exact unlearning (base + personal).

1. Base model learns live from the general stream (one pass, CPU).
2. A PERSONAL row table (same addresses as the base memory, starts at zero) learns a new
   subject LIVE, one sentence per step; only personal rows change (core + base frozen).
   Subject = music sentences from far later in the corpus, unseen by the base (selected
   only as test data — the system never sees this selection rule).
3. Measured: subject perplexity (should fall), general perplexity (should not rise —
   no forgetting), ms per live learning step.
4. Delete the personal table: every log-probability must equal the base model's exactly
   (bit for bit) — unlearning by construction.
5. Contrast: ordinary fine-tuning of the WHOLE network on the same subject (how dense
   models adapt) — expected to damage general knowledge, with nothing to delete.

Run: .venv/Scripts/python.exe experiments/neural/personal_test.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402

torch.manual_seed(0)


def ppl(model, vocab, sents) -> tuple[float, list[float]]:
    scores = L.sentence_scores(model, vocab, sents)
    known = [lp for lp, k in scores if k]
    return round(math.exp(-sum(known) / len(known)), 2), [lp for lp, _ in scores]


def main() -> int:
    train, held = L.run_mdb.load("en")
    general = held[len(held) // 2:][:400]
    vocab = L.build_vocab(train, 30000)
    model = MemLM(len(vocab), max_len=128)
    saved = L.CKPT / "base_stream.pt"
    if saved.exists():  # the base learned live by live_train.py (same vocab, same stream)
        ck = torch.load(saved)
        model.load_state_dict(ck["state"])
        print(f"base loaded: learned live from {ck['words']:,} words", flush=True)
    else:  # fallback: live, one pass over the first 1M words of the stream
        opt_d = torch.optim.Adam(model.dense_parameters(), lr=2e-3)
        opt_r = torch.optim.SparseAdam(list(model.memory.values.parameters()), lr=2e-3)
        t0 = time.perf_counter()
        for chunk, seen in L.stream_batches(train, vocab, 64, 16, 1_000_000):
            loss = model.loss(chunk)
            opt_d.zero_grad(); opt_r.zero_grad(); loss.backward(); opt_d.step(); opt_r.step()
        print(f"base learned 1M words live in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    # Subject: music sentences from the far end of the stream (never studied by the base).
    music = re.compile(r"\b(album|song|songs|single|band|singer|chart|music|recorded)\b", re.I)
    pool = [s for s in train[-400000:] if music.search(s)]
    learn, subject_test = pool[:3000], pool[3000:3400]
    g0, g0_lp = ppl(model, vocab, general)
    s0, s0_lp = ppl(model, vocab, subject_test)
    print(f"base:      general ppl {g0}   subject ppl {s0}", flush=True)
    base_state = copy.deepcopy(model.state_dict())

    # Personal: only personal rows learn, live, one sentence per step.
    model.memory.add_personal()
    for p in model.parameters():
        p.requires_grad_(False)
    model.memory.personal.weight.requires_grad_(True)
    opt_p = torch.optim.SparseAdam([model.memory.personal.weight], lr=5e-3)
    t1 = time.perf_counter()
    curve = []
    for i, s in enumerate(learn, 1):
        ids = torch.tensor(L.encode(s, vocab)[:128])[None]
        if ids.shape[1] < 3:
            continue
        loss = model.loss(ids)
        opt_p.zero_grad(); loss.backward(); opt_p.step()
        if i in (100, 300, 1000, 3000):
            curve.append({"sentences": i, "subject_ppl": ppl(model, vocab, subject_test)[0]})
            print(f"  personal after {i} sentences: subject ppl {curve[-1]['subject_ppl']}", flush=True)
    ms_step = 1000 * (time.perf_counter() - t1) / len(learn)
    g1, _ = ppl(model, vocab, general)
    s1, _ = ppl(model, vocab, subject_test)
    print(f"personal:  general ppl {g1}   subject ppl {s1}   ({ms_step:.0f} ms per live learning step incl. evals)", flush=True)

    # Unlearn: delete the personal table -> must equal the base exactly.
    model.memory.drop_personal()
    g2, g2_lp = ppl(model, vocab, general)
    s2, s2_lp = ppl(model, vocab, subject_test)
    exact = g2_lp == g0_lp and s2_lp == s0_lp
    print(f"deleted:   general ppl {g2}   subject ppl {s2}   bit-for-bit equal to base: {exact}", flush=True)

    # Contrast: fine-tune the whole network on the same subject.
    model.load_state_dict(base_state)
    for p in model.parameters():
        p.requires_grad_(True)
    opt_fd = torch.optim.Adam(model.dense_parameters(), lr=2e-3)
    opt_fr = torch.optim.SparseAdam(list(model.memory.values.parameters()), lr=2e-3)
    for s in learn:
        ids = torch.tensor(L.encode(s, vocab)[:128])[None]
        if ids.shape[1] < 3:
            continue
        loss = model.loss(ids)
        opt_fd.zero_grad(); opt_fr.zero_grad(); loss.backward(); opt_fd.step(); opt_fr.step()
    g3, _ = ppl(model, vocab, general)
    s3, _ = ppl(model, vocab, subject_test)
    print(f"full fine-tune: general ppl {g3}   subject ppl {s3}   (nothing separate to delete)", flush=True)
    res = {"base": {"general": g0, "subject": s0}, "personal": {"general": g1, "subject": s1, "curve": curve,
           "ms_per_step": round(ms_step)}, "deleted": {"general": g2, "subject": s2, "bit_for_bit": exact},
           "full_finetune": {"general": g3, "subject": s3}}
    L.RESULTS.mkdir(exist_ok=True)
    (L.RESULTS / "personal_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
