"""immediate_use.py — does MLM - JimsAI use something it has just been told, immediately?

Kid test 1 (seen once, used at once): take a real held-out sentence the model never studied,
cut it before a content word. Compare P(word | cut sentence alone) with P(word | the full
sentence said once before, then the cut sentence again). If the probability jumps, the model
uses what it was just told from its context (fast use), before any learning in its rows.
No templates: sentences come from held-out text; target = the rarest in-vocabulary word
in the second half of the sentence.

Run: .venv/Scripts/python.exe experiments/neural/immediate_use.py [checkpoint names...]
"""
from __future__ import annotations
import json, math, sys
from collections import Counter
from pathlib import Path
import torch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402
torch.set_num_threads(1)


@torch.no_grad()
def p_next(model, ids):
    h = model.hidden(torch.tensor(ids)[None])[0, -1:]
    return model.out.log_prob(h)[0].exp()


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    _, held = L.run_mdb.load("en")
    items = []
    for s in held[:3000]:
        toks = L.tokenize(s)
        if not (8 <= len(toks) <= 30):
            continue
        half = len(toks) // 2
        cands = [(vocab[t], j) for j, t in enumerate(toks) if j >= half and t in vocab and t.isalpha() and vocab[t] > 500]
        if cands:
            _, j = max(cands)                                   # rarest in-vocab content word
            items.append((toks, j))
        if len(items) == 400:
            break
    out = {}
    for name in sys.argv[1:] or ["base_stream16"]:
        m = MemLM(len(vocab), max_len=128)
        m.load_state_dict(torch.load(L.CKPT / f"{name}.pt")["state"])
        m.eval()
        cold, warm, top1_cold, top1_warm = [], [], 0, 0
        for toks, j in items:
            ids = [vocab.get(t, vocab[L.UNK]) for t in toks]
            tgt = ids[j]
            p0 = p_next(m, [vocab[L.BOS]] + ids[:j])
            p1 = p_next(m, [vocab[L.BOS]] + ids + [vocab[L.EOS]] + ids[:j])
            cold.append(float(p0[tgt])); warm.append(float(p1[tgt]))
            top1_cold += int(p0.argmax() == tgt); top1_warm += int(p1.argmax() == tgt)
        n = len(items)
        out[name] = {"items": n,
                     "mean_p_cold": round(sum(cold) / n, 4), "mean_p_told_once": round(sum(warm) / n, 4),
                     "top1_cold_pct": round(100 * top1_cold / n, 1), "top1_told_once_pct": round(100 * top1_warm / n, 1),
                     "median_gain_x": round(sorted(w / max(c, 1e-9) for c, w in zip(cold, warm))[n // 2], 1)}
        print(name, json.dumps(out[name]), flush=True)
    (L.RESULTS / "immediate_use.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
