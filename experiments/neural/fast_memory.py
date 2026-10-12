"""fast_memory.py — a fast episodic memory so MLM - JimsAI can use what it was just told.

Measured gap (immediate_use.py): the 16M-word model gains x1.0 from hearing a sentence once
- nothing heard is usable until slowly learned into rows. Children have a fast system.

Mechanism (continuous cache, Grave, Joulin & Usunier 2017): keep the recent context's hidden
states h_i with the word that followed each. Next-word probability blends the model with
  p_fast(w) ∝ Σ_i [x_{i+1} = w] · exp(θ · h_t·h_i)
  p = (1-λ) p_model + λ p_fast
No training, no rules: it reuses the model's own representations. θ and λ are chosen on
natural conversation (BabyLM validation, original order - real repeated child-directed
speech), never on the told-once test.

Run: .venv/Scripts/python.exe experiments/neural/fast_memory.py
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import pyarrow.parquet as pq
import torch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import immediate_use as IU  # noqa: E402
from memlm import MemLM  # noqa: E402
torch.set_num_threads(2)


@torch.no_grad()
def window_logprobs(model, ids, theta, lam):
    """log p(target) for each position of one window, model alone and with fast memory."""
    x = torch.tensor(ids)[None]
    h = model.hidden(x[:, :-1])[0]                       # (T, d) states that predict ids[1:]
    logp_model = model.out.log_prob(h)                   # (T, V)
    tgt = torch.tensor(ids[1:])
    base = logp_model.gather(1, tgt[:, None])[:, 0]
    sims = (h @ h.T) * theta
    T = h.shape[0]
    mask = torch.ones(T, T).tril(-1).bool()              # only earlier positions
    sims = sims.masked_fill(~mask, float("-inf"))
    w = torch.softmax(sims, dim=1).nan_to_num(0.0)       # first row has no history
    p_fast = torch.zeros(T)
    for t in range(1, T):
        p_fast[t] = w[t, :t][tgt[:t] == tgt[t]].sum()        # mass on earlier "next words" equal to target
    has = torch.arange(T) > 0
    mixed = torch.where(has, torch.log((1 - lam) * base.exp() + lam * p_fast + 1e-12), base)
    return base, mixed


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    m = MemLM(len(vocab), max_len=128)
    m.load_state_dict(torch.load(L.CKPT / "base_stream16.pt")["state"])
    m.eval()
    # Tuning data: natural conversation in original order (not the test).
    lines = [t for t in pq.read_table(L.HERE / "data" / "babylm10M" / "validation.parquet").column("text").to_pylist()[:20000] if t.strip()]
    stream = []
    for s in lines:
        stream += L.encode(s, vocab)[1:]
    wins = [[vocab[L.BOS]] + stream[i:i + 127] for i in range(0, 127 * 60, 127)]
    grid = {}
    for theta in (0.3, 1.0, 3.0):
        for lam in (0.1, 0.2, 0.3):
            lb = lm = n = 0.0
            for wnd in wins:
                ok = torch.tensor([t != vocab[L.UNK] for t in wnd[1:]])
                b, mx = window_logprobs(m, wnd, theta, lam)
                lb += float(b[ok].sum()); lm += float(mx[ok].sum()); n += int(ok.sum())
            grid[(theta, lam)] = (math.exp(-lb / n), math.exp(-lm / n))
            print(f"theta {theta} lam {lam}: conversation ppl {grid[(theta, lam)][0]:.1f} -> {grid[(theta, lam)][1]:.1f}", flush=True)
    theta, lam = min(grid, key=lambda k: grid[k][1])
    # Told-once test (immediate_use items), with the chosen setting.
    _, held = L.run_mdb.load("en")
    items = []
    for s in held[:3000]:
        toks = L.tokenize(s)
        if not (8 <= len(toks) <= 30):
            continue
        half = len(toks) // 2
        cands = [(vocab[t], j) for j, t in enumerate(toks) if j >= half and t in vocab and t.isalpha() and vocab[t] > 500]
        if cands:
            items.append((toks, max(cands)[1]))
        if len(items) == 400:
            break
    cold = warm_model = warm_fast = 0.0
    top_fast = 0
    for toks, j in items:
        ids = [vocab.get(t, vocab[L.UNK]) for t in toks]
        seq = [vocab[L.BOS]] + ids + [vocab[L.EOS]] + ids[: j + 1]
        b, mx = window_logprobs(m, seq, theta, lam)
        p0 = float(IU.p_next(m, [vocab[L.BOS]] + ids[:j])[ids[j]])
        cold += p0; warm_model += float(b[-1].exp()); warm_fast += float(mx[-1].exp())
    n = len(items)
    res = {"theta": theta, "lambda": lam,
           "conversation_ppl": {"model": round(grid[(theta, lam)][0], 1), "with_fast_memory": round(grid[(theta, lam)][1], 1)},
           "told_once_mean_p": {"never_told": round(cold / n, 4), "told_once_model_only": round(warm_model / n, 4),
                                 "told_once_with_fast_memory": round(warm_fast / n, 4)}}
    print(json.dumps(res), flush=True)
    (L.RESULTS / "fast_memory.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
