"""consolidation_test.py — learn in a day, remember after sleep: fast memory -> lasting rows.

A child hears something once, can use it soon after (fast memory), forgets much of it as the
day fills up, and keeps what was consolidated during sleep. Same protocol on MLM - JimsAI:

  told       200 real held-out sentences ("facts"), each heard ONCE -> episodic store
  recall     later, in a NEW context (the sentence is not in view): complete the fact
             probe = the sentence cut before its rarest content word in the second half
  fast only  model + episodic store (kNN over the model's own hidden states, Grave et al.
             2017 / Khandelwal et al. 2020); store capacity limited like short-term memory
  day fills  1,000 other sentences heard afterwards -> early facts pushed out of the store
  sleep      before the day fills, replay the stored episodes into the personal rows
             (R replays, per-row Adam; core and base frozen), then clear the store
  measures   P(target), top-1/top-10 % on the probes; general perplexity (no damage)

θ, λ fixed from fast_memory.py (chosen on natural conversation, not here).
Run: .venv/Scripts/python.exe experiments/neural/consolidation_test.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402
from unlearn_test import RowAdam  # noqa: E402

torch.set_num_threads(2)
THETA, LAM, CAPACITY = 0.3, 0.3, 5000   # capacity ~ 200 sentences of entries
TOPK = 0   # 0 = blend all entries; k > 0 = only the k nearest (kNN-LM, Khandelwal et al. 2020)


class Episodic:
    """Fast memory: (hidden state, word that followed) pairs, newest kept, oldest pushed out."""

    def __init__(self, capacity: int):
        self.cap, self.keys, self.vals = capacity, None, None

    def add(self, h: torch.Tensor, nxt: torch.Tensor) -> None:
        self.keys = h if self.keys is None else torch.cat([self.keys, h])[-self.cap:]
        self.vals = nxt if self.vals is None else torch.cat([self.vals, nxt])[-self.cap:]

    def clear(self) -> None:
        self.keys = self.vals = None

    def dist(self, h: torch.Tensor, vocab_size: int) -> torch.Tensor | None:
        if self.keys is None:
            return None
        sims = self.keys @ h
        vals = self.vals
        if TOPK and sims.numel() > TOPK:
            sims, idx = sims.topk(TOPK)
            vals = vals[idx]
        w = torch.softmax(THETA * sims, dim=0)
        return torch.zeros(vocab_size).index_add_(0, vals, w)


@torch.no_grad()
def hear(model, vocab, store: Episodic, sentence: str) -> None:
    ids = torch.tensor(L.encode(sentence, vocab)[:128])[None]
    h = model.hidden(ids[:, :-1])[0]
    store.add(h, ids[0, 1:])


@torch.no_grad()
def probe(model, vocab, store: Episodic, items) -> dict:
    p_sum, top1, top10 = 0.0, 0, 0
    for prefix_ids, tgt in items:
        h = model.hidden(torch.tensor(prefix_ids)[None])[0, -1]
        p = model.out.log_prob(h[None])[0].exp()
        q = store.dist(h, p.shape[0])
        if q is not None:
            p = (1 - LAM) * p + LAM * q
        p_sum += float(p[tgt])
        rank = int((p > p[tgt]).sum())
        top1 += rank == 0
        top10 += rank < 10
    n = len(items)
    return {"mean_p": round(p_sum / n, 4), "top1_pct": round(100 * top1 / n, 1), "top10_pct": round(100 * top10 / n, 1)}


def gen_ppl(model, vocab, sents) -> float:
    sc = L.sentence_scores(model, vocab, sents)
    known = [lp for lp, k in sc if k]
    return round(math.exp(-sum(known) / len(known)), 1)


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    state = torch.load(L.CKPT / "base_stream16.pt")["state"]
    model = MemLM(len(vocab), max_len=128)
    model.load_state_dict(state)
    model.eval()
    train, held = L.run_mdb.load("en")
    facts, items = [], []
    for s in held[:4000]:
        toks = L.tokenize(s)
        if not (8 <= len(toks) <= 30):
            continue
        half = len(toks) // 2
        cands = [(vocab[t], j) for j, t in enumerate(toks) if j >= half and t in vocab and t.isalpha() and vocab[t] > 500]
        if cands:
            j = max(cands)[1]
            ids = [vocab.get(t, vocab[L.UNK]) for t in toks]
            facts.append(s)
            items.append(([vocab[L.BOS]] + ids[:j], ids[j]))
        if len(facts) == 200:
            break
    others = train[-1000:]                       # the rest of the day: unseen sentences (base studied the stream's start)
    assert len(others) == 1000
    general = held[len(held) // 2:][:300]
    res = {"facts": len(facts), "theta": THETA, "lambda": LAM, "store_capacity_entries": CAPACITY}

    store = Episodic(CAPACITY)
    res["never_told"] = probe(model, vocab, store, items)
    for s in facts:
        hear(model, vocab, store, s)
    res["told_once_fast_memory"] = probe(model, vocab, store, items)
    for s in others:
        hear(model, vocab, store, s)
    res["after_day_fills_no_sleep"] = probe(model, vocab, store, items)
    print(json.dumps(res), flush=True)

    res["sleep"] = []
    g0 = gen_ppl(model, vocab, general)
    # Interleaved sleep (complementary learning systems, McClelland et al. 1995): replay the
    # day's episodes mixed with ordinary, already-known text so the rows do not overwrite it.
    mix = int(sys.argv[1]) if len(sys.argv) > 1 else 0          # ordinary sentences per fact
    rehearse = train[:200 * max(mix, 1)]                         # from the stream the base studied
    configs = ((5, 0.02), (20, 0.02), (20, 0.1), (50, 0.1)) if not mix else ((20, 0.1), (50, 0.1))
    res["interleave_per_fact"] = mix
    for replays, lr in configs:
        model.load_state_dict(state)
        model.memory.add_personal()
        for p in model.parameters():
            p.requires_grad_(False)
        model.memory.personal.weight.requires_grad_(True)
        opt = RowAdam(model.memory.personal.weight, lr=lr)
        model.train()
        for rep in range(replays):               # replay the day's episodes ("sleep")
            for k, s in enumerate(facts):
                batch = [s] + rehearse[(rep * 200 + k) * mix % len(rehearse):][:mix] if mix else [s]
                for x in batch:
                    loss = model.loss(torch.tensor(L.encode(x, vocab)[:128])[None])
                    loss.backward()
                    opt.step()
        model.eval()
        store = Episodic(CAPACITY)               # store cleared after sleep
        r = {"replays": replays, "lr": lr, "rows_only": probe(model, vocab, store, items)}
        for s in others:                         # the next day fills the store with other things
            hear(model, vocab, store, s)
        r["after_next_day"] = probe(model, vocab, store, items)
        r["general_ppl"] = {"before": g0, "after_sleep": gen_ppl(model, vocab, general)}
        res["sleep"].append(r)
        print(json.dumps(r), flush=True)
        model.memory.drop_personal()
    (L.RESULTS / f"consolidation_test{'_mix' + str(mix) if mix else ''}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
