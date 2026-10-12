"""live_train.py — gradual live learning on CPU: does JimsAI get smarter as it studies?

One pass over a text stream (each word seen once — learning live, no epochs, no GPU),
with only the top-k memory rows firing per word and only those rows updated. At
checkpoints (words studied) the model is tested on held-out text nobody tuned it to:
  ppl          perplexity on held-out sentences (in-vocabulary tokens), next to the count
               store and assembly-v1 drawer models at the SAME words studied, on the SAME
               tokens — the comparison that says whether the curve is steeper
  blimp        BLiMP minimal pairs (grammar), 150 per phenomenon
  rows         share of memory rows that have ever fired (how much of the "brain" is used)
  speed        words learned per second, ms per query (CPU)

Stream = the same English sentences in the same order the count stores were built from
(experiments/dbmodel/run_mdb.load), so the first N words are identical across models.
Order "easy_first" re-orders the stream from simple to complex (difficulty = mean word
rarity, measured from the data) to test gradual curriculum vs natural order.

Vocabulary caveat (recorded): a fixed 30k-word vocabulary from corpus frequency, like
knowing a dictionary exists; out-of-vocabulary words map to <unk> and are excluded from
the perplexity comparison for every model alike.

Run: .venv/Scripts/python.exe experiments/neural/live_train.py --budget 4000000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "dbmodel"))
os.environ.setdefault("MDB_N_EVAL", "3000")

import run_mdb  # noqa: E402
from memlm import MemLM  # noqa: E402
from store import tokenize  # noqa: E402

RESULTS = HERE / "results"
CKPT = HERE / "checkpoints"  # trained base models (large; not committed)
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
torch.set_num_threads(max(1, os.cpu_count() or 1))


def build_vocab(train, size: int) -> dict[str, int]:
    freq = Counter()
    for s in train:
        freq.update(tokenize(s))
    words = [BOS, EOS, UNK] + [w for w, _ in freq.most_common(size - 3)]
    return {w: i for i, w in enumerate(words)}


def encode(s: str, vocab) -> list[int]:
    return [vocab[BOS]] + [vocab.get(t, vocab[UNK]) for t in tokenize(s)] + [vocab[EOS]]


def stream_batches(train, vocab, seq: int, batch: int, budget: int):
    """Yield (batch, words_seen) — sentences packed into a continuous token stream."""
    buf, seen = [], 0
    for s in train:
        ids = encode(s, vocab)
        buf.extend(ids)
        seen += len(ids) - 2
        while len(buf) >= batch * (seq + 1):
            chunk = torch.tensor(buf[: batch * (seq + 1)]).view(batch, seq + 1)
            buf = buf[batch * (seq + 1):]
            yield chunk, seen
        if seen >= budget:
            return


@torch.no_grad()
def sentence_scores(model, vocab, sentences, keep_unk: bool = True):
    """Per-token log-probs (sentence by sentence). Returns list of (logp, is_known)."""
    model.eval()
    out = []
    for s in sentences:
        ids = encode(s, vocab)[: model.max_len]
        lp = model.target_logprobs(torch.tensor(ids)[None]).cpu()
        for j, tgt in enumerate(ids[1:]):
            out.append((float(lp[j]), tgt != vocab[UNK]))
    model.train()
    return out


@torch.no_grad()
def blimp_accuracy(model, vocab, pairs):
    model.eval()
    ok = 0
    for good, bad in pairs:
        sg = sum(lp for lp, _ in sentence_scores(model, vocab, [good]))
        sb = sum(lp for lp, _ in sentence_scores(model, vocab, [bad]))
        ok += sg > sb
    model.train()
    return round(100 * ok / max(len(pairs), 1), 1)


def store_name(lang: str, budget: int) -> str:
    return f"{lang}_{budget // 1_000_000}M" if budget % 1_000_000 == 0 else f"{lang}_{budget // 1000}k"


def baseline_ppl(vocab, held_test, train, lang: str, budget: int):
    """Count store and assembly-v1 perplexity on the SAME in-vocabulary tokens.

    Both are built (and cached) from the first `budget` words of the same stream."""
    try:
        from assemblies_hier import level1  # noqa: E402

        name = store_name(lang, budget)
        store = run_mdb._store(name, train, budget)
        sents, used = [], 0
        for s in train:
            sents.append(s)
            used += len(s.split())
            if used >= budget:
                break
        l1 = level1(sents, 512, 4, ROOT / "experiments" / "dbmodel" / "data" / f"level1_{name}_k512.json")
        lc = lv = n = 0
        for s in held_test:
            hist = (BOS,) * 8
            for tok in tokenize(s) + [EOS]:
                if tok == EOS or tok in vocab:
                    pc = store.prob(hist[-3:], tok)
                    lc += math.log(pc)
                    lv += math.log(0.5 * pc + 0.5 * l1.prob(hist, tok))
                    n += 1
                hist = (hist + (tok,))[-8:]
        return {"ppl_count": round(math.exp(-lc / n), 1), "ppl_v1": round(math.exp(-lv / n), 1)}
    except Exception as exc:  # baselines are context, never a reason to fail the run
        return {"baseline_error": str(exc)[:120]}


def main() -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=4_000_000)
    ap.add_argument("--checkpoints", default="250000,500000,1000000,2000000,4000000,8000000,16000000")
    ap.add_argument("--order", choices=["stream", "easy_first"], default="stream")
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--smoke", type=int, default=0, help="stop after N steps (speed check)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--mem-heads", type=int, default=1, help="memory query heads (row utilisation)")
    ap.add_argument("--k", type=int, default=32, help="rows fired per head")
    ap.add_argument("--qnorm", action="store_true", help="LayerNorm on memory queries (row utilisation)")
    ap.add_argument("--lang", default="en", help="corpus in experiments/dbmodel/data/<lang>.txt")
    ap.add_argument("--baselines", default="1000000,4000000,16000000",
                    help="checkpoints that also get count + v1 baselines ('all' = every checkpoint)")
    args = ap.parse_args()
    torch.manual_seed(0)
    train, held = run_mdb.load(args.lang)
    test = held[len(held) // 2:][:800]
    vocab = build_vocab(train, args.vocab)
    if args.order == "easy_first":
        freq = Counter(t for s in train[:200000] for t in tokenize(s))
        rarity = lambda s: sum(-math.log((freq[t] + 1) / 1e7) for t in tokenize(s)) / max(len(tokenize(s)), 1)
        head, used = [], 0
        for s in train:
            head.append(s)
            used += len(s.split())
            if used >= args.budget:
                break
        train = sorted(head, key=rarity)
    blimp = []  # English grammar test only
    for path in [] if args.lang != "en" else sorted((ROOT / "experiments" / "dbmodel" / "data" / "blimp").glob("*.parquet")):
        rows = pq.read_table(path).to_pylist()[:150]
        blimp += [(r["sentence_good"], r["sentence_bad"]) for r in rows]
    model = MemLM(len(vocab), max_len=max(args.seq + 1, 128), k=args.k, mem_heads=args.mem_heads, qnorm=args.qnorm)
    n_dense = sum(p.numel() for p in model.dense_parameters())
    n_rows = model.memory.n_rows
    opt_dense = torch.optim.Adam(model.dense_parameters(), lr=args.lr)
    opt_rows = torch.optim.SparseAdam(list(model.memory.values.parameters()), lr=args.lr)
    checkpoints = sorted(int(c) for c in args.checkpoints.split(",") if int(c) <= args.budget)
    fired = torch.zeros(n_rows, dtype=torch.bool)
    print(f"vocab {len(vocab):,} | dense params {n_dense:,} | memory rows {n_rows:,} (top-{model.memory.k} fire per word) | order {args.order}", flush=True)
    results, t0, step, next_cp = [], time.perf_counter(), 0, 0
    learn_secs = 0.0

    def evaluate(cp: int, seen: int) -> None:
        tq = time.perf_counter()
        scores = sentence_scores(model, vocab, test)
        known = [lp for lp, k in scores if k]
        ms_query = 1000 * (time.perf_counter() - tq) / len(test)
        r = {"words": cp, "ppl": round(math.exp(-sum(known) / len(known)), 1),
             "blimp": blimp_accuracy(model, vocab, blimp) if blimp else None,
             "rows_ever_fired_pct": round(100 * fired.float().mean().item(), 2),
             "rows_per_word_pct": round(100 * model.memory.k * model.memory.heads / n_rows, 3),
             "learn_tokens_per_s": round(seen / learn_secs), "ms_per_query": round(ms_query, 1),
             "elapsed_min": round((time.perf_counter() - t0) / 60, 1)}
        wanted = args.baselines == "all" or str(cp) in args.baselines.split(",")
        if wanted and args.order == "stream":
            r.update(baseline_ppl(vocab, test, train, args.lang, cp))
        results.append(r)
        print(f"  {r}", flush=True)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"live_{args.label}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    seen = 0
    for chunk, seen in stream_batches(train, vocab, args.seq, args.batch, args.budget):
        ts = time.perf_counter()
        loss = model.loss(chunk)
        opt_dense.zero_grad()
        opt_rows.zero_grad()
        loss.backward()
        opt_dense.step()
        opt_rows.step()
        fired[model.memory.last_rows.reshape(-1)] = True
        learn_secs += time.perf_counter() - ts
        step += 1
        if args.smoke and step >= args.smoke:
            words = step * args.batch * args.seq
            print(f"smoke: {step} steps, {words:,} tokens in {learn_secs:.1f}s -> {words / learn_secs:,.0f} tokens/s learning; loss {loss.item():.2f}", flush=True)
            return 0
        if next_cp < len(checkpoints) and seen >= checkpoints[next_cp]:
            evaluate(checkpoints[next_cp], seen)
            next_cp += 1
    # The stream can end (budget reached) between batches: test the final checkpoint too.
    if next_cp < len(checkpoints) and seen >= 0.99 * checkpoints[next_cp]:
        evaluate(checkpoints[next_cp], seen)
    CKPT.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "vocab_size": len(vocab), "words": seen,
                "config": {"k": args.k, "mem_heads": args.mem_heads, "qnorm": args.qnorm}},
               CKPT / f"base_{args.label}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
