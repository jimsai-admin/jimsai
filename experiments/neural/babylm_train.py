"""babylm_train.py — MLM - JimsAI on the public BabyLM strict-small track (10M words).

Same model and live learning rule as live_train.py (one pass, CPU, only fired memory
rows updated), trained on the BabyLM 2023 strict-small corpus (child-directed speech,
subtitles, children's books, simple Wikipedia ...) and scored with the official BabyLM
2023 zero-shot grammar tests so the numbers sit next to published baselines:

  blimp_filtered        12 categories, 57k minimal pairs (per-category accuracy, averaged)
  supplement_filtered   5 tests (hypernym, QA congruence easy/tricky, subj-aux inversion, turn taking)
  next_reply_acc        pick the true next line of an unseen conversation among 10 (PMI scoring; chance 10%)

Scoring = full-sentence log-probability, good > bad (the "simple LM method" of the
BabyLM pipeline for causal models). Published strict-small baselines (BabyLM 2023 README,
trained with many epochs on GPU): OPT-125m BLiMP avg 62.6, RoBERTa-base 69.5, T5-base 58.8.

Caveat recorded with the results: word-level vocabulary (30k from the training data);
rare words map to <unk>. Accuracy is also reported on pairs whose words are all known.

Data (not committed; experiments/neural/data/ is gitignored):
  data/babylm10M/{train,validation}.parquet   mirror of the official 2023 strict-small split
  data/filter-data/{blimp_filtered,supplement_filtered}/*.json   from babylm/evaluation-pipeline-2023

Run: .venv/Scripts/python.exe experiments/neural/babylm_train.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402
from store import tokenize  # noqa: E402

DATA = HERE / "data"
PUBLISHED = {  # BabyLM 2023 strict-small baselines, BLiMP (filtered) per category
    "OPT-125m": [63.8, 70.6, 67.1, 66.5, 78.5, 62, 63.8, 67.5, 48.6, 46.7, 59.6, 56.9],
    "RoBERTa-base": [81.5, 67.1, 67.3, 67.9, 90.8, 76.4, 63.5, 87.4, 39.9, 55.9, 70.5, 65.4],
    "T5-base": [68.9, 63.8, 60.4, 60.9, 72.2, 34.4, 48.2, 77.6, 45.6, 47.8, 61.2, 65.0],
}


def lines(split: str, corpus: str = "babylm10M") -> list[str]:
    txt = DATA / corpus / f"{split}.txt"            # plain text corpora: one sentence per line
    if txt.exists():
        return [t.strip() for t in txt.read_text(encoding="utf-8").splitlines() if t.strip()]
    return [t.strip() for t in pq.read_table(DATA / corpus / f"{split}.parquet").column("text").to_pylist() if t.strip()]


def tests(folder: str) -> dict[str, list[tuple[str, str]]]:
    out = {}
    for path in sorted((DATA / "filter-data" / folder).glob("*.json")):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        out[path.stem] = [(r["sentence_good"], r["sentence_bad"]) for r in rows]
    return out


@torch.no_grad()
def sentence_logprobs(model, vocab, sents: list[str], batch: int = 64) -> list[float]:
    """Total log-probability per sentence, scored in right-padded batches.

    The model is causal and memory rows are chosen per position, so padding after a
    sentence's end never changes its scores (checked against one-at-a-time scoring)."""
    model.eval()
    out = []
    for i in range(0, len(sents), batch):
        enc = [L.encode(s, vocab)[: model.max_len] for s in sents[i:i + batch]]
        T = max(len(e) for e in enc)
        ids = torch.full((len(enc), T), vocab[L.EOS], dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, : len(e)] = torch.tensor(e)
        h = model.hidden(ids[:, :-1])
        lp = model.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1).to(h.device)).output.view(len(enc), T - 1).cpu()
        out += [float(lp[j, : len(e) - 1].sum()) for j, e in enumerate(enc)]
    model.train()
    return out


def reply_test_items(lines_in_order: list[str], n: int = 500, k: int = 10) -> list[tuple[str, list[str]]]:
    """Next-reply selection from unseen dialogue: context = 2 previous lines, the true reply
    first among k candidates, the rest random lines from elsewhere (chance = 1/k)."""
    rng = random.Random(3)
    items = []
    idx = [i for i in range(2, len(lines_in_order)) if len(tokenize(lines_in_order[i])) >= 2]
    for i in rng.sample(idx, n):
        others = [lines_in_order[j] for j in rng.sample(range(len(lines_in_order)), k - 1)]
        items.append((lines_in_order[i - 2] + " " + lines_in_order[i - 1], [lines_in_order[i]] + others))
    return items


@torch.no_grad()
def reply_logprobs(model, vocab, contexts: list[str], replies: list[str], batch: int = 64) -> list[float]:
    """Sum of log p(reply tokens | context) per pair; empty context = unconditional."""
    model.eval()
    out = []
    for i in range(0, len(replies), batch):
        enc, starts = [], []
        for c, r in zip(contexts[i:i + batch], replies[i:i + batch]):
            ctx = [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in tokenize(c)]
            rep = [vocab.get(t, vocab[L.UNK]) for t in tokenize(r)] + [vocab[L.EOS]]
            e = (ctx + rep)[-model.max_len:]
            enc.append(e)
            starts.append(len(e) - len(rep))
        T = max(len(e) for e in enc)
        ids = torch.full((len(enc), T), vocab[L.EOS], dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, : len(e)] = torch.tensor(e)
        h = model.hidden(ids[:, :-1])
        lp = model.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1).to(h.device)).output.view(len(enc), T - 1).cpu()
        out += [float(lp[j, max(st - 1, 0): len(e) - 1].sum()) for j, (e, st) in enumerate(zip(enc, starts))]
    model.train()
    return out


def reply_accuracy(model, vocab, items) -> float:
    """PMI scoring: log p(reply | context) - log p(reply), so short or common replies get no edge."""
    ctxs, reps = [], []
    for c, cands in items:
        ctxs += [c] * len(cands)
        reps += cands
    cond = reply_logprobs(model, vocab, ctxs, reps)
    marg = reply_logprobs(model, vocab, [""] * len(reps), reps)
    ok, pos = 0, 0
    for c, cands in items:
        scores = [cond[pos + j] - marg[pos + j] for j in range(len(cands))]
        ok += int(max(range(len(cands)), key=scores.__getitem__) == 0)
        pos += len(cands)
    return round(100 * ok / len(items), 1)


def score_tests(model, vocab, suite, per_test: int = 0) -> dict:
    res = {}
    for name, pairs in suite.items():
        if per_test:
            pairs = random.Random(0).sample(pairs, min(per_test, len(pairs)))
        ok = ok_known = n_known = 0
        lps = sentence_logprobs(model, vocab, [s for pair in pairs for s in pair])
        for n, (good, bad) in enumerate(pairs):
            sg, sb = lps[2 * n], lps[2 * n + 1]
            ok += sg > sb
            if all(t in vocab for t in tokenize(good) + tokenize(bad)):
                n_known += 1
                ok_known += sg > sb
        res[name] = {"acc": round(100 * ok / len(pairs), 1), "n": len(pairs),
                     "acc_known": round(100 * ok_known / n_known, 1) if n_known else None, "n_known": n_known}
    res["_avg"] = round(sum(v["acc"] for k, v in res.items() if not k.startswith("_")) / len(suite), 1)
    return res


def prepared_batches(train: list[str], vocab):
    """The same packed stream as live_train.stream_batches, but the corpus is turned into token
    ids ONCE (not again on every pass): one array of ids and the running count of words."""
    import numpy as np
    ids, words, seen = [], [], 0
    for s in train:
        e = L.encode(s, vocab)
        seen += len(e) - 2
        ids.extend(e)
        words.extend([seen] * len(e))
    ids_t = torch.from_numpy(np.asarray(ids, dtype=np.int64))
    words_a = np.asarray(words, dtype=np.int64)

    def gen(_train, _vocab, seq: int, batch: int, budget: int):
        n = batch * (seq + 1)
        k = int(np.searchsorted(words_a, budget))            # the sentence that reaches the budget
        crossing = int(words_a[k]) if k < len(words_a) else int(words_a[-1])
        for start in range(0, len(ids_t) - n + 1, n):
            # words seen = sentences fully added when this batch completes (as stream_batches counts)
            seen_here = int(words_a[start + n - 1])
            if seen_here > crossing:                         # stream_batches stops after that sentence
                return
            yield ids_t[start:start + n].view(batch, seq + 1), seen_here
    return gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="1000000,2500000,5000000,10000000")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--label", default="babylm10M")
    ap.add_argument("--layers", type=int, default=2, help="transformer depth (memory cells in the last block)")
    ap.add_argument("--budget", type=int, default=0, help="stop after this many words (0 = whole corpus)")
    ap.add_argument("--seq", type=int, default=64, help="training window in tokens")
    ap.add_argument("--batch", type=int, default=16, help="windows per step")
    ap.add_argument("--d", type=int, default=192, help="model width")
    ap.add_argument("--init-from", default="", help="continue a saved model's life (checkpoint name) instead of starting from zero")
    ap.add_argument("--grow", type=int, default=0, help="add this many function-preserving layers to the loaded model")
    ap.add_argument("--lr", type=float, default=2e-3, help="learning rate (lower when teaching a new skill to a trained brain)")
    ap.add_argument("--dropout", type=float, default=0.0, help="residual dropout (regularization against memorizing)")
    ap.add_argument("--wd", type=float, default=0.0, help="weight decay on the dense core (AdamW)")
    ap.add_argument("--mix", default="", help="interleave another corpus by share of text, e.g. 'babylm100M:0.5' "
                                              "(new kinds of text without overwriting old skills)")
    ap.add_argument("--vocab-from", default="", help="reuse a saved model's vocabulary (fair comparisons across arms)")
    ap.add_argument("--corpus", default="babylm10M", help="babylm10M (strict-small) or babylm100M (strict); same validation/test")
    ap.add_argument("--keep-best", type=int, default=1, help="1 = the delivered model is the checkpoint with the best held-out perplexity")
    ap.add_argument("--pos", choices=["learned", "alibi"], default="learned", help="position scheme (alibi reads past its window)")
    ap.add_argument("--fast", type=int, default=1, help="1 (default) = faster reading on GPU, same batches: text prepared once, "
                                                        "fp16 mixed precision with loss scaling, fused optimizer, "
                                                        "fast attention kernels")
    ap.add_argument("--slow-attention", action="store_true", help="the original attention path (for speed comparisons)")
    ap.add_argument("--seed", type=int, default=0, help="random seed (a second seed measures run-to-run noise)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    train, valid = lines("train", args.corpus), lines("validation", args.corpus)
    if args.mix:                                      # interleave a second corpus so it makes up `share` of the words
        other_name, share = args.mix.split(":")
        share = float(share)
        other = lines("train", other_name)
        random.Random(23).shuffle(other)
        main_words = sum(len(x.split()) for x in train)
        need = main_words * share / (1 - share)
        picked, got = [], 0
        for x in other:
            if got >= need:
                break
            picked.append(x)
            got += len(x.split())
        train = train + picked
        random.Random(24).shuffle(train)
        print(f"mixed in {len(picked):,} lines of {other_name} ({got:,} words, {share:.0%} of the text)", flush=True)
    # The parquet is stored source by source (CHILDES ... Wikipedia last); one live pass in
    # that order drifts with the current source (measured: valid ppl rose 262 -> 332 from
    # 5M to 10M words). Shuffle once with a fixed seed, as the English stream is.
    # Shuffle BLOCKS of consecutive lines, not lines: removes source drift while keeping each
    # conversation's turns together (needed to learn how a reply follows what was said).
    blocks = [train[i:i + 100] for i in range(0, len(train), 100)]
    random.Random(11).shuffle(blocks)
    train = [s for b in blocks for s in b]
    reply_items = reply_test_items(valid)               # built from the ORIGINAL order
    random.Random(7).shuffle(valid)
    valid = [s for s in valid if len(tokenize(s)) >= 3][:2000]
    base_ck = torch.load(L.CKPT / f"{args.init_from}.pt", map_location="cpu") if args.init_from else None
    if base_ck:
        vocab = base_ck["vocab"]
    elif args.vocab_from:
        vocab = torch.load(L.CKPT / f"{args.vocab_from}.pt", map_location="cpu")["vocab"]
    else:
        vocab = L.build_vocab(train, 30000)
    blimp, supp = tests("blimp_filtered"), tests("supplement_filtered")
    if base_ck:                                       # the loaded model's own shape wins
        cfg = base_ck.get("config", {})
        args.layers, args.pos, args.d = cfg.get("layers", 2), cfg.get("pos", "learned"), cfg.get("d", 192)
        args.dropout = args.dropout or cfg.get("dropout", 0.0)
    max_len = 1024 if args.pos == "alibi" else max(args.seq + 1, 128)
    model = MemLM(len(vocab), d=args.d, max_len=max_len, layers=args.layers, pos=args.pos, dropout=args.dropout)
    lifetime_start = 0
    if base_ck:
        model.load_state_dict(base_ck["state"])
        lifetime_start = int(base_ck.get("lifetime_words", base_ck["words"]))
        if args.grow:
            model.grow(args.grow)
            args.layers += args.grow
        print(f"continuing the life of {args.init_from}: {lifetime_start:,} words already studied; now {args.layers} layers", flush=True)
    if torch.cuda.is_available():
        model = model.cuda()
    from memlm import Block
    Block.fast_attention = not args.slow_attention
    fused = bool(args.fast) and torch.cuda.is_available()
    opt_d = (torch.optim.AdamW(model.dense_parameters(), lr=args.lr, weight_decay=args.wd, **({"fused": True} if fused else {})) if args.wd
             else torch.optim.Adam(model.dense_parameters(), lr=args.lr, **({"fused": True} if fused else {})))
    scaler = torch.amp.GradScaler("cuda", enabled=fused)
    opt_r = torch.optim.SparseAdam(list(model.memory.values.parameters()), lr=args.lr)
    total = sum(len(tokenize(s)) for s in train)
    if args.budget:
        total = min(total, args.budget)
    cps = sorted(int(c) for c in args.checkpoints.split(","))
    print(f"BabyLM strict-small: {total:,} training words | vocab {len(vocab):,} | passes {args.passes} | layers {args.layers} | window {args.seq} | positions {args.pos}", flush=True)
    results, t0, learn, next_cp, offset = [], time.perf_counter(), 0.0, 0, 0

    def evaluate(words: int, full: bool) -> None:
        scores = L.sentence_scores(model, vocab, valid)
        known = [lp for lp, k in scores if k]
        r = {"words": words, "lifetime_words": lifetime_start + words, "valid_ppl": round(math.exp(-sum(known) / len(known)), 1),
             "next_reply_acc": reply_accuracy(model, vocab, reply_items),
             "blimp": score_tests(model, vocab, blimp, 0 if full else 100),
             "elapsed_min": round((time.perf_counter() - t0) / 60, 1), "learn_words_per_s": round(words / max(learn, 1e-9))}
        if full:
            r["supplement"] = score_tests(model, vocab, supp)
        results.append(r)
        if args.keep_best and not full and (best["ppl"] is None or r["valid_ppl"] < best["ppl"]):
            best.update(ppl=r["valid_ppl"], words=words, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"  {words:,} words: valid ppl {r['valid_ppl']}  next-reply {r['next_reply_acc']}% (chance 10)  BLiMP avg {r['blimp']['_avg']}"
              + (f"  supplement avg {r['supplement']['_avg']}" if full else "  (100/category sample)"), flush=True)
        L.RESULTS.mkdir(exist_ok=True)
        out = {"results": results, "published_blimp_avg": {k: round(sum(v) / len(v), 1) for k, v in PUBLISHED.items()}}
        (L.RESULTS / f"{args.label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    best = {"ppl": None, "words": None, "state": None}
    seen = 0
    if base_ck:
        evaluate(0, full=False)                       # the starting point: what it already knew
    batches = L.stream_batches
    if fused:                                         # text prepared once: the SAME batches, in the same order
        batches = prepared_batches(train, vocab)
    for p in range(args.passes):
        for chunk, seen_p in batches(train, vocab, args.seq, args.batch, total):
            ts = time.perf_counter()
            if fused:
                chunk = chunk.pin_memory().cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model.loss(chunk)
                opt_d.zero_grad(); opt_r.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt_d); scaler.step(opt_r); scaler.update()
            else:
                loss = model.loss(chunk)
                opt_d.zero_grad(); opt_r.zero_grad(); loss.backward(); opt_d.step(); opt_r.step()
            learn += time.perf_counter() - ts
            seen = offset + seen_p
            if next_cp < len(cps) and seen >= cps[next_cp]:
                evaluate(cps[next_cp], full=False)
                next_cp += 1
        offset = seen
    evaluate(seen, full=False) if args.keep_best else None   # the final pass competes for "best" too
    if args.keep_best and best["state"] is not None and best["words"] != seen:
        print(f"  delivering the best checkpoint: {best['words']:,} words (held-out ppl {best['ppl']})", flush=True)
        model.load_state_dict(best["state"])
        seen = best["words"]
    evaluate(seen, full=True)
    L.CKPT.mkdir(exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab_size": len(vocab), "words": seen, "vocab": vocab,
                "lifetime_words": lifetime_start + seen, "grown_from": args.init_from or None,
                "config": {"layers": args.layers, "pos": args.pos, "max_len": max_len, "seq": args.seq, "d": args.d, "batch": args.batch,
                           "passes": args.passes, "dropout": args.dropout, "wd": args.wd}}, L.CKPT / f"{args.label}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
