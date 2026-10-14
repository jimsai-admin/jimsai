"""reply_writer.py — the brain says the answer in a sentence of its own, without making anything up.

The pointer returns a piece of the memory ("adoption agencies"). A person answers "Caroline
researched adoption agencies." The brain learns that from people:
  train   QA2D train (Demszky et al. 2018): a real question + its answer + the full sentence a
          person wrote for it (from SQuAD, NewsQA, MCTest, RACE...). Sequence:
            "<s> question : <q> answer : <a> reply : <sentence> </s>"
          the loss is on the reply only; the top --tune layers adapt.
  write   greedy decoding where every word must come from the question, the memory or the answer,
          or be one of the brain's most frequent words (grammar: learned from word frequency in
          its own reading, the top --common of its vocabulary - not a hand list). If the sentence
          drops the answer, the plain answer is used. So it can rephrase but never invent.
  test    QA2D dev (never trained on): does the sentence contain the answer, word overlap with the
          person-written sentence (F1), how often it fell back; LoCoMo questions (the second-brain
          case); and a few personal probes, printed as they are.
Run (Kaggle): reply_writer.py school2 --tune 2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import live_train as L
from answer_pointer import DEV
from conv_pointer import fetch
from memlm import load_checkpoint
from written_answers import f1

HERE = Path(__file__).parent
QA2D = {s: f"https://huggingface.co/datasets/domenicrosati/QA2D/resolve/refs%2Fconvert%2Fparquet/default/{s}/0000.parquet"
        for s in ("train", "dev")}
MAXQ = 60


def prompt_ids(q: str, a: str, vocab) -> list[int]:
    toks = ["question", ":"] + L.tokenize(q)[:MAXQ] + ["answer", ":"] + L.tokenize(a)[:20] + ["reply", ":"]
    return [vocab[L.BOS]] + [vocab.get(t, vocab[L.UNK]) for t in toks]


def rows(split: str) -> list[dict]:
    t = pq.read_table(fetch(QA2D[split], HERE / "data" / "qa2d" / f"{split}.parquet")).to_pylist()
    return [r for r in t if r["question"] and r["answer"] and r["turker_answer"]]


@torch.no_grad()
def write(model, vocab, inv, q: str, a: str, memory: str, common: set[int], max_len: int = 30) -> tuple[str, bool]:
    """(sentence, fell_back). Words outside question + memory + answer + common are forbidden."""
    allowed = set(common) | {vocab.get(t, -1) for t in L.tokenize(q) + L.tokenize(a) + L.tokenize(memory)}
    allowed.discard(-1)
    allowed.discard(vocab[L.UNK])
    allowed.add(vocab[L.EOS])
    mask = torch.full((len(vocab),), float("-inf"), device=DEV)
    mask[list(allowed)] = 0.0
    ids = prompt_ids(q, a, vocab)
    out = []
    for _ in range(max_len):
        h = model.hidden(torch.tensor(ids[-250:], device=DEV)[None])[0, -1:]
        lp = model.out.log_prob(h)[0] + mask
        if out and out[-1] in out[:-1][-3:]:
            lp[out[-1]] = float("-inf")                    # no stutter loops
        t = int(lp.argmax())
        if t == vocab[L.EOS]:
            break
        ids.append(t)
        out.append(t)
    sent = " ".join(inv[t] for t in out)
    at = L.tokenize(a)
    has = " ".join(at) in " ".join(L.tokenize(sent)) if at else True
    return (sent, False) if has and out else (a, True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tune", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--common", type=int, default=400, help="most frequent vocabulary words always allowed (grammar)")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, vocab, _ = load_checkpoint(L.CKPT / f"{a.name}.pt")
    model.to(DEV)
    inv = {i: w for w, i in vocab.items()}
    common = {i for w, i in vocab.items() if i < a.common + 3 and w not in (L.UNK,)}   # vocab is frequency-ordered
    for p in model.parameters():
        p.requires_grad_(False)
    tuned = [p for blk in list(model.blocks)[-a.tune:] for n, p in blk.named_parameters()
             if "values" not in n and "personal" not in n]
    for p in tuned:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(tuned, lr=2e-4)
    train = rows("train")
    random.Random(5).shuffle(train)
    print(f"QA2D train {len(train):,} on {DEV}", flush=True)
    model.train()
    t0, tot = time.time(), 0.0
    for ep in range(a.epochs):
        for k, r in enumerate(train):
            p = prompt_ids(r["question"], r["answer"], vocab)
            y = [vocab.get(t, vocab[L.UNK]) for t in L.tokenize(r["turker_answer"])][:40] + [vocab[L.EOS]]
            ids = torch.tensor(p + y, device=DEV)[None]
            h = model.hidden(ids[:, :-1])[0]
            tgt = ids[0, 1:]
            keep = torch.arange(len(tgt), device=DEV) >= len(p) - 1     # loss on the reply only
            loss = model.out(h[keep], tgt[keep]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1:,} replies, loss {tot / 10000:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
                tot = 0.0
    model.eval()

    res = {"brain": a.name, "tune": a.tune, "train": len(train), "common_words_allowed": a.common}
    dev = rows("dev")
    random.Random(7).shuffle(dev)
    has = fell = 0
    fs = 0.0
    samples = []
    for r in dev[:500]:
        sent, fb = write(model, vocab, inv, r["question"], r["answer"], "", common)
        fell += fb
        has += not fb
        fs += f1(sent, [r["turker_answer"]])[1]
        if len(samples) < 12:
            samples.append({"q": r["question"], "a": r["answer"], "wrote": sent, "person": r["turker_answer"]})
    res["qa2d_dev"] = {"n": 500, "wrote_a_sentence_with_the_answer_pct": round(100 * has / 500, 1),
                       "fell_back_to_plain_answer_pct": round(100 * fell / 500, 1),
                       "word_f1_vs_person_pct": round(100 * fs / 500, 1), "samples": samples}
    print("qa2d dev", {k: v for k, v in res["qa2d_dev"].items() if k != "samples"}, flush=True)
    probes = [("how old am i", "23 years", "my name is aji, i am an engineer and 23 years old"),
              ("what does my sister do", "a nurse", "my sister tolu is a nurse at uch ibadan"),
              ("what did Caroline research?", "adoption agencies", "Caroline: Researching adoption agencies"),
              ("where does tolu work", "uch ibadan", "my sister tolu is a nurse at uch ibadan"),
              ("what food do i love", "jollof rice", "i really love jollof rice")]
    res["probes"] = [{"q": q, "answer": ans, "wrote": write(model, vocab, inv, q, ans, mem, common)[0]} for q, ans, mem in probes]
    for p in res["probes"]:
        print("  probe:", p, flush=True)
    torch.save({"base": a.name, "tune": a.tune, "common": a.common,
                "tuned_brain": {k: v.cpu() for k, v in model.state_dict().items()}, "result": res},
               L.CKPT / f"writer_{a.name}_tune{a.tune}.pt")
    (L.RESULTS / f"reply_writer_{a.name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
