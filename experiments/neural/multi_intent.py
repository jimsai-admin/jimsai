"""multi_intent.py — the brain learns where one request ends and the next begins.

"my sister tolu is a nurse, how old am i and turn off the lights" is three things: tell, ask, do.
The hearing head (intent_head.py) gives one label per message. Here the brain learns to split a
message first, from real data, with no list of joining words:
  train   (a) consecutive lines of real conversation (BabyLM) merged into one run-on message,
              the line break gone and the end mark dropped 70% of the time; whatever real second
              lines open with ("and", "so", "then", or nothing) is what the brain learns from
          (b) real assistant requests (MASSIVE train) stitched 2-3 together, plain or with a comma
          A token is labelled "a new request starts here" where a source line/request began.
  model   a logistic head on the frozen base brain's hidden state at each word
  test    never trained on:
          MixSNIPS / MixATIS test (Qin et al. 2020; public multi-intent benchmarks, kept out of the
          repo): does it count the requests right, and - with each part heard by the existing
          tell/ask/do head - does it get every part's kind right (SNIPS labels mapped to kinds
          over the dataset's own label set)
          held-out merged conversation lines: boundary precision / recall
Saves checkpoints/split_<brain>.pt for the core.
Run: .venv/Scripts/python.exe experiments/neural/multi_intent.py school2
"""
from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import babylm_train as B  # noqa: E402
import live_train as L  # noqa: E402
from intent_head import MASSIVE, features, massive_class  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)
MIX = "https://raw.githubusercontent.com/LooperXX/AGIF/master/data/{}/test.txt"
SNIPS_KIND = {"AddToPlaylist": "do", "PlayMusic": "do", "BookRestaurant": "do", "RateBook": "do",
              "GetWeather": "ask", "SearchCreativeWork": "ask", "SearchScreeningEvent": "ask"}


def mix_test(name: str) -> list[tuple[str, list[str]]]:
    f = HERE / "data" / "mixintent" / f"{name}_test.txt"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIX.format(name), f)
    out, toks = [], []
    for line in f.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            toks.append(parts[0])
        elif len(parts) == 1 and toks:
            out.append((" ".join(toks), parts[0].split("#")))
            toks = []
    return out


def strip_end(t: str, rng: random.Random) -> str:
    return re.sub(r"\s*[?.!]+\s*$", "", t) if rng.random() < 0.7 else t


def build(lines: list[str], massive: list[str], n: int, rng: random.Random) -> list[tuple[list[str], list[int]]]:
    """[(words, labels)]: label 1 where a new request starts (never at word 0)."""
    out = []
    for k in range(n):
        if k % 2 == 0 or not massive:
            i = rng.randrange(len(lines) - 3)
            segs = [strip_end(lines[i + j], rng) for j in range(rng.choice([1, 2, 2, 3]))]
        else:
            segs = [rng.choice(massive) for _ in range(rng.choice([1, 2, 2, 3]))]
            segs = [s + ("," if rng.random() < 0.3 and j < len(segs) - 1 else "") for j, s in enumerate(segs)]
        words, labels = [], []
        for j, s in enumerate(segs):
            w = L.tokenize(s)
            if not w:
                continue
            labels += [1 if (j and words) else 0] + [0] * (len(w) - 1)
            words += w
        if 2 <= len(words) <= 60:
            out.append((words, labels))
    return out


@torch.no_grad()
def token_states(model, vocab, seqs: list[list[str]], batch: int = 64) -> list[torch.Tensor]:
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        ids = [[vocab[L.BOS]] + [vocab.get(w, vocab[L.UNK]) for w in s] for s in chunk]
        n = max(map(len, ids))
        h = model.hidden(torch.tensor([x + [vocab[L.UNK]] * (n - len(x)) for x in ids])).float()
        for k, x in enumerate(ids):
            out.append(h[k, 1:len(x)])                     # one state per word (after <s>)
    return out


def split_words(words: list[str], probs: torch.Tensor, thr: float = 0.5) -> list[list[str]]:
    segs, cur = [], []
    for w, p in zip(words, probs.tolist()):
        if cur and p > thr:
            segs.append(cur)
            cur = []
        cur.append(w)
    return segs + ([cur] if cur else [])


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "school2"
    model, vocab, _ = load_checkpoint(L.CKPT / f"{name}.pt")
    model.cpu().eval()
    rng = random.Random(81)
    conv = B.lines("train", "babylm10M")
    cut = int(len(conv) * 0.9)
    ms = [json.loads(x) for x in MASSIVE.read_text(encoding="utf-8").splitlines()]
    ms_train = [r["utt"] for r in ms if r["partition"] == "train" and massive_class(r["intent"]) is not None]
    train = build(conv[:cut], ms_train, 16000, rng)
    held = build(conv[cut:], [], 2000, random.Random(83))
    print(f"train messages {len(train):,}, held-out conversation messages {len(held):,}", flush=True)

    H = token_states(model, vocab, [w for w, _ in train])
    X = torch.cat(H)
    y = torch.tensor([l for _, ls in train for l in ls], dtype=torch.float)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    head = torch.nn.Linear(X.shape[1], 1)
    pos_w = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)])
    opt = torch.optim.LBFGS(head.parameters(), max_iter=300)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head((X - mu) / sd)[:, 0], y, pos_weight=pos_w ** 0.5) \
            + 1e-3 * head.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    prob = lambda states: torch.sigmoid(head((states - mu) / sd)[:, 0])

    res = {"brain": name, "train_messages": len(train)}
    with torch.no_grad():
        Hh = token_states(model, vocab, [w for w, _ in held])
        tp = fp = fn = 0
        for (w, ls), st in zip(held, Hh):
            p = (prob(st) > 0.5).int().tolist()
            p[0] = 0
            tp += sum(1 for a, b in zip(p, ls) if a and b)
            fp += sum(1 for a, b in zip(p, ls) if a and not b)
            fn += sum(1 for a, b in zip(p, ls) if b and not a)
        res["held_conversation_boundaries"] = {"precision_pct": round(100 * tp / max(tp + fp, 1), 1),
                                               "recall_pct": round(100 * tp / max(tp + fn, 1), 1)}
        print("held conversation", res["held_conversation_boundaries"], flush=True)

        intent = torch.load(L.CKPT / f"intent_{name}.pt", map_location="cpu")
        ihead = torch.nn.Linear(intent["mean"].shape[0], len(intent["classes"]))
        ihead.load_state_dict(intent["head"])
        def kind(text: str) -> str:
            x = (features(model, vocab, [text]) - intent["mean"]) / intent["sd"]
            return intent["classes"][int(ihead(x)[0].argmax())]
        for mix in ("MixSNIPS_clean", "MixATIS_clean"):
            items = mix_test(mix)
            Hm = token_states(model, vocab, [s.split() for s, _ in items])
            count_ok = kinds_ok = 0
            single_baseline = sum(len(g) == 1 for _, g in items)
            for (s, gold), st in zip(items, Hm):
                segs = split_words(s.split(), prob(st))
                count_ok += len(segs) == len(gold)
                if mix.startswith("MixSNIPS") and len(segs) == len(gold):
                    kinds_ok += sorted(kind(" ".join(g)) for g in segs) == sorted(SNIPS_KIND[i] for i in gold)
            n = len(items)
            res[mix] = {"messages": n, "counted_requests_right_pct": round(100 * count_ok / n, 1),
                        "if_it_always_said_one_request_pct": round(100 * single_baseline / n, 1)}
            if mix.startswith("MixSNIPS"):
                res[mix]["every_part_heard_right_pct"] = round(100 * kinds_ok / n, 1)
            print(mix, res[mix], flush=True)
        demo = "my sister tolu is a nurse how old am i and turn off the lights in the kitchen"
        st = token_states(model, vocab, [L.tokenize(demo)])[0]
        res["demo"] = [" ".join(s) for s in split_words(L.tokenize(demo), prob(st))]
        print("demo:", res["demo"], flush=True)
    torch.save({"head": head.state_dict(), "mean": mu, "sd": sd, "brain": name, "result": res}, L.CKPT / f"split_{name}.pt")
    (L.RESULTS / "multi_intent.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
