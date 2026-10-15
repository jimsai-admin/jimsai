"""intent_head.py — the brain learns whether you are TELLING it something, ASKING, or asking it to DO something.

The console made people type 'tell ...' or 'ask ...'. A person needs no command word; they hear
a question from its words and shape, with or without a question mark. So the brain learns it,
from data, no word list:
  train   BabyLM conversation lines (TV, child speech, dialogue) that end in '?' vs '.',
          plus SQuAD-train questions vs sentences from SQuAD paragraphs. The final mark is
          REMOVED from 70% of lines, so the decision must come from the words.
          plus MASSIVE (Amazon, CC-BY-4.0): real requests people spoke/typed to an assistant.
          Its dataset labels map to the three classes: *_query/qa_*/recommendation_* -> ask,
          music_likeness/dislikeness ("i like jazz") -> tell, commands (iot_*, play_*, alarm_set,
          email_sendemail, ...) -> do; labels that mix storing and doing (calendar_set,
          lists_createoradd, email_addcontact, general_*) are left out. Commands written as
          "tell me ..." are asks, which conversation punctuation alone cannot teach.
  model   a 3-way logistic head on the frozen schooled brain's hidden states (mean + last position)
  test    held-out sources never trained on: real Google search queries (Natural Questions,
          lowercase, no '?') vs sentences from messy web pages (TriviaQA-web evidence); held-out
          BabyLM conversation lines with the mark removed; MASSIVE's own test split.
Saves checkpoints/intent_<brain>.pt for jimsai_console.py.
Run: .venv/Scripts/python.exe experiments/neural/intent_head.py school2
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import babylm_train as B  # noqa: E402
import live_train as L  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import find_squad_train  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)


CLASSES = ["tell", "ask", "do"]
# words read per message: 40 missed long self-descriptions ("So middle name is Johnson, I am a
# programmer with about 6+ years of experience...": tell 47% vs ask 48%, owner's app, 2026-10-15)
WINDOW = 128
MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"


def massive_lines() -> list[str]:
    if not MASSIVE.exists():                       # on Kaggle: fetch the English file from the release
        import io, tarfile, urllib.request
        MASSIVE.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(MASSIVE_URL).read())) as t:
            for m in t:
                if m.name.endswith("/en-US.jsonl"):
                    MASSIVE.write_bytes(t.extractfile(m).read())
    return MASSIVE.read_text(encoding="utf-8").splitlines()
MASSIVE = HERE / "data" / "massive" / "en-US.jsonl"
DO_PREFIX = ("alarm_set", "alarm_remove", "audio_", "calendar_remove", "email_sendemail", "iot_", "lists_remove",
             "music_settings", "play_", "social_post", "takeaway_order", "transport_taxi", "transport_ticket")


def massive_class(intent: str) -> int | None:
    """Dataset label -> class (a mapping over MASSIVE's own label set, never over input words)."""
    if intent in ("music_likeness", "music_dislikeness"):
        return 0
    if intent.endswith(("_query", "_querycontact")) or intent.startswith(("qa_", "recommendation_")) or \
            intent in ("datetime_convert", "cooking_recipe", "general_joke"):
        return 1
    if intent.startswith(DO_PREFIX):
        return 2
    return None


@torch.no_grad()
def features(model, vocab, texts: list[str], batch: int = 64) -> torch.Tensor:
    """Mean + last hidden state per line, in right-padded batches (causal model: padding after a
    line never changes its states)."""
    out = []
    for i in range(0, len(texts), batch):
        seqs = [[vocab[L.BOS]] + [vocab.get(w, vocab[L.UNK]) for w in L.tokenize(t)][:WINDOW] for t in texts[i:i + batch]]
        n = max(map(len, seqs))
        dev = next(model.parameters()).device
        h = model.hidden(torch.tensor([s + [vocab[L.UNK]] * (n - len(s)) for s in seqs], device=dev)).float().cpu()
        for k, s in enumerate(seqs):
            hk = h[k, :len(s)]
            out.append(torch.cat([hk[1:].mean(0) if len(s) > 1 else hk[0], hk[-1]]))
    return torch.stack(out)


def strip_mark(t: str, rng: random.Random, p: float = 0.7) -> str:
    return re.sub(r"\s*[?.!]+\s*$", "", t) if rng.random() < p else t


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!])\s+", text) if 4 <= len(s.split()) <= 40]


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "school2"
    model, vocab, _ = load_checkpoint(L.CKPT / f"{name}.pt")
    model.eval()
    rng = random.Random(61)
    conv = B.lines("train", "babylm10M")
    rng.shuffle(conv)
    cq = [l for l in conv if l.endswith("?") and len(l.split()) >= 2]
    cs = [l for l in conv if l.endswith(".") and len(l.split()) >= 2]
    sq = [r for r in pq.read_table(find_squad_train(), columns=["question", "context"]).to_pylist()]
    rng.shuffle(sq)
    sq_q = [r["question"].strip() for r in sq[:1500]]
    sq_s = [s for r in sq[1500:2500] for s in sentences(r["context"])][:1500]
    ms = [json.loads(x) for x in massive_lines()]
    ms = [(r["utt"], massive_class(r["intent"]), r["partition"]) for r in ms]
    ms = [m for m in ms if m[1] is not None]
    rng.shuffle(ms)
    ms_train = [(t, c) for t, c, part in ms if part == "train"]
    ms_test = [(t, c) for t, c, part in ms if part == "test"]
    train = [(strip_mark(t, rng), 1) for t in cq[:2500] + sq_q] + [(strip_mark(t, rng), 0) for t in cs[:2500] + sq_s] + ms_train
    # long first-person messages: what people told an assistant about their lives, and what they asked
    # later (LongMemEval; train half here, test half held out below)
    from lme import user_statements
    lme_rows = user_statements("oracle")
    lme_train = [(t, 0 if k == "tell" else 1) for sp, k, t in lme_rows if sp == "train"]
    lme_test = [(t, 0 if k == "tell" else 1) for sp, k, t in lme_rows if sp == "test"]
    train += lme_train
    held_conv = [(strip_mark(t, rng, 1.0), 1) for t in cq[2500:3000]] + [(strip_mark(t, rng, 1.0), 0) for t in cs[2500:3000]]
    mr = pq.read_table(real_qa.MRQA, columns=["subset", "question", "context"]).to_pylist()
    rng.shuffle(mr)
    nq = [r["question"].strip() for r in mr if r["subset"] == "NaturalQuestionsShort"][:500]
    web = [s for r in mr if r["subset"] == "TriviaQA-web" for s in sentences(real_qa.clean(r["context"]))]
    rng.shuffle(web)
    held_real = [(t, 1) for t in nq] + [(strip_mark(t, rng, 1.0), 0) for t in web[:500]]
    print(f"train {len(train):,} (MASSIVE {len(ms_train):,}) | held conversation {len(held_conv)} | held real queries vs web "
          f"{len(held_real)} | MASSIVE test {len(ms_test)}", flush=True)

    X = features(model, vocab, [t for t, _ in train])
    y = torch.tensor([l for _, l in train])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    cw = len(y) / (3 * torch.bincount(y, minlength=3).float())          # every class counts equally
    head = torch.nn.Linear(X.shape[1], 3)
    opt = torch.optim.LBFGS(head.parameters(), max_iter=200)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(head((X - mu) / sd), y, weight=cw) + 1e-3 * head.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)

    def acc(rows):
        F = features(model, vocab, [t for t, _ in rows])
        with torch.no_grad():
            p = head((F - mu) / sd).argmax(1)
        lab = torch.tensor([l for _, l in rows])
        per = {f"{c}_heard_right_pct": round(100 * float((p[lab == k] == k).float().mean()), 1) for k, c in enumerate(CLASSES) if (lab == k).any()}
        return {"accuracy_pct": round(100 * float((p == lab).float().mean()), 1), **per}
    res = {"brain": name, "train_lines": len(train), "classes": CLASSES}
    for key, rows in (("held_conversation_no_mark", held_conv), ("real_queries_vs_web_sentences", held_real), ("massive_test", ms_test),
                      ("longmemeval_test_told_vs_asked", lme_test)):
        res[key] = acc(rows)
        print(key, json.dumps(res[key]), flush=True)
    probe = "So middle name is Johnson, I am a programmer with about 6+ years of experience. I love to build and love build solutions to any problems like and engineer"
    with torch.no_grad():
        pz = torch.softmax(head((features(model, vocab, [probe]) - mu) / sd)[0], 0)
    res["owner_probe"] = {"text": probe, **{c: round(float(v), 3) for c, v in zip(CLASSES, pz)}}
    print("owner probe", res["owner_probe"], flush=True)
    torch.save({"head": head.state_dict(), "mean": mu, "sd": sd, "brain": name, "classes": CLASSES, "result": res,
                "window": WINDOW}, L.CKPT / f"intent_{name}_v2.pt")
    out = L.RESULTS / "intent_head_v2.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
