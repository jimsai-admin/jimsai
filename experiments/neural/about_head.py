"""about_head.py — does a question ask about the PERSON (their life, people, things), or is it general?

Mixed messages (a personal and a general question together) count as about the person.
A person does not search their memories to add 2 + 7. The meaning finder always shows the nearest memories,
and with 200 other memories stored "What is 2 + 7?" read a stranger's numbers and said 19. Similarity alone
cannot gate it (gate_bench.py: keeping 95% of real evidence still shows memories to 68% of general questions,
and to all four of the owner's). Whether a question is about the person is learned here from data:
  about the person  LongMemEval questions (first-person questions about one's own history)
  general           GSM8K, ARC-Challenge and ARC-Easy, terse sums from GSM8K's calculator steps, everyday
                    conversation openers (smoltalk everyday-conversations), OpenAssistant oasst2 first prompts
  model             logistic regression on the finder's own question embedding (bge-small, already computed
                    for finding), trained on the TRAIN halves; TEST halves and the owner's 11 questions reported
Saves checkpoints/about_head.pt (the core shows memories only to questions about the person) and
results/about_head.json.
Run (Kaggle, internet on): about_head.py
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

from finder_bench import MODELS, OWNER_QS
from lme import load

HERE = Path(__file__).parent
NAME = "BAAI/bge-small-en-v1.5"
OWNER_GENERAL = ["What is 2 + 7?", "2 + 6 =?", "2 + 7 =?", "Tell me a story?", "hi"]


def main() -> int:
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    qp = next(q for n, q, _ in MODELS if n == NAME)
    m = SentenceTransformer(NAME, device="cuda" if torch.cuda.is_available() else "cpu")
    enc = lambda xs: torch.tensor(m.encode([qp + x for x in xs], batch_size=256, normalize_embeddings=True,
                                           convert_to_numpy=True, show_progress_bar=False))
    rng = random.Random(4)
    data = {"train": [], "test": []}
    for which in ("s", "oracle"):
        for q in load(which):
            data[q["split"]].append((q["question"], 1, "longmemeval"))

    def terse(split, n):
        out = []
        for r in load_dataset("openai/gsm8k", "main", split=split):
            hit = re.findall(r"<<([^=<>]+)=([^<>]+)>>", r["answer"])
            if hit:
                e = hit[0][0].strip()
                out.append(rng.choice([f"{e}=?", f"{e} =?", f"what is {e}", f"{e}"]))
            if len(out) >= n:
                break
        return out
    for split, src in (("train", "train"), ("test", "test")):
        gs = load_dataset("openai/gsm8k", "main", split=src).shuffle(seed=1).select(range(600))
        data[split] += [(r["question"], 0, "gsm8k") for r in gs]
        data[split] += [(t, 0, "terse_sum") for t in terse(src, 600)]
        for cfg in ("ARC-Challenge", "ARC-Easy"):
            arc = load_dataset("allenai/ai2_arc", cfg, split=src).shuffle(seed=1).select(range(300))
            data[split] += [(r["question"], 0, "arc") for r in arc]
    conv = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train").shuffle(seed=2).select(range(1200))
    opener = [next(x["content"] for x in r["messages"] if x["role"] == "user") for r in conv]
    data["train"] += [(t, 0, "everyday") for t in opener[:600]]
    data["test"] += [(t, 0, "everyday") for t in opener[600:]]
    oa = [r["text"] for r in load_dataset("OpenAssistant/oasst2", split="train")
          if r["parent_id"] is None and r["lang"] == "en"][:1200]
    data["train"] += [(t[:500], 0, "oasst2") for t in oa[:600]]
    data["test"] += [(t[:500], 0, "oasst2") for t in oa[600:]]

    # one message holding a personal and a general question is about the person (its personal part needs the
    # memories): built from each half's own questions, as the reader's mixed examples are (llm_ground_train.py)
    for split in ("train", "test"):
        pers = [t for t, l, _ in data[split] if l == 1]
        gen = [t for t, l, src in data[split] if l == 0 and src in ("terse_sum", "everyday", "gsm8k") and len(t) < 200]
        for _ in range(600):
            a, b = rng.choice(pers), rng.choice(gen)
            join = rng.choice([" and ", " ", ", also ", "? and "])
            data[split].append(((a + join + b) if rng.random() < 0.5 else (b + join + a), 1, "mixed"))
    # mixed messages are NOT trained on (one summary vector averages the personal part away: trained on, GSM8K
    # fell 93.3 -> 75.2% and the owner's mixed message still scored 0.33); they test the window scoring below
    fit = {sp: [d for d in data[sp] if d[2] != "mixed"] for sp in data}
    X = {sp: enc([t for t, _, _ in fit[sp]]) for sp in fit}
    y = {sp: torch.tensor([l for _, l, _ in fit[sp]]).float() for sp in fit}
    w = torch.zeros(X["train"].shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos = float(y["train"].mean())
    weight = torch.where(y["train"] == 1, 0.5 / pos, 0.5 / (1 - pos))          # both kinds count equally
    opt = torch.optim.LBFGS([w, b], max_iter=300)

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(X["train"] @ w + b, y["train"], weight=weight)
                + 1e-3 * w.pow(2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    def score(texts: list[str], n: int) -> list[float]:
        """About-the-person probability of a message: the most personal of the whole message and its windows of
        n words (half overlapping), so a personal part inside a mixed message is not averaged away (n = 0: whole
        message only)."""
        parts, owner_of = [], []
        for i, t in enumerate(texts):
            ws = t.split()
            pieces = [t] + ([" ".join(ws[j:j + n]) for j in range(0, max(1, len(ws) - n + 1), max(1, n // 2))]
                            if n and len(ws) > n else [])
            parts += pieces
            owner_of += [i] * len(pieces)
        with torch.no_grad():
            pp = torch.sigmoid(enc(parts) @ w + b).tolist()
        best = [0.0] * len(texts)
        for i, v in zip(owner_of, pp):
            best[i] = max(best[i], v)
        return best

    def group_acc(split, n):
        ps = score([t for t, _, _ in data[split]], n)
        by = {}
        for (t, l, src), pi in zip(data[split], ps):
            by.setdefault(src, []).append((pi >= 0.5) == bool(l))
        return {k: 100 * sum(v) / len(v) for k, v in by.items()}

    def kind_mean(acc):                     # about the person / general / mixed count equally
        gen = [v for k, v in acc.items() if k not in ("longmemeval", "mixed")]
        return (acc["longmemeval"] + sum(gen) / len(gen) + acc["mixed"]) / 3
    train_by_n = {n: group_acc("train", n) for n in (0, 3, 4, 6, 8)}
    n_best = max(train_by_n, key=lambda n: kind_mean(train_by_n[n]))
    by = group_acc("test", n_best)
    owner_q = [q for q, _ in OWNER_QS] + ["What is my full name?", "What is my sister's name?", "middle name? and what is 2 + 4=?"]
    po = score(owner_q + OWNER_GENERAL, n_best)
    res = {"model": NAME, "train": len(data["train"]), "test": len(data["test"]), "window_words": n_best,
           "train_kind_mean_by_window": {str(n): round(kind_mean(v), 1) for n, v in train_by_n.items()},
           "test_right_pct_by_source": {k: round(v, 1) for k, v in by.items()},
           "test_whole_message_only": {k: round(v, 1) for k, v in group_acc("test", 0).items()},
           "owner_about_them": {q: round(x, 3) for q, x in zip(owner_q, po[:len(owner_q)])},
           "owner_general": {q: round(x, 3) for q, x in zip(OWNER_GENERAL, po[len(owner_q):])}}
    print(json.dumps(res, indent=1), flush=True)
    torch.save({"w": w.detach(), "b": b.detach(), "model": NAME, "window": n_best, "result": res}, HERE / "checkpoints" / "about_head.pt")
    (HERE / "results" / "about_head.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if Path("/kaggle/working").exists():
        import shutil
        shutil.copy(HERE / "checkpoints" / "about_head.pt", "/kaggle/working/about_head.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
