"""second_brain.py — one personal brain shared by every device (laptop, phone, car).

Each device runs the same small base model locally (CPU, ~tens of ms per query). The person's
memory is NOT inside any device: it is a set of rows in one shared store (here a SQLite file,
standing in for JimsAI's production database). A row is one memory entry: the model's own
hidden state at a word, the word that followed, and the document it came from.

  hear(text)      on any device -> rows written to the shared brain
  sync()          a device pulls the brain's rows (incremental)
  recall(prefix)  model + nearest-32 lookup over the brain's rows (fast memory, needle_test.py)
  forget(doc)     on any device -> that document's rows deleted from the brain

Checks (real held-out sentences, 16M-word English base):
  1. learned on the laptop, recalled on the phone: identical predictions on both devices
  2. learned in the car, recalled on the laptop
  3. forgotten from the phone: on every device, predictions for those facts are bit-for-bit
     those of a brain that never heard them; other facts unchanged
  4. storage per fact, sync time, recall latency
Run: .venv/Scripts/python.exe experiments/neural/second_brain.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(2)
THETA, LAM, TOPK = 0.3, 0.3, 32


class Brain:
    """The shared personal memory: rows in one database."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, doc TEXT, device TEXT, key BLOB, next INTEGER)")
        self.db.commit()

    def write(self, doc: str, device: str, keys: torch.Tensor, nxt: torch.Tensor) -> None:
        self.db.executemany("INSERT INTO rows (doc, device, key, next) VALUES (?, ?, ?, ?)",
                            [(doc, device, k.numpy().tobytes(), int(n)) for k, n in zip(keys, nxt)])
        self.db.commit()

    def forget(self, doc: str) -> int:
        n = self.db.execute("DELETE FROM rows WHERE doc = ?", (doc,)).rowcount
        self.db.commit()
        return n

    def read(self):
        return self.db.execute("SELECT id, key, next FROM rows ORDER BY id").fetchall()


class Device:
    """One device: the shared base model + a synced copy of the brain's rows."""

    def __init__(self, name: str, model, vocab, brain: Brain):
        self.name, self.model, self.vocab, self.brain = name, model, vocab, brain
        self.keys = torch.zeros(0, model.embed.weight.shape[1])
        self.vals = torch.zeros(0, dtype=torch.long)

    @torch.no_grad()
    def hear(self, doc: str, text: str) -> None:
        ids = torch.tensor(L.encode(text, self.vocab)[:128])[None]
        h = self.model.hidden(ids[:, :-1])[0].cpu()
        self.brain.write(doc, self.name, h, ids[0, 1:])

    def sync(self) -> float:
        t0 = time.perf_counter()
        rows = self.brain.read()
        d = self.model.embed.weight.shape[1]
        self.keys = torch.tensor([list(torch.frombuffer(bytearray(k), dtype=torch.float32)) for _, k, _ in rows]) if rows else torch.zeros(0, d)
        self.vals = torch.tensor([n for _, _, n in rows], dtype=torch.long)
        return time.perf_counter() - t0

    @torch.no_grad()
    def recall(self, prefix_ids: list[int]) -> torch.Tensor:
        h = self.model.hidden(torch.tensor(prefix_ids)[None])[0, -1].cpu()
        p = self.model.out.log_prob(h[None].to(self.model.embed.weight.device))[0].exp().cpu()
        if len(self.vals):
            sims = self.keys @ h
            vals = self.vals
            if sims.numel() > TOPK:
                sims, idx = sims.topk(TOPK)
                vals = vals[idx]
            w = torch.softmax(THETA * sims, dim=0)
            p = (1 - LAM) * p + LAM * torch.zeros_like(p).index_add_(0, vals, w)
        return p


def facts_from(held, vocab, start, n):
    out = []
    for s in held[start:]:
        toks = L.tokenize(s)
        if not (8 <= len(toks) <= 30):
            continue
        half = len(toks) // 2
        cands = [(vocab[t], j) for j, t in enumerate(toks) if j >= half and t in vocab and t.isalpha() and vocab[t] > 500]
        if cands:
            j = max(cands)[1]
            ids = [vocab.get(t, vocab[L.UNK]) for t in toks]
            out.append((s, [vocab[L.BOS]] + ids[:j], ids[j]))
        if len(out) == n:
            break
    return out


def top10(dev: Device, facts) -> float:
    ok = 0
    for _, prefix, tgt in facts:
        p = dev.recall(prefix)
        ok += int((p > p[tgt]).sum()) < 10
    return round(100 * ok / len(facts), 1)


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    model, vocab, _ = load_checkpoint(L.CKPT / "base_stream16.pt", vocab)
    _, held = L.run_mdb.load("en")
    laptop_facts = facts_from(held, vocab, 0, 50)
    car_facts = facts_from(held, vocab, 1500, 50)
    res = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        brain = Brain(Path(tmp) / "brain.sqlite")
        laptop, phone, car = (Device(n, model, vocab, brain) for n in ("laptop", "phone", "car"))
        res["never_told_top10_pct"] = top10(phone, laptop_facts)

        for i, (s, _, _) in enumerate(laptop_facts):          # 1. learned on the laptop
            laptop.hear(f"laptop-{i}", s)
        laptop.sync()
        res["sync_seconds_phone"] = round(phone.sync(), 3)
        same = all(torch.equal(laptop.recall(p), phone.recall(p)) for _, p, _ in laptop_facts)
        res["learned_on_laptop"] = {"laptop_top10_pct": top10(laptop, laptop_facts), "phone_top10_pct": top10(phone, laptop_facts),
                                    "identical_predictions_laptop_vs_phone": same}

        for i, (s, _, _) in enumerate(car_facts):              # 2. learned in the car
            car.hear(f"car-{i}", s)
        for dvc in (laptop, phone, car):
            dvc.sync()
        res["learned_in_car_recalled_on_laptop_top10_pct"] = top10(laptop, car_facts)

        forget = [f"laptop-{i}" for i in range(10)]            # 3. forgotten from the phone
        before_other = [laptop.recall(p) for _, p, _ in laptop_facts[10:]]
        removed = sum(brain.forget(doc) for doc in forget)
        for dvc in (laptop, phone, car):
            dvc.sync()
        ref_brain = Brain(Path(tmp) / "never.sqlite")          # a brain that never heard the forgotten facts
        ref = Device("reference", model, vocab, ref_brain)
        for i, (s, _, _) in enumerate(laptop_facts):
            if f"laptop-{i}" not in forget:
                ref.hear(f"laptop-{i}", s)
        for i, (s, _, _) in enumerate(car_facts):
            ref.hear(f"car-{i}", s)
        ref.sync()
        everything = laptop_facts + car_facts                  # every prediction, forgotten facts and the rest
        exact = all(torch.equal(d.recall(p), ref.recall(p)) for d in (laptop, phone, car) for _, p, _ in everything)
        others_same = all(torch.equal(a, laptop.recall(p)) for a, (_, p, _) in zip(before_other, laptop_facts[10:]))
        res["forgotten_from_phone"] = {"rows_removed": removed, "forgotten_facts_top10_pct": top10(car, laptop_facts[:10]),
                                       "every_device_bit_for_bit_equal_to_never_heard": exact,
                                       "other_facts_still_recalled_top10_pct": top10(car, laptop_facts[10:]),
                                       "other_predictions_unchanged_by_the_deletion": others_same}

        n_rows = len(brain.read())                             # 4. cost
        res["storage"] = {"rows": n_rows, "bytes_per_row": model.embed.weight.shape[1] * 4 + 16,
                          "kb_per_fact": round((n_rows * (model.embed.weight.shape[1] * 4 + 16)) / 1024 / 90, 1)}
        t0 = time.perf_counter()
        for _, p, _ in car_facts:
            car.recall(p)
        res["recall_ms_per_query_cpu"] = round(1000 * (time.perf_counter() - t0) / len(car_facts), 1)
        brain.db.close()
        ref_brain.db.close()
    print(json.dumps(res, indent=1), flush=True)
    (L.RESULTS / "second_brain.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
