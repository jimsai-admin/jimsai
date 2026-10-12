"""lambada_eval.py — understanding a passage: predict its last word (LAMBADA, Paperno et al. 2016).

LAMBADA passages (novels, CC-BY-4.0) were selected so the last word is guessable by people
who read the whole passage but NOT from the last sentence alone — it tests following a
discourse, not local grammar. Score = exact next-word accuracy (word-level, lowercased text).

Context limit (recorded): MLM - JimsAI was trained on 64-token windows, so a passage is read
in 64-token pieces; the model alone sees only the last piece. With fast memory, every piece's
hidden states (and the word that followed) are kept and blended in (θ, λ from fast_memory.py,
chosen on conversation text, not here).

Run: .venv/Scripts/python.exe experiments/neural/lambada_eval.py base_stream base_stream16 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM, load_checkpoint  # noqa: E402

torch.set_num_threads(2)
THETA, LAM, WIN = 0.3, 0.3, 64


@torch.no_grad()
def predict(model, ids: list[int]):
    """Return (p_model, p_with_fast_memory) for the word after `ids`."""
    hs, nxt = [], []
    pieces = [ids[i:i + WIN] for i in range(0, len(ids), WIN)]
    for k, piece in enumerate(pieces):
        h = model.hidden(torch.tensor(piece)[None])[0]
        hs.append(h)
        nxt.append(torch.tensor(piece[1:] + ([pieces[k + 1][0]] if k + 1 < len(pieces) else [-1])))
    H, N = torch.cat(hs), torch.cat(nxt).to(hs[0].device)
    q = H[-1]
    p = model.out.log_prob(q[None])[0].exp()
    keys, vals = H[:-1][N[:-1] >= 0], N[:-1][N[:-1] >= 0]
    if len(vals) == 0:
        return p, p
    w = torch.softmax(THETA * (keys @ q), dim=0)
    p_fast = torch.zeros_like(p).index_add_(0, vals, w)
    return p, (1 - LAM) * p + LAM * p_fast


def main() -> int:
    default_vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    texts = pq.read_table(HERE / "data" / "lambada" / "test.parquet").column("text").to_pylist()
    out = {"passages": len(texts)}
    for name in sys.argv[1:] or ["base_stream16"]:
        m, vocab, ck = load_checkpoint(L.CKPT / f"{name}.pt", default_vocab)
        items = []
        for t in texts:
            toks = L.tokenize(t)
            items.append(([vocab[L.BOS]] + [vocab.get(x, vocab[L.UNK]) for x in toks[:-1]], toks[-1]))
        in_vocab = [i for i, (_, w) in enumerate(items) if w in vocab]
        ok_m = ok_f = 0
        for i in in_vocab:
            ids, word = items[i]
            p, pf = predict(m, ids)
            p[vocab[L.UNK]] = 0
            pf[vocab[L.UNK]] = 0
            ok_m += int(p.argmax()) == vocab[word]
            ok_f += int(pf.argmax()) == vocab[word]
        n = len(items)
        out[name] = {"words_studied": ck.get("words"), "target_in_vocab_pct": round(100 * len(in_vocab) / n, 1),
                     "acc_model_pct": round(100 * ok_m / n, 2), "acc_with_fast_memory_pct": round(100 * ok_f / n, 2)}
        print(name, json.dumps(out[name]), flush=True)
    path = L.RESULTS / "lambada.json"                       # add to earlier results, never overwrite them
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
