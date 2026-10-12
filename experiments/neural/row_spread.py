"""row_spread.py — how many memory rows one user's documents touch, and how entangled they are.

For targeted unlearning, a deleted document's connected component in the document-row graph
should be small. Firing does not depend on personal values (memory is in the last block), so
this needs only forward passes. Reports rows touched by 1,000 held-out documents, mean rows
per document, and the component size of 20 random documents.

Run: .venv/Scripts/python.exe experiments/neural/row_spread.py base_stream base_qnorm_h4_1M ...
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
import torch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from memlm import MemLM  # noqa: E402
from unlearn_test import component  # noqa: E402
torch.set_num_threads(1)


def main() -> int:
    vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
    _, held = L.run_mdb.load("en")
    docs = held[:1000]
    out = {}
    for name in sys.argv[1:]:
        ck = torch.load(L.CKPT / f"{name}.pt")
        cfg = ck.get("config", {})
        m = MemLM(len(vocab), max_len=128, k=cfg.get("k", 32), mem_heads=cfg.get("mem_heads", 1), qnorm=cfg.get("qnorm", False))
        m.load_state_dict(ck["state"])
        m.eval()
        fired = []
        with torch.no_grad():
            for d in docs:
                m.hidden(torch.tensor(L.encode(d, vocab)[:128])[None])
                fired.append(m.memory.last_rows.reshape(-1).unique())
        allrows = set().union(*[set(f.tolist()) for f in fired])
        comps = [component(fired, {i}) for i in random.Random(0).sample(range(len(docs)), 20)]
        out[name] = {"rows_touched_by_1000_docs": len(allrows),
                     "mean_rows_per_doc": round(sum(len(f) for f in fired) / len(fired), 1),
                     "mean_component_docs": round(sum(len(c[0]) for c in comps) / len(comps), 1),
                     "mean_component_rows": round(sum(len(c[1]) for c in comps) / len(comps), 1)}
        print(name, json.dumps(out[name]), flush=True)
    (L.RESULTS / "row_spread.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
