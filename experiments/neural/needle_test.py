"""needle_test.py — persistent episodic memory: are facts told once still usable much later?

200 real held-out sentences are told once (stored as the model's own hidden states + next
word, no capacity limit). Then N other unseen sentences are heard (N = 1k, 5k, 20k, i.e. ~25k
to ~500k words of distance). Recall = complete each fact from its cut prefix in a new context.
This measures how far JimsAI's working memory reaches beyond the model's 64-token window.
θ, λ from fast_memory.py (chosen on conversation text). Run after consolidation_test.py setup.
"""
import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import consolidation_test as C  # noqa: E402
from memlm import MemLM  # noqa: E402
torch.set_num_threads(2)
C.TOPK = int(sys.argv[1]) if len(sys.argv) > 1 else 0

vocab = json.loads((L.CKPT / "vocab.json").read_text(encoding="utf-8"))
m = MemLM(len(vocab), max_len=128); m.load_state_dict(torch.load(L.CKPT / "base_stream16.pt")["state"]); m.eval()
train, held = L.run_mdb.load("en")
facts, items = [], []
for s in held[:4000]:
    toks = L.tokenize(s)
    if not (8 <= len(toks) <= 30):
        continue
    half = len(toks) // 2
    cands = [(vocab[t], j) for j, t in enumerate(toks) if j >= half and t in vocab and t.isalpha() and vocab[t] > 500]
    if cands:
        j = max(cands)[1]; ids = [vocab.get(t, vocab[L.UNK]) for t in toks]
        facts.append(s); items.append(([vocab[L.BOS]] + ids[:j], ids[j]))
    if len(facts) == 200:
        break
store = C.Episodic(10 ** 9)
res = {"topk": C.TOPK, "never_told": C.probe(m, vocab, store, items)}
for s in facts:
    C.hear(m, vocab, store, s)
res["told_once"] = C.probe(m, vocab, store, items)
others, heard = train[-20000:], 0
for n in (1000, 5000, 20000):
    for s in others[heard:n]:
        C.hear(m, vocab, store, s)
    heard = n
    res[f"after_{n}_other_sentences"] = dict(C.probe(m, vocab, store, items), store_entries=int(store.vals.shape[0]))
    print(n, json.dumps(res[f"after_{n}_other_sentences"]), flush=True)
print(json.dumps(res), flush=True)
(L.RESULTS / f"needle_test{'_top' + str(C.TOPK) if C.TOPK else ''}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
