"""explainer_examples.py — real, reproducible examples for the "How MLM - JimsAI works" page.

Everything shown on the page comes from running the actual model here (grown 10-layer brain,
grow_a): which memory rows fire for a word, what it predicts, fast memory before/after being
told something, a CLL concept link, and one full remember-and-understand answer (plus a miss).
Output: results/explainer_examples.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
from babylm_train import reply_logprobs  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
import paragraph_linked as PL  # noqa: E402

torch.set_num_threads(4)
NAME = "grow_a"


@torch.no_grad()
def main() -> int:
    model, vocab, ck = load_checkpoint(L.CKPT / f"{NAME}.pt")
    words = {i: w for w, i in vocab.items()}
    out = {"model": NAME, "layers": len(model.blocks), "memory_rows": model.memory.n_rows,
           "rows_firing_per_word": model.memory.k * model.memory.heads, "lifetime_words": ck.get("lifetime_words")}

    # 1. One sentence through the model: which rows fire, what it predicts next.
    prompt = "the band released their first"
    ids = L.encode(prompt, vocab)[:-1]
    h = model.hidden(torch.tensor(ids)[None])[0]
    rows = model.memory.last_rows[-1].tolist()
    p = model.out.log_prob(h[-1:])[0].exp().cpu()
    p[vocab[L.UNK]] = 0
    v, i = p.topk(6)
    out["next_word"] = {"prompt": prompt, "rows_fired_for_last_word": rows[:12], "n_rows_fired": len(rows),
                        "top_predictions": [[words[j], round(float(x), 4)] for x, j in zip(v.tolist(), i.tolist())]}

    # 2. Fast memory: told once, used later in a new context.
    told = "my aunt grace keeps her garden tools in the blue shed behind the school."
    probe = "my aunt grace keeps her garden tools in the blue"
    target = "shed"
    ids_t = torch.tensor(L.encode(told, vocab))[None]
    keys = model.hidden(ids_t[:, :-1])[0].cpu()
    vals = ids_t[0, 1:]
    q = model.hidden(torch.tensor(L.encode(probe, vocab)[:-1])[None])[0, -1].cpu()
    p0 = model.out.log_prob(q[None].to(model.embed.weight.device))[0].exp().cpu()
    w = torch.softmax(0.3 * (keys @ q), dim=0)
    p1 = 0.7 * p0 + 0.3 * torch.zeros_like(p0).index_add_(0, vals, w)
    rank = lambda pp: int((pp > pp[vocab[target]]).sum()) + 1
    out["fast_memory"] = {"told_once": told, "later_prompt": probe, "target": target, "target_in_vocab": target in vocab,
                          "before": {"p": round(float(p0[vocab[target]]), 4), "rank": rank(p0)},
                          "after": {"p": round(float(p1[vocab[target]]), 4), "rank": rank(p1)},
                          "stored_rows": int(len(vals))}

    # 3. CLL concept link between a question and a differently worded sentence.
    sh = PL.cll()
    qa = "Who founded the company in 1998?"
    sa = "The company was started by Larry Page and Sergey Brin."
    cq, lq = sh.encode(qa, mode="query")
    cs, ls_ = sh.encode(sa, mode="document")
    out["cll"] = {"question": qa, "sentence": sa, "question_concepts": sorted(cq), "sentence_concepts": sorted(cs),
                  "shared": sorted(set(cq) & set(cs)),
                  "yoruba_question": "Ta ni o da ile-ise naa sile?",
                  "yoruba_concepts": sorted(sh.encode("Ta ni o da ile-ise naa sile?", mode="query")[0])}

    # 4. One full remember-and-understand answer (and one miss), same setup as paragraph_linked.py.
    import pyarrow.parquet as pq
    rows_sq = pq.read_table(PL.SQUAD).to_pylist()
    rng = random.Random(7)
    answerable = [r for r in rows_sq if r["answers"]["text"]]
    by_ctx = {}
    for r in answerable:
        by_ctx.setdefault(r["context"], []).append(r)
    contexts = rng.sample(sorted(by_ctx), 60)
    items = [(c, rng.choice(by_ctx[c])) for c in contexts]
    told_answers = [r["answers"]["text"][0] for _, r in items]
    cands = []
    for k, (_, r) in enumerate(items):
        gold = r["answers"]["text"][0]
        others = [a for j, a in enumerate(told_answers) if j != k and a.lower() != gold.lower()]
        cands.append([gold] + rng.sample(others, 9))
    idx = PL.ConceptIndex(sh)
    for c, _ in items:
        idx.add(c)
    shown = {"hit": None, "miss": None}
    for k, ((c, r), cs_) in enumerate(zip(items, cands)):
        j = idx.link(r["question"])
        ctx = PL.fit(items[j][0], vocab, 200) + " " + r["question"]
        cond = reply_logprobs(model, vocab, [ctx] * 10, cs_)
        marg = reply_logprobs(model, vocab, [""] * 10, cs_)
        sc = [a - b for a, b in zip(cond, marg)]
        best = max(range(10), key=sc.__getitem__)
        kind = "hit" if (j == k and best == 0) else ("miss" if j == k else None)
        if kind and shown[kind] is None:
            order = sorted(range(10), key=lambda t: -sc[t])
            shown[kind] = {"question": r["question"], "linked_paragraph_start": items[j][0][:320],
                           "cll_linked_the_right_paragraph": j == k, "true_answer": cs_[0],
                           "ranking": [[cs_[t], round(sc[t], 2), t == 0] for t in order]}
        if all(shown.values()):
            break
    out["remember_and_understand"] = shown
    (L.RESULTS / "explainer_examples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
