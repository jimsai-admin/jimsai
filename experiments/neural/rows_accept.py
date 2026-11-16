"""rows_accept.py — prediction proposes; what is actually THERE accepts.

The Prediction Trap, measured on our own reader (v2, LongMemEval test half, full history): it gets 37.2% right,
and when a question's evidence is taken out of the history it still answers 37.2% of the time. A plausible
memory is enough for a predictor. Every fix tried so far was the predictor judging itself (its own "I don't
know", its confidence, a re-read). The memory rows tested this month were also used as predictors (votes for
the next word). Here they are used for the one thing a predictor cannot do: say whether something is there.

  propose   the reader answers from the finder's top 5, as now, and cites.
  rows      each cited memory is read once, alone: every word leaves a row (the network's state, the word).
  accept    the answer goes out only if it is in the rows:
              answer in rows     for each word of the answer: among the cited memory's rows that hold that very
                                 word, how close is the nearest one to the state the reader was in when it said
                                 it (no such row = 0: the word is not there)
              question in rows   for each word of the question: how close is the nearest row of the cited
                                 memory (is what was ASKED there, not just what was said)
            against exact word presence (answer words / question words found in the cited memory) and against
            the predictor judging itself (its refusal probability on the cited memories, its confidence, a
            re-read of only what it cited).

How each signal separates right answers from wrong and made-up ones is reported directly. To turn signals into
a decision, a logistic model and its cut-off are fitted on one half of the questions and applied to the other
half, both ways (nothing is picked on the questions it is scored on).
Score = right - wrong - made up; made-up answers also on the 247 full histories with the evidence removed.
Pass     acceptance by rows clearly better than the predictor judging itself (score, and made up with the
         evidence removed), without losing the small stores
Kill     rows separate right from not-right no better than the predictor's own signals
Saves results/rows_accept_<model>.json.
Run (Kaggle GPU, internet on): rows_accept.py --model /kaggle/jimsai-1b7-v2
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import live_train as L
from llm_reader import SIZES, SYSTEM, recall_f1
from lme import load
from memory_index import MemoryIndex, background_df
from written_answers import norm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--layers", default="8,12,16,20,23")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (does every step run)")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.model.startswith("/") and not Path(a.model).exists():      # an earlier Kaggle run's output: find where it is mounted
        hits = glob.glob(f"/kaggle/input/**/{Path(a.model).name}/config.json", recursive=True)
        if hits:
            a.model = str(Path(hits[0]).parent)
            print("model found at", a.model, flush=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).to(dev).eval()
    import grow_rows
    grow_rows.maybe_attach(lm, a.model)
    eos = lm.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    LAY = [int(v) for v in a.layers.split(",")]
    ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    word = lambda i: tok.decode([i]).strip().lower()
    mark = "@@MEMS@@"
    shell = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{mark}\nQuestion: QQQQ"}],
                                    tokenize=False, add_generation_prompt=True)
    head_txt, rest = shell.split(mark)
    head, idk = ids_of(head_txt), ids_of("I don't know.")
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))
    cited = lambda o, shown: sorted({int(x) - 1 for x in re.findall(r"\[(\d+)\]", o) if 0 < int(x) <= len(shown)})

    def prompt(question: str, mems: list[str]) -> list[int]:
        out = list(head)
        for i, m in enumerate(mems):
            out += ids_of(f"[{i + 1}]") + ids_of(f" {m[:500]}\n")
        if not mems:
            out += ids_of("(no memories)\n")
        return out + ids_of(rest.replace("QQQQ", question))

    # where states sit in general text, so closeness means more than "both are text"
    mu, sd = {}, {}
    with torch.no_grad():
        texts = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t.split()) > 30][:200]
        tot, sq, cnt = {l: 0.0 for l in LAY}, {l: 0.0 for l in LAY}, 0
        for t in texts:
            ids = ids_of(t)[:256]
            hs = lm(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
            for l in LAY:
                z = hs[l + 1][0].float()
                tot[l], sq[l] = tot[l] + z.sum(0), sq[l] + (z * z).sum(0)
            cnt += len(ids)
        for l in LAY:
            mu[l] = tot[l] / cnt
            sd[l] = (sq[l] / cnt - mu[l] ** 2).clamp_min(1e-8).sqrt()
    unit = lambda h, l: F.normalize((h.float() - mu[l]) / sd[l], dim=-1)

    @torch.no_grad()
    def states(ids):
        """A text read alone -> per layer, the state after each word."""
        hs = lm(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
        return {l: unit(hs[l + 1][0], l) for l in LAY}

    @torch.no_grad()
    def answer(question: str, mems: list[str]):
        """-> the reply, its words, the state the reader was in when it said each word, its mean log-probability."""
        ids = torch.tensor([prompt(question, mems)], device=dev)
        out = lm(input_ids=ids, use_cache=True, output_hidden_states=True)
        gen, H, lp = [], {l: [] for l in LAY}, []
        while True:
            logp = torch.log_softmax(out.logits[0, -1].float(), -1)
            nxt = int(logp.argmax())
            if nxt in eos or len(gen) >= 64:
                break
            gen.append(nxt)
            lp.append(float(logp[nxt]))
            for l in LAY:
                H[l].append(out.hidden_states[l + 1][0, -1])
            out = lm(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=out.past_key_values, use_cache=True, output_hidden_states=True)
        return (tok.decode(gen, skip_special_tokens=True).strip(), gen,
                {l: unit(torch.stack(H[l]), l) for l in LAY} if gen else None, sum(lp) / max(len(lp), 1))

    @torch.no_grad()
    def refusal(question: str, mems: list[str]) -> float:
        """The reader's probability of replying exactly "I don't know." with these memories in front of it."""
        x = torch.tensor([prompt(question, mems) + idk], device=dev)
        lp = torch.log_softmax(lm(input_ids=x).logits[0, -len(idk) - 1:-1].float(), -1)
        return float(lp.gather(1, x[0, -len(idk):, None]).sum().exp())

    def content_len(gen):
        """How many words of the reply come before its first citation."""
        for t, i in enumerate(gen):
            if "[" in tok.decode([i]):
                return t
        return len(gen)

    names = [f"{kind}_layer{l}" for l in LAY for kind in ("answer_in_rows", "question_in_rows")] + [
        "answer_words_in_memory", "question_words_in_memory", "refusal_probability_on_cited", "answer_confidence"]

    def features(question, mems, o, gen, H, conf, cov):
        M = [(ids, states(ids)) for ids in (ids_of(f" {m[:500]}\n") for m in mems)]
        held = [w_ for ids, _ in M for w_ in map(word, ids[1:])]                 # the word each row holds
        qs, cut, f = states(ids_of(question)), content_len(gen), []
        for l in LAY:
            keys, toks = torch.cat([S[l][:-1] for _, S in M]), torch.cat([S[l] for _, S in M])
            sup = []
            for t in range(cut):
                rows_ = [j for j, x in enumerate(held) if x == word(gen[t])]
                sup.append(float((keys[rows_] @ H[l][t]).max()) if rows_ else 0.0)
            f.append(sum(sup) / max(len(sup), 1))
            f.append(float((qs[l] @ toks.T).max(-1).values.mean()))
        said_words, there = norm(re.sub(r"\[\d+\]", " ", o)), {w_ for m in mems for w_ in norm(m[:500])}
        f.append(sum(w_ in there for w_ in said_words) / max(len(said_words), 1))
        f += [cov, refusal(question, mems), conf]
        return f

    bg = background_df()
    data = [q for q in load("s") if q["split"] == "test"]
    rng = random.Random(7)
    cases = []
    for qi, q in enumerate(data):                      # the reader benchmark's cases (llm_reader.py), same seed
        present = not q["abstention"]
        stores = [("full", q["memories"], set(q["evidence"]), present)]
        ev = [i for i in q["evidence"] if i < len(q["memories"])]
        rest_ = [i for i in range(len(q["memories"])) if i not in set(ev)]
        for z in SIZES:
            others = rng.sample(rest_, min(z, len(rest_)))
            if present and ev and z > len(ev):
                stores.append((z, [q["memories"][i] for i in ev + others[:z - len(ev)]], set(range(len(ev))), True))
            stores.append((z, [q["memories"][i] for i in others], set(), False))
        if present and ev:                             # the full history with the evidence taken out: nothing to answer from
            stores.append(("full_no_evidence", [q["memories"][i] for i in rest_], set(), False))
        for size, store, evidence, pres in stores:
            idx = MemoryIndex(None, bg)
            for m in store:
                idx.add(m)
            ranked = idx.rank(q["question"])[:a.k]
            cases.append({"q": q, "fold": qi % 2, "size": size, "present": pres, "top": [j for _, j in ranked],
                          "cov": {j: s / idx.total for s, j in ranked}, "evidence": evidence, "store": store})
    if a.limit:
        cases = cases[:a.limit]
    print(f"{len(cases)} cases", flush=True)

    rows, t0 = [], time.time()
    for n, c in enumerate(cases):
        question, store, shown = c["q"]["question"], c["store"], c["top"]
        o, gen, H, conf = answer(question, [store[j] for j in shown])
        said = not refuses(o) and bool(gen)
        rec, _ = recall_f1(o, c["q"]["answers"][0])
        r = {"fold": c["fold"], "size": c["size"], "present": c["present"], "said": said, "right": c["present"] and said and rec >= 0.5,
             "feat": None, "reread_refuses": False}
        if said:
            cites = cited(o, shown) or list(range(len(shown)))                   # no citation: everything it was shown
            mems = [store[shown[i]] for i in cites]
            r["feat"] = features(question, mems, o, gen, H, conf, max(c["cov"][shown[i]] for i in cites))
            r["reread_refuses"] = refuses(answer(question, mems)[0])
        rows.append(r)
        if n % 100 == 0:
            print(f"  {n}/{len(cases)} {(time.time() - t0) / 60:.1f} min | {o[:50]!r} | "
                  + (" ".join(f"{v:.2f}" for v in r["feat"]) if r["feat"] else "-"), flush=True)

    stem = f"rows_accept_{a.model.rstrip('/').split('/')[-1]}{'_smoke' if a.limit else ''}"
    (L.RESULTS / f"{stem}_cases.json").write_text(json.dumps({"signals": names, "cases": rows}), encoding="utf-8")     # numbers only, kept in case
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    pc = lambda k, n_: round(100 * k / max(n_, 1), 1)
    ans = [r for r in rows if r["said"]]
    X, y = np.array([r["feat"] for r in ans], dtype=np.float64), np.array([r["right"] for r in ans])
    fold, pres = np.array([r["fold"] for r in ans]), np.array([r["present"] for r in ans])
    res = {"model": a.model, "cases": len(cases), "answers_proposed": len(ans), "right_among_proposed_pct": pc(int(y.sum()), len(ans)),
           "seconds_per_question": round((time.time() - t0) / max(len(cases), 1), 2)}
    fams = {"rows": [i for i, n_ in enumerate(names) if "_in_rows" in n_],
            "exact_words": [names.index("answer_words_in_memory"), names.index("question_words_in_memory")],
            "prediction_judging_itself": [names.index("refusal_probability_on_cited"), names.index("answer_confidence")],
            "rows_and_exact_words": [i for i, n_ in enumerate(names) if "_in_" in n_],
            "all": list(range(len(names)))}
    enough = all(min(int(y[fold == k].sum()), int((~y[fold == k]).sum())) >= 3 for k in (0, 1))
    accept = {}
    if enough:
        hard = np.array([r["size"] in ("full", "full_no_evidence") for r in ans])
        auc = lambda m_, i: round(float(roc_auc_score(y[m_], X[m_, i])), 4) if 0 < int(y[m_].sum()) < int(m_.sum()) else None
        res["chance_a_right_answer_scores_above_a_wrong_or_made_up_one"] = {
            n_: {"all_stores": auc(np.ones(len(ans), bool), i), "full_history": auc(hard, i)} for i, n_ in enumerate(names)}
        for fam, cols in fams.items():
            ok, model_auc = np.zeros(len(ans), bool), []
            for k in (0, 1):                           # fitted on the other half of the questions
                tr, te = fold != k, fold == k
                m_, s_ = X[tr][:, cols].mean(0), X[tr][:, cols].std(0) + 1e-6
                clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((X[tr][:, cols] - m_) / s_, y[tr])
                p_tr, p_te = clf.predict_proba((X[tr][:, cols] - m_) / s_)[:, 1], clf.predict_proba((X[te][:, cols] - m_) / s_)[:, 1]
                A = max(sum(r["fold"] != k and r["present"] for r in rows), 1)
                B = max(sum(r["fold"] != k and not r["present"] for r in rows), 1)
                best, cut = -1e9, 0.5
                for t in np.unique(p_tr):              # the cut-off with the best right - wrong - made up on that half
                    acc = p_tr >= t
                    s = ((acc & y[tr]).sum() - (acc & ~y[tr] & pres[tr]).sum()) / A - (acc & ~pres[tr]).sum() / B
                    if s > best:
                        best, cut = s, t
                ok[te] = p_te >= cut
                model_auc.append(float(roc_auc_score(y[te], p_te)))
            accept[fam] = {id(r): bool(v) for r, v in zip(ans, ok)}
            res.setdefault("fitted_on_other_half_auc", {})[fam] = round(sum(model_auc) / 2, 4)
    else:
        print("too few answers of each kind to fit a decision (smoke run)", flush=True)

    def tally(rs, out):
        A, B = [r for r in rs if r["present"]], [r for r in rs if not r["present"]]
        said = [r for r in A if out(r)]
        t = {"right_pct": pc(sum(r["right"] for r in said), len(A)), "wrong_pct": pc(sum(not r["right"] for r in said), len(A)),
             "refused_pct": pc(len(A) - len(said), len(A)), "made_up_pct": pc(sum(out(r) for r in B), len(B)), "n": [len(A), len(B)]}
        t["score"] = round(t["right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
        return t

    outs = {"no_check": lambda r: r["said"], "reread_of_citations": lambda r: r["said"] and not r["reread_refuses"]}
    for fam in accept:
        outs[f"accept_by_{fam}"] = lambda r, d=accept[fam]: r["said"] and d[id(r)]
    full, gone = [r for r in rows if r["size"] == "full"], [r for r in rows if r["size"] == "full_no_evidence"]
    res["modes"] = {}
    for name, out in outs.items():
        f = tally(full, out)
        small = {str(z): tally([r for r in rows if r["size"] == z], out) for z in SIZES}
        wide = tally(full + gone, out)
        res["modes"][name] = {"score_full": f["score"], "score_mean_full_and_small": round((f["score"] + sum(t["score"] for t in small.values())) / 4, 1),
                              "score_full_with_all_260_absent_cases": wide["score"], "full_history": f,
                              "full_history_with_evidence_removed_made_up_pct": pc(sum(out(r) for r in gone), len(gone)),
                              "small_stores": small}
    print(json.dumps({k: v for k, v in res.items() if k != "modes"}, indent=1), flush=True)
    for name, v in res["modes"].items():
        print(name, json.dumps({k: v[k] for k in ("score_full", "score_mean_full_and_small", "score_full_with_all_260_absent_cases",
                                                  "full_history", "full_history_with_evidence_removed_made_up_pct")}), flush=True)
    (L.RESULTS / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
