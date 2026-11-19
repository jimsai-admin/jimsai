"""copy_answer.py — the answer is not predicted: it is copied from what is there.

rows_accept (2026-11-16) found the Prediction Trap is not mostly invented words: half of the made-up answers on
full histories with the evidence removed use only words that ARE in the memory the reader cited. So the step
that fails is choosing WHICH stored thing answers the question. Here the reader is no longer allowed to write
the answer at all; it may only point.

  free      the reader answers from the finder's top 5 as now (the baseline; prediction writes the answer)
  copy      the same reader, but every word it emits must continue ONE contiguous piece of text that is
            literally in one of the five memories (checked character by character, case and spacing aside);
            it may still say "I don't know." first. Its reply is the copied piece, and the citation is set by
            the code to the memory the piece was copied from - the citation is a fact, not a prediction.
            The reader only chooses where to point; it cannot produce anything that is not stored.
  checks    on the copied memory alone: the question's words found in it (the finder's coverage, literal),
            the reader's refusal probability with only that memory, the copy's confidence; and a re-read
            (the reader answers again from only that memory; "I don't know." -> refuse).
            Decisions fitted on one half of the questions and applied to the other, both ways.

Same cases as rows_accept.py (LongMemEval test half: full history, small stores 3/10/30 with the evidence
mixed in or not, and the 247 full histories with the evidence removed).
Score = right - wrong - made up.
Pass   copying (with or without a check) beats the best acceptance so far - a literal check that the answer's
       words are in the cited memory: full 13.4, mean 14.2, made up with evidence removed 13.8% - or
       halves made up with the evidence removed (37.2 -> <= 18.6) while keeping right >= 32.0 (the re-read)
Kill   copying makes up as often as free answering with the evidence removed (>= 30%): binding the question
       to the right memory is the problem, and where the answer's words come from does not matter
Saves results/copy_answer_<model>.json (numbers) and _cases.json (per case, with texts; not committed).
Run (Kaggle GPU, internet on): copy_answer.py --model /kaggle/jimsai-1b7-v2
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

import live_train as L
from llm_reader import SIZES, SYSTEM, recall_f1
from lme import load
from memory_index import MemoryIndex, background_df


def nz(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--top", type=int, default=64, help="candidate tokens looked at per step when copying")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (does every step run)")
    a = ap.parse_args()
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
    ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    text_of = {}
    tt = lambda i: text_of.setdefault(i, tok.decode([i]))
    mark = "@@MEMS@@"
    shell = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{mark}\nQuestion: QQQQ"}],
                                    tokenize=False, add_generation_prompt=True)
    head_txt, rest = shell.split(mark)
    head, idk = ids_of(head_txt), ids_of("I don't know.")
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))

    def prompt(question: str, mems: list[str]) -> list[int]:
        out = list(head)
        for i, m in enumerate(mems):
            out += ids_of(f"[{i + 1}]") + ids_of(f" {m[:500]}\n")
        if not mems:
            out += ids_of("(no memories)\n")
        return out + ids_of(rest.replace("QQQQ", question))

    @torch.no_grad()
    def free(question: str, mems: list[str]) -> str:
        ids = torch.tensor([prompt(question, mems)], device=dev)
        out, gen = lm(input_ids=ids, use_cache=True), []
        while len(gen) < 64:
            nxt = int(out.logits[0, -1].argmax())
            if nxt in eos:
                break
            gen.append(nxt)
            out = lm(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=out.past_key_values, use_cache=True)
        return tok.decode(gen, skip_special_tokens=True).strip()

    def whole(span: str, mn: str) -> bool:
        """The piece sits in the memory on word boundaries (not half a word)."""
        span = span.rstrip(".,;:!?\"' ")
        return bool(span) and re.search(r"(?<![a-z0-9])" + re.escape(span) + r"(?![a-z0-9])", mn) is not None

    @torch.no_grad()
    def copy(question: str, mems: list[str]):
        """-> (copied piece or None, index of the memory it is in, its mean log-probability).
        Every emitted token must keep the reply a contiguous piece of one memory's text."""
        mn = [nz(m[:500]) for m in mems]
        ids = torch.tensor([prompt(question, mems)], device=dev)
        out, txt, lps = lm(input_ids=ids, use_cache=True), "", []
        for _ in range(48):
            logp = torch.log_softmax(out.logits[0, -1].float(), -1)
            vals, cand = logp.topk(a.top)
            can_stop = any(whole(nz(txt), m) for m in mn)
            pick = None
            for v, i in zip(vals.tolist(), cand.tolist()):
                t = tt(i)
                if i in eos or "[" in t or "\n" in t:          # the reader wants to stop (or cite): allowed once the piece is whole
                    if can_stop:
                        break
                    continue
                s = nz(txt + t)
                if s and any(s in m for m in mn):
                    pick = (i, v)
                    break
            if pick is None:
                break
            txt += tt(pick[0])
            lps.append(pick[1])
            out = lm(input_ids=torch.tensor([[pick[0]]], device=dev), past_key_values=out.past_key_values, use_cache=True)
        span = nz(txt).rstrip(".,;:!?\"' ")
        where = [j for j, m in enumerate(mn) if whole(span, m)]
        if not where:
            return None, None, 0.0
        return txt.strip().rstrip(".,;:!?\"' "), where[0], sum(lps) / max(len(lps), 1)

    @torch.no_grad()
    def refusal(question: str, mems: list[str]) -> float:
        x = torch.tensor([prompt(question, mems) + idk], device=dev)
        lp = torch.log_softmax(lm(input_ids=x).logits[0, -len(idk) - 1:-1].float(), -1)
        return float(lp.gather(1, x[0, -len(idk):, None]).sum().exp())

    names = ["question_words_in_copied_memory", "words_copied", "refusal_probability_on_copied_memory", "copy_confidence"]

    bg = background_df()
    data = [q for q in load("s") if q["split"] == "test"]
    rng = random.Random(7)
    cases = []
    for qi, q in enumerate(data):                      # exactly rows_accept.py's cases (same seed, same order)
        present = not q["abstention"]
        stores = [("full", q["memories"], set(q["evidence"]), present)]
        ev = [i for i in q["evidence"] if i < len(q["memories"])]
        rest_ = [i for i in range(len(q["memories"])) if i not in set(ev)]
        for z in SIZES:
            others = rng.sample(rest_, min(z, len(rest_)))
            if present and ev and z > len(ev):
                stores.append((z, [q["memories"][i] for i in ev + others[:z - len(ev)]], set(range(len(ev))), True))
            stores.append((z, [q["memories"][i] for i in others], set(), False))
        if present and ev:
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
        question, store, shown, gold = c["q"]["question"], c["store"], c["top"], c["q"]["answers"][0]
        mems = [store[j] for j in shown]
        o = free(question, mems)
        r = {"fold": c["fold"], "size": c["size"], "present": c["present"], "type": c["q"].get("type", ""),
             "question": question, "gold": gold, "free": o, "free_said": not refuses(o) and bool(o),
             "copy": None, "copy_said": False, "copied_evidence": False, "feat": None, "reread_refuses": False}
        r["free_right"] = c["present"] and r["free_said"] and recall_f1(o, gold)[0] >= 0.5
        if r["free_said"]:
            span, j, conf = copy(question, mems)
            if span:
                r["copy"], r["copy_said"] = f"{span} [{j + 1}]", True
                r["copy_right"] = c["present"] and recall_f1(span, gold)[0] >= 0.5
                r["copied_evidence"] = shown[j] in c["evidence"]
                mj = store[shown[j]]
                r["feat"] = [c["cov"][shown[j]], len(span.split()), refusal(question, [mj]), conf]
                r["reread_refuses"] = refuses(free(question, [mj]))
        r.setdefault("copy_right", False)
        rows.append(r)
        if n % 100 == 0:
            print(f"  {n}/{len(cases)} {(time.time() - t0) / 60:.1f} min | {o[:50]!r} -> {r['copy']!r}", flush=True)

    stem = f"copy_answer_{a.model.rstrip('/').split('/')[-1]}{'_smoke' if a.limit else ''}"
    (L.RESULTS / f"{stem}_cases.json").write_text(json.dumps({"signals": names, "cases": rows}), encoding="utf-8")
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    pc = lambda k, n_: round(100 * k / max(n_, 1), 1)
    ans = [r for r in rows if r["copy_said"]]
    res = {"model": a.model, "cases": len(cases), "free_answers": sum(r["free_said"] for r in rows), "copied_answers": len(ans),
           "seconds_per_question": round((time.time() - t0) / max(len(cases), 1), 2)}
    accept = {}
    if ans:
        X, y = np.array([r["feat"] for r in ans], dtype=np.float64), np.array([r["copy_right"] for r in ans])
        fold, pres = np.array([r["fold"] for r in ans]), np.array([r["present"] for r in ans])
        fams = {"literal": [0, 1], "prediction_judging_itself": [2, 3], "all": [0, 1, 2, 3]}
        enough = all(min(int(y[fold == k].sum()), int((~y[fold == k]).sum())) >= 3 for k in (0, 1))
        if enough:
            res["chance_a_right_copy_scores_above_a_wrong_or_made_up_one"] = {
                n_: round(float(roc_auc_score(y, X[:, i])), 4) for i, n_ in enumerate(names)}
            for fam, cols in fams.items():
                ok, model_auc = np.zeros(len(ans), bool), []
                for k in (0, 1):
                    tr, te = fold != k, fold == k
                    m_, s_ = X[tr][:, cols].mean(0), X[tr][:, cols].std(0) + 1e-6
                    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((X[tr][:, cols] - m_) / s_, y[tr])
                    p_tr, p_te = clf.predict_proba((X[tr][:, cols] - m_) / s_)[:, 1], clf.predict_proba((X[te][:, cols] - m_) / s_)[:, 1]
                    A = max(sum(r["fold"] != k and r["present"] for r in rows), 1)
                    B = max(sum(r["fold"] != k and not r["present"] for r in rows), 1)
                    best, cut = -1e9, 0.5
                    for t in np.unique(p_tr):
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

    def tally(rs, out, right):
        A, B = [r for r in rs if r["present"]], [r for r in rs if not r["present"]]
        said = [r for r in A if out(r)]
        t = {"right_pct": pc(sum(r[right] for r in said), len(A)), "wrong_pct": pc(sum(not r[right] for r in said), len(A)),
             "refused_pct": pc(len(A) - len(said), len(A)), "made_up_pct": pc(sum(out(r) for r in B), len(B)), "n": [len(A), len(B)]}
        t["score"] = round(t["right_pct"] - t["wrong_pct"] - t["made_up_pct"], 1)
        return t

    outs = {"free": (lambda r: r["free_said"], "free_right"),
            "copy": (lambda r: r["copy_said"], "copy_right"),
            "copy_reread": (lambda r: r["copy_said"] and not r["reread_refuses"], "copy_right")}
    for fam in accept:
        outs[f"copy_accept_by_{fam}"] = (lambda r, d=accept[fam]: r["copy_said"] and d[id(r)], "copy_right")
    full, gone = [r for r in rows if r["size"] == "full"], [r for r in rows if r["size"] == "full_no_evidence"]
    res["modes"] = {}
    for name, (out, right) in outs.items():
        f = tally(full, out, right)
        small = {str(z): tally([r for r in rows if r["size"] == z], out, right) for z in SIZES}
        types = sorted({r["type"] for r in full if r["present"]})
        res["modes"][name] = {"score_full": f["score"], "score_mean_full_and_small": round((f["score"] + sum(t["score"] for t in small.values())) / 4, 1),
                              "score_full_with_all_260_absent_cases": tally(full + gone, out, right)["score"], "full_history": f,
                              "full_history_with_evidence_removed_made_up_pct": pc(sum(out(r) for r in gone), len(gone)),
                              "small_stores": small,
                              "right_pct_by_type_full": {t: tally([r for r in full if r["type"] == t], out, right)["right_pct"] for t in types}}
    sp = [r for r in full if r["present"] and r["copy_said"]]
    res["copied_from_an_evidence_memory_pct_full"] = pc(sum(r["copied_evidence"] for r in sp), len(sp))
    res["free_right_but_copy_not_pct_full"] = pc(sum(r["free_right"] and not r["copy_right"] for r in full if r["present"]),
                                                 sum(r["present"] for r in full))
    print(json.dumps({k: v for k, v in res.items() if k != "modes"}, indent=1), flush=True)
    for name, v in res["modes"].items():
        print(name, json.dumps({k: v[k] for k in ("score_full", "score_mean_full_and_small", "full_history",
                                                  "full_history_with_evidence_removed_made_up_pct")}), flush=True)
    (L.RESULTS / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
