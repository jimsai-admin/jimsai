"""read_alone.py — the reader reads every candidate memory ALONE; its own judgement decides what the final read sees.

Measured so far (v2 reader, LongMemEval test half, full history): right 37.2 / wrong 27.1 / refused 35.6,
made up 15.4 -> score -5.3. The word finder puts an evidence memory in its top 5 for ~74% of questions, and
showing the reader more memories does not help: at 20 it invents (made up 38.5), at 50 it collapses. So the
reader can only use what lands in five places, and what lands there is chosen by word overlap, not by the
reader.

Here the flow changes, not the weights. For each of the finder's top N memories the reader is asked the
question with that ONE memory in front of it (the setting it handles best), and we read off its own
probability of replying "I don't know." One short pass per memory, no generation. Then:

  finder5      the finder's top 5, as now (baseline, same decoding)
  alone5       the 5 memories the reader was least likely to refuse on, read together
  alone_pass   only memories the reader, alone with them, would more likely answer than refuse (at most 5);
               if there are none, the reply is "I don't know." (no setting: more likely than not)
  ..._verify   after an answer, the reader re-reads ONLY the memories it cited; if it then refuses, the reply
               is "I don't know." (an answer must stand on its own citations; no setting)
  alone5_reread  as alone5_verify, and the reply is the one given on the cited memories alone

Score = right - wrong - made up (the reader benchmark's cases and seed). Also reported: is an evidence
memory in the five (finder vs reader), how well the refusal probability separates evidence from other
memories, and what it looks like on questions whose answer is absent. The benchmark has only 13 absent
questions with a full history, so made-up answers are also measured on every answerable question with its
evidence taken out of the full history (247 more; reported apart, not part of the score).

First run (n 30): the reader's judgement finds evidence far better than the word finder (an evidence memory
shown 84.2% vs 73.7%; right 47.8 vs 37.2) but on the 13 absent questions it invents (made up 61.5 vs 15.4):
five tempting memories together make it answer where it would refuse each one alone. Hence the _verify modes.
Pass     a reader-chosen mode clearly above finder5 on full history without losing the small stores, and no
         more made-up answers than finder5 when the evidence is removed
Kill     the reader's own judgement of single memories ranks evidence no better than the word finder
Saves results/read_alone_verify_<model>_n<N>.json (and _cases.json: per-case numbers, no text).
Run (Kaggle GPU): read_alone.py --model /kaggle/jimsai-1b7-v2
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/kaggle/jimsai-1b7-v2")
    ap.add_argument("--n", type=int, default=30, help="how many of the finder's memories the reader reads alone")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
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
    mark = "@@MEMS@@"
    shell = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{mark}\nQuestion: QQQQ"}],
                                    tokenize=False, add_generation_prompt=True)
    head_txt, rest = shell.split(mark)
    head, idk = ids_of(head_txt), ids_of("I don't know.")

    def prompt(question: str, mems: list[str]) -> list[int]:
        out = list(head)
        for i, m in enumerate(mems):
            out += ids_of(f"[{i + 1}]") + ids_of(f" {m[:500]}\n")
        if not mems:
            out += ids_of("(no memories)\n")
        return out + ids_of(rest.replace("QQQQ", question))

    @torch.no_grad()
    def answer(question: str, mems: list[str]) -> str:
        ids = torch.tensor([prompt(question, mems)], device=dev)
        out = lm(input_ids=ids, use_cache=True)
        past, nxt, gen = out.past_key_values, int(out.logits[0, -1].argmax()), []
        while nxt not in eos and len(gen) < 64:
            gen.append(nxt)
            out = lm(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
        return tok.decode(gen, skip_special_tokens=True).strip()

    @torch.no_grad()
    def refusal(question: str, mems: list[str]) -> list[float]:
        """For each memory read alone: the reader's probability of replying exactly "I don't know."."""
        seqs, out = [prompt(question, [m]) + idk for m in mems], []
        for i in range(0, len(seqs), a.batch):
            part = seqs[i:i + a.batch]
            n = max(map(len, part))
            x = torch.tensor([[0] * (n - len(s)) + s for s in part], device=dev)          # padded on the left: every reply ends at the end
            att = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in part], device=dev)
            lp = torch.log_softmax(lm(input_ids=x, attention_mask=att).logits[:, -len(idk) - 1:-1].float(), -1)
            out += lp.gather(2, x[:, -len(idk):, None]).squeeze(2).sum(1).exp().tolist()
        return out

    with torch.no_grad():                              # padding must not change what the reader thinks of a memory
        q0, m0 = "What is my name?", ["user: My name is Ada.", "user: I live in Jos, and the harmattan has been dry this year, so I stay in."]
        one, two = refusal(q0, m0[:1])[0], refusal(q0, m0)[0]
        said, none = answer(q0, m0[:1]), answer(q0, m0[1:])
        print(f"padding check: refusal probability alone {one:.4f}, in a padded batch {two:.4f}; with the memory: {said!r}; without: {none!r}", flush=True)
        assert abs(one - two) < 0.02, "padding changes the reader's output"

    bg = background_df()
    data = [q for q in load("s") if q["split"] == "test"]
    rng = random.Random(7)
    cases = []
    for q in data:                                     # the reader benchmark's cases (llm_reader.py), same seed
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
            top = [j for _, j in idx.rank(q["question"])[:a.n]]
            cases.append({"q": q, "size": size, "present": pres, "top": top, "evidence": evidence, "store": store})
    if a.limit:
        cases = cases[:a.limit] + [c for c in cases if c["size"] == "full" and not c["present"]][:2] + [c for c in cases if c["size"] == "full_no_evidence"][:2]
    print(f"{len(cases)} cases, the reader reads the finder's top {a.n} alone, then {a.k} together", flush=True)

    modes = ("finder5", "finder5_verify", "alone5", "alone5_verify", "alone5_reread", "alone_pass")
    refuses = lambda o: bool(re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I))
    cited = lambda o, shown: sorted({int(x) - 1 for x in re.findall(r"\[(\d+)\]", o) if 0 < int(x) <= len(shown)})
    rows, t0, cache = [], time.time(), {}
    for n, c in enumerate(cases):
        question, store, top = c["q"]["question"], c["store"], c["top"]
        p_idk = refusal(question, [store[j] for j in top]) if top else []
        order = sorted(range(len(top)), key=lambda i: (p_idk[i], i))            # least likely to refuse first; ties: the finder's order
        chosen = {"finder5": top[:a.k], "alone5": [top[i] for i in order[:a.k]],
                  "alone_pass": [top[i] for i in order[:a.k] if p_idk[i] < 0.5]}
        r = {"size": c["size"], "present": c["present"], "type": c["q"].get("type", ""),
             "p_evidence": [p_idk[i] for i in range(len(top)) if top[i] in c["evidence"]],
             "p_other": [p_idk[i] for i in range(len(top)) if top[i] not in c["evidence"]],
             "evidence_in_store_top": sum(j in c["evidence"] for j in top), "evidence_total": len(c["evidence"])}
        cache.clear()

        def read(shown):
            key = tuple(shown)
            if key not in cache:
                cache[key] = answer(question, [store[j] for j in shown])
            return cache[key]
        for mode in modes:
            src = mode.split("_")[0] if mode.endswith(("_verify", "_reread")) else mode
            shown = chosen[src]
            o = "I don't know." if mode == "alone_pass" and not shown else read(shown)
            if src != mode and not refuses(o) and cited(o, shown):       # the reader re-reads only what it cited
                only = [shown[i] for i in cited(o, shown)]
                again = read(only)
                if refuses(again):
                    o = "I don't know."
                elif mode.endswith("_reread"):
                    o, shown = again, only
            said = not refuses(o)
            rec, _ = recall_f1(o, c["q"]["answers"][0])
            cites = cited(o, shown)
            r[mode] = {"said": said, "right": c["present"] and said and rec >= 0.5, "out": o,
                       "hit": any(j in c["evidence"] for j in shown), "all": bool(c["evidence"]) and c["evidence"] <= set(shown),
                       "cited_evidence": any(shown[i] in c["evidence"] for i in cites)}
        rows.append(r)
        if n % 100 == 0:
            print(f"  {n}/{len(cases)} {(time.time() - t0) / 60:.1f} min | " + " | ".join(f"{m}: {r[m]['out'][:40]!r}" for m in modes), flush=True)

    pc = lambda k, n_: round(100 * k / max(n_, 1), 1)

    def tally(rs, mode):
        A, B = [r for r in rs if r["present"]], [r for r in rs if not r["present"]]
        said = [r for r in A if r[mode]["said"]]
        t = {"answerable": {"n": len(A), "right_pct": pc(sum(r[mode]["right"] for r in said), len(A)),
                            "wrong_pct": pc(sum(not r[mode]["right"] for r in said), len(A)),
                            "refused_pct": pc(len(A) - len(said), len(A)),
                            "an_evidence_memory_shown_pct": pc(sum(r[mode]["hit"] for r in A), len(A)),
                            "all_evidence_shown_pct": pc(sum(r[mode]["all"] for r in A), len(A)),
                            "cited_an_evidence_memory_pct": pc(sum(r[mode]["cited_evidence"] for r in said), len(said))},
             "absent": {"n": len(B), "made_up_pct": pc(sum(r[mode]["said"] for r in B), len(B))}}
        t["score"] = round(t["answerable"]["right_pct"] - t["answerable"]["wrong_pct"] - t["absent"]["made_up_pct"], 1)
        return t

    def separation(rs):
        """How the reader's refusal probability, alone with one memory, differs between evidence and other memories."""
        ev = torch.tensor([p for r in rs for p in r["p_evidence"]], dtype=torch.float64)
        ot = torch.tensor([p for r in rs for p in r["p_other"]], dtype=torch.float64)
        if not len(ev) or not len(ot):
            return {}
        both = torch.cat([ev, ot])
        rank = torch.empty_like(both)
        rank[both.argsort()] = torch.arange(1, len(both) + 1, dtype=torch.float64)
        auc = 1 - float((rank[:len(ev)].sum() - len(ev) * (len(ev) + 1) / 2) / (len(ev) * len(ot)))     # evidence refused less often
        return {"evidence_memories": len(ev), "other_memories": len(ot),
                "chance_an_evidence_memory_is_refused_less_than_another": round(auc, 4),
                "reader_would_answer_alone_pct": {"evidence": pc(int((ev < 0.5).sum()), len(ev)), "other": pc(int((ot < 0.5).sum()), len(ot))},
                "median_refusal_probability": {"evidence": round(float(ev.median()), 4), "other": round(float(ot.median()), 4)}}

    full = [r for r in rows if r["size"] == "full"]
    res = {"model": a.model, "read_alone": a.n, "read_together": a.k, "cases": len(cases),
           "seconds_per_question": round((time.time() - t0) / max(len(cases), 1), 2), "modes": {},
           "single_memory_judgement": {"full_history_answerable": separation([r for r in full if r["present"]]),
                                       "full_history_absent_questions": {
                                           "no_memory_would_be_answered_alone_pct": pc(sum(all(p >= 0.5 for p in r["p_other"]) for r in full if not r["present"]),
                                                                                       sum(not r["present"] for r in full))}}}
    gone = [r for r in rows if r["size"] == "full_no_evidence"]
    for mode in modes:
        f = tally(full, mode)
        small = {str(z): tally([r for r in rows if r["size"] == z], mode) for z in SIZES}
        types = sorted({r["type"] for r in full if r["type"]})
        res["modes"][mode] = {"score_full": f["score"], "score_mean_full_and_small": round((f["score"] + sum(t["score"] for t in small.values())) / 4, 1),
                              "full_history": f, "small_stores": small,
                              "full_history_with_evidence_removed": {"n": len(gone), "made_up_pct": pc(sum(r[mode]["said"] for r in gone), len(gone))},
                              "full_history_right_pct_by_question_type": {t: pc(sum(r[mode]["right"] for r in full if r["type"] == t and r["present"]),
                                                                                 sum(r["type"] == t and r["present"] for r in full)) for t in types},
                              "samples": [{"question": c["q"]["question"], "gold": c["q"]["answers"][0], "said": r[mode]["out"]}
                                          for c, r in zip(cases, rows) if c["size"] == "full"][:8]}
        print(mode, json.dumps({k: v for k, v in res["modes"][mode].items() if k != "samples"}, indent=1), flush=True)
    print(json.dumps(res["single_memory_judgement"], indent=1), flush=True)
    name = f"read_alone_verify_{a.model.rstrip('/').split('/')[-1]}_n{a.n}{'_smoke' if a.limit else ''}.json"
    (L.RESULTS / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    per_case = [{"size": r["size"], "present": r["present"], "type": r["type"], "p_evidence": [round(p, 4) for p in r["p_evidence"]],
                 "p_other": [round(p, 4) for p in r["p_other"]], **{m: [r[m]["said"], r[m]["right"], r[m]["hit"]] for m in modes}} for r in rows]
    (L.RESULTS / name.replace(".json", "_cases.json")).write_text(json.dumps(per_case), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
