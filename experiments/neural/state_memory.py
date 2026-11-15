"""state_memory.py — can a memory live as the reader's own internal states, written once, and be attended to directly?

Today the reader re-reads its memories as pasted text for every question, all of them in one sequence: the
cost and the context grow with what is shown, and each memory's states depend on its neighbours, so nothing
can be kept. Here the flow of attention is changed instead of the text:

  joint      the memories pasted as one text, as now (the baseline, same decoding loop)
  states     each memory is encoded ALONE: its words attend only to its own words. The question and the answer
             attend to every memory's states. SmolLM2's positions are purely relative (rotary), so a memory
             encoded alone has the same states wherever it is later placed: this is exactly "encode each memory
             once when it is told, keep its states, never read its text again".
  states-id  as states, and the number label "[2]" is kept apart from the memory (the label depends on the
             question, the memory's states do not): nothing about a stored memory depends on the question.

Measured on LongMemEval (test half, the reader benchmark's cases and score: right - wrong - made up):
  - does reading stored states cost accuracy (k = 5, the shipped setting)?
  - does attending to MORE memories help (k = 20, 50), which pasting cannot afford on a small machine?
  - words the reader must process per question: all of them (joint) vs the question and labels only (states)
  - --attn: is the memory the answer attends to most the evidence (evidence read off the flow, not printed)?
Saves results/state_memory_<model>_k<k>[_full].json.
Run (Kaggle GPU): state_memory.py --model /kaggle/jimsai-1b7-v2 --k 5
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
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--modes", default="joint,states,states-id")
    ap.add_argument("--full-only", action="store_true", help="only the full-history cases (the realistic store)")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (does every step run)")
    ap.add_argument("--attn", action="store_true", help="also record which memory the answer attends to")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.model.startswith("/") and not Path(a.model).exists():      # an earlier Kaggle run's output: find where it is mounted
        hits = glob.glob(f"/kaggle/input/**/{Path(a.model).name}/config.json", recursive=True)
        if hits:
            a.model = str(Path(hits[0]).parent)
            print("model found at", a.model, flush=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {"attn_implementation": "eager"} if a.attn else {}
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, **kw).to(dev).eval()
    import grow_rows
    grow_rows.maybe_attach(lm, a.model)
    eos = lm.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    NEG = torch.finfo(torch.float16).min
    ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]

    # the prompt in pieces, so each memory's place in the sequence is known
    mark = "@@MEMS@@"
    shell = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Memories:\n{mark}\nQuestion: QQQQ"}],
                                    tokenize=False, add_generation_prompt=True)
    head_txt, rest = shell.split(mark)
    head = ids_of(head_txt)

    def pieces(question: str, mems: list[str]):
        """[(kind, memory number or -1, token ids)]: head, then per memory a label and a body, then the question."""
        out = [("head", -1, head)]
        for i, m in enumerate(mems):
            out.append(("label", i, ids_of(f"[{i + 1}]")))
            out.append(("body", i, ids_of(f" {m[:500]}\n")))
        if not mems:
            out.append(("label", -1, ids_of("(no memories)\n")))
        out.append(("tail", -1, ids_of(rest.replace("QQQQ", question))))
        return out

    def mask_of(ps, mode: str):
        """Who may attend to whom (rows attend to columns), as the additive mask the model takes."""
        kind, num = [], []
        for k_, n_, t_ in ps:
            kind += [k_] * len(t_)
            num += [n_] * len(t_)
        T = len(kind)
        ok = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        if mode != "joint":
            kinds = {k_: torch.tensor([x == k_ for x in kind], device=dev) for k_ in ("head", "label", "body", "tail")}
            n = torch.tensor(num, device=dev)
            same = n[:, None] == n[None, :]
            mem_tok = (kinds["body"] | kinds["label"]) if mode == "states" else kinds["body"]
            # a stored memory's words see only that memory's own words
            ok &= ~mem_tok[:, None] | (mem_tok[None, :] & same)
            if mode == "states-id":                    # a label is made at question time: it sees the head and itself
                lab = kinds["label"]
                ok &= ~lab[:, None] | kinds["head"][None, :] | (lab[None, :] & same)
        m = torch.zeros(T, T, dtype=torch.float16, device=dev).masked_fill(~ok, NEG)
        spans, at = {}, 0
        for k_, n_, t_ in ps:
            if k_ == "body":
                spans[n_] = (at, at + len(t_))
            at += len(t_)
        n_of = lambda *ks: sum(len(t_) for k_, _, t_ in ps if k_ in ks)     # the head is the same for every question
        fresh = T if mode == "joint" else n_of("tail") if mode == "states" else n_of("tail", "label")
        return m[None, None], spans, T, fresh

    @torch.no_grad()
    def answer(question: str, mems: list[str], mode: str):
        ps = pieces(question, mems)
        mask, spans, T, fresh = mask_of(ps, mode)
        ids = torch.tensor([[t for _, _, ts in ps for t in ts]], device=dev)
        out = lm(input_ids=ids, attention_mask=mask, position_ids=torch.arange(T, device=dev)[None], use_cache=True)
        past, nxt, gen = out.past_key_values, int(out.logits[0, -1].argmax()), []
        mass = torch.zeros(len(mems), device=dev)
        total = 0.0
        while nxt not in eos and len(gen) < 64:
            gen.append(nxt)
            n_now = T + len(gen)
            out = lm(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past,
                     attention_mask=torch.ones(1, n_now, dtype=torch.long, device=dev),
                     position_ids=torch.tensor([[n_now - 1]], device=dev), use_cache=True, output_attentions=a.attn)
            if a.attn:                                 # how much this word looked at each memory (all layers, all heads)
                att = torch.stack([x[0, :, 0].float().mean(0) for x in out.attentions]).mean(0)
                for i, (s, e) in spans.items():
                    mass[i] += att[s:e].sum()
                total += 1.0
            past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
        return tok.decode(gen, skip_special_tokens=True).strip(), T, fresh, (mass / max(total, 1.0)).tolist()

    # the attention mask is taken as given: an ordinary causal mask must reproduce the model's default
    with torch.no_grad():
        ps = pieces("What is my name?", ["user: My name is Ada.", "user: I live in Jos."])
        ids = torch.tensor([[t for _, _, ts in ps for t in ts]], device=dev)
        plain = lm(input_ids=ids).logits.float()
        masked = lm(input_ids=ids, attention_mask=mask_of(ps, "joint")[0], position_ids=torch.arange(ids.shape[1], device=dev)[None]).logits.float()
        alone = lm(input_ids=ids, attention_mask=mask_of(ps, "states")[0], position_ids=torch.arange(ids.shape[1], device=dev)[None]).logits.float()
        gap, moved = float((plain - masked).abs().max()), float((plain - alone).abs().max())
        print(f"mask check: causal mask vs default {gap:.4f} (must be ~0); memories encoded alone change the output by {moved:.2f}", flush=True)
        assert gap < 0.05 and moved > 0.05, "the model does not take the attention mask as given"
        # a memory encoded alone has the same states wherever it sits: its output at its own words is the same
        b0 = len(ps[0][2]) + len(ps[1][2])
        solo = lm(input_ids=torch.tensor([ps[1][2] + ps[2][2]], device=dev)).logits.float()
        shift = float((solo[0] - alone[0, len(ps[0][2]):b0 + len(ps[2][2])]).abs().max())
        print(f"place check: a memory encoded alone at the start vs in its place: largest difference {shift:.4f}", flush=True)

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
        for size, store, evidence, pres in stores:
            if a.full_only and size != "full":
                continue
            idx = MemoryIndex(None, bg)
            for m in store:
                idx.add(m)
            top = [j for _, j in idx.rank(q["question"])[:a.k]]
            cases.append({"q": q, "size": size, "present": pres, "top": top, "evidence": evidence, "mems": [store[j] for j in top]})
    if a.limit:
        cases = cases[:a.limit]
    print(f"{len(cases)} cases, k {a.k}", flush=True)

    def tally(rows):
        A, B = [r for r in rows if r["present"]], [r for r in rows if not r["present"]]
        pc = lambda k, n: round(100 * k / max(n, 1), 1)
        said = [r for r in A if r["said"]]
        t = {"answerable": {"n": len(A), "right_pct": pc(sum(r["right"] for r in said), len(A)),
                            "wrong_pct": pc(sum(not r["right"] for r in said), len(A)),
                            "refused_pct": pc(len(A) - len(said), len(A)),
                            "cited_an_evidence_memory_pct": pc(sum(r["cited_evidence"] for r in said), len(said)),
                            "cited_a_non_evidence_memory_pct": pc(sum(r["false_citation"] for r in said), len(said))},
             "absent": {"n": len(B), "made_up_pct": pc(sum(r["said"] for r in B), len(B))}}
        t["score"] = round(t["answerable"]["right_pct"] - t["answerable"]["wrong_pct"] - t["absent"]["made_up_pct"], 1)
        if a.attn and said:
            t["attention"] = {"most_attended_memory_is_evidence_pct": pc(sum(r["attn_top_evidence"] for r in said), len(said)),
                              "share_on_memories_when_right": round(sum(r["attn_share"] for r in said if r["right"]) / max(1, sum(r["right"] for r in said)), 4),
                              "share_on_memories_when_wrong": round(sum(r["attn_share"] for r in said if not r["right"]) / max(1, sum(not r["right"] for r in said)), 4),
                              "share_on_memories_when_made_up": round(sum(r["attn_share"] for r in B if r["said"]) / max(1, sum(r["said"] for r in B)), 4)}
        return t

    res = {"model": a.model, "k": a.k, "cases": len(cases), "modes": {}}
    for mode in a.modes.split(","):
        t0, rows, seen, fresh_n, outs = time.time(), [], 0, 0, []
        for n, c in enumerate(cases):
            o, T, fresh, mass = answer(c["q"]["question"], c["mems"], mode)
            said = not re.match(r"\s*i\s*don'?t\s*know", o, flags=re.I)
            rec, f = recall_f1(o, c["q"]["answers"][0])
            cites = [int(x) - 1 for x in re.findall(r"\[(\d+)\]", o) if 0 < int(x) <= len(c["top"])]
            top_att = max(range(len(mass)), key=mass.__getitem__) if mass else -1
            rows.append({"size": c["size"], "present": c["present"], "said": said, "right": c["present"] and said and rec >= 0.5,
                         "cited_evidence": any(c["top"][i] in c["evidence"] for i in cites),
                         "false_citation": any(c["top"][i] not in c["evidence"] for i in cites),
                         "attn_top_evidence": top_att >= 0 and c["top"][top_att] in c["evidence"], "attn_share": sum(mass)})
            seen, fresh_n = seen + T, fresh_n + fresh
            outs.append(o)
            if n % 200 == 0:
                print(f"  {mode} {n}/{len(cases)} {(time.time() - t0) / 60:.1f} min: {o[:80]!r}", flush=True)
        full = tally([r for r in rows if r["size"] == "full"])
        r_ = {"full_history": full, "score_full": full["score"],
              "words_in_prompt_per_question": round(seen / len(cases)), "words_to_process_at_question_time": round(fresh_n / len(cases)),
              "seconds_per_question": round((time.time() - t0) / len(cases), 2),
              "samples": [{"question": c["q"]["question"], "gold": c["q"]["answers"][0], "said": o}
                          for c, o in zip(cases, outs) if c["size"] == "full"][:8]}
        if not a.full_only:
            small = {str(z): tally([r for r in rows if r["size"] == z]) for z in SIZES}
            r_["small_stores"] = small
            r_["score_mean_full_and_small"] = round((full["score"] + sum(t["score"] for t in small.values())) / 4, 1)
        res["modes"][mode] = r_
        print(mode, json.dumps({k: v for k, v in r_.items() if k != "samples"}, indent=1), flush=True)
    name = f"state_memory_{a.model.rstrip('/').split('/')[-1]}_k{a.k}{'_full' if a.full_only else ''}{'_attn' if a.attn else ''}{'_smoke' if a.limit else ''}.json"
    (L.RESULTS / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
