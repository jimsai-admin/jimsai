"""pick.py — choose what the server runs, by measurement, and record why.

Every trained part writes its held-out scores; this reads them and writes mlm/picks.json:
  pointer   the answer pointer with the best mean F1 over the held-out reading tests
            (SQuAD, Natural Questions, CoQA, LoCoMo), compared with the pointer it would replace
            on exactly the same questions (conv_pointer_*.json)
  finder    "learned" only if the brain's own finder (or its fusion with the word-vote rule)
            beats the rule on LoCoMo conversations it never saw (dense_finder_*.json); else
            "word_vote"
  splitter  used only if it counts MixSNIPS requests better than always saying "one request" AND
            is >= 80% precise on real conversation boundaries: a splitter that chops ordinary
            single messages apart ("my sister | tolu is a nurse") breaks the common case
  writer    the reply writer (says the answer in its own sentence, only from the question, the
            memory, the answer and grammar words) is used when it writes a sentence holding the
            answer for >= 25% of held-out QA2D questions AND passes a held-out perspective test
            (it must answer about the asker as "you", learned from data). The first writer
            answered "what does my sister do" with "my sister is a nurse." - not used.
  end to end  the final say: every configuration run through mlm/e2e_eval.py (LoCoMo
            conversations 2-9: find -> read -> decide) is scored right - wrong - made up (correct
            answers count for, confident wrong answers and answers to absent facts count
            against, equally); the highest wins and sets pointer, finder and "I don't know" model
  refusal   every pick needs its own "I don't know" model (learned_refusal.py for that pointer
            and finder); a pointer/finder pair without one is not used
The server never picks by date; a newer part that measures worse is not used.
Run: .venv/Scripts/python.exe -m mlm.pick
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "neural" / "results"
CKPT = ROOT / "experiments" / "neural" / "checkpoints"
PICKS = Path(__file__).with_name("picks.json")
READING = ("squad", "nq", "coqa", "locomo")


def _load(pattern: str) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(RESULTS.rglob(pattern)):
        try:
            out.append((f, json.loads(f.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            pass
    return out


def mean_f1(scores: dict) -> float:
    vals = [scores[k]["f1_pct"] for k in READING if k in scores]
    return sum(vals) / len(vals) if vals else -1.0


def main() -> int:
    picks = json.loads(PICKS.read_text(encoding="utf-8")) if PICKS.exists() else {}
    evidence = {}
    # pointer
    cands = {"pointer_school2_tune2": None}
    for f, r in _load("conv_pointer_*.json"):
        if r.get("baseline"):
            cands[r["baseline"]["pointer"]] = {k: r["baseline"][k] for k in READING if k in r["baseline"]}
        cands[r["saved"]] = r["tests"]
    scored = {k: mean_f1(v) for k, v in cands.items() if v and (CKPT / f"{k}.pt").exists()}
    if scored:
        best = max(scored, key=scored.get)
        picks["pointer"] = best
        evidence["pointer"] = {"mean_f1_over_" + "_".join(READING): {k: round(v, 1) for k, v in scored.items()},
                               "picked": best}
    # finder
    for f, r in _load("dense_finder_*.json"):
        lo = r.get("locomo_test_conversations_2_9", {})
        rule, learned, fused = lo.get("word_vote_top1", 0), lo.get("learned_top1", 0), lo.get("fused_top1", 0)
        ck = f"finder_{r['brain']}_tune{r['tune']}"
        if max(learned, fused) > rule and (CKPT / f"{ck}.pt").exists():
            picks["finder"] = {"kind": "learned" if learned >= fused else "fused", "checkpoint": ck,
                               "fusion_weight": lo.get("fusion_weight_from_conversations_0_1", 1.0)}
        else:
            picks.setdefault("finder", {"kind": "word_vote"})
        evidence["finder"] = {"locomo_top1": {"word_vote": rule, "learned": learned, "fused": fused},
                              "picked": picks["finder"]}
    picks.setdefault("finder", {"kind": "word_vote"})
    # a pair is only usable with its own refusal model; otherwise fall back to the proven pair
    kind = "fused" if picks["finder"]["kind"] in ("fused", "learned") else "word_vote"
    if not picks.get("refusal") and not (CKPT / f"{picks.get('pointer')}.{kind}.refusal.json").exists():
        evidence["fallback"] = f"no {kind} refusal model for {picks.get('pointer')}; using the proven pair"
        picks["pointer"], picks["finder"] = "pointer_school2_tune2", {"kind": "word_vote"}
    # product checks (mlm/check_core.py + check_server.py through the real core, on Kaggle) gate every
    # candidate: an averaged score can hide a product-breaking failure on a small personal brain
    pc_file = RESULTS / "product_checks.json"
    product_status = json.loads(pc_file.read_text(encoding="utf-8")) if pc_file.exists() else {}
    # end to end: the final say over pointer + finder + "I don't know"
    E2E_LABELS = {"current": ("pointer_school2_tune2", None), "new": ("pointer_wide_school_conv2", "finder_school2_tune2")}
    best = None
    for f, r in _load("e2e_locomo*.json"):
        words, conv = "_words" in f.name, "_conv" in f.name
        for label, v in r.items():
            cfg = v.get("config")
            if not cfg:
                pointer, finder = E2E_LABELS[label.split(":")[0]]
                kind = ("fused" if finder else "word_vote")
                cfg = {"pointer": pointer, "finder": finder, "concept_layer": not words,
                       "refusal": (f"{pointer}.{kind}{'_words' if words else ''}.conv_refusal.json" if conv else
                                   f"{pointer}.{(kind if not words else ('fusedwords' if finder else 'words'))}.refusal.json")}
            a, adv = v["answerable"], v["adversarial"]
            score = a["right"] - a["wrong"] - adv["made_up"]
            row = {"file": f.name, "label": label, **cfg, "right": a["right"], "wrong": a["wrong"], "made_up": adv["made_up"],
                   "score": round(score, 1)}
            evidence.setdefault("end_to_end", []).append(row)
            key = f"{cfg['pointer']}|{cfg['refusal']}"
            row["product_checks"] = product_status.get(key, "not run")
            if (row["product_checks"] == "passed" and (CKPT / f"{cfg['pointer']}.pt").exists()
                    and (CKPT / cfg["refusal"]).exists() and (best is None or score > best["score"])):
                best = row
    if not best:
        # nothing measured end to end has passed the product checks: run the baseline configuration
        # (small-brain pointer, words-only word vote, its all-store-size "I don't know" model)
        picks["pointer"], picks["refusal"] = "pointer_school2_tune2", "pointer_school2_tune2.words.refusal.json"
        picks["finder"] = {"kind": "word_vote", "concept_layer": False}
        evidence["end_to_end_pick"] = {"baseline": True, "product_checks": product_status.get(
            "pointer_school2_tune2|pointer_school2_tune2.words.refusal.json", "not run")}
    if best:
        picks["pointer"], picks["refusal"] = best["pointer"], best["refusal"]
        picks["finder"] = ({"kind": "fused", "checkpoint": best["finder"], "fusion_weight": 0.5,
                            "concept_layer": best["concept_layer"]} if best["finder"]
                           else {"kind": "word_vote", "concept_layer": best["concept_layer"]})
        evidence["end_to_end_pick"] = best
    # learned verifier: replaces the "I don't know" decision when it wins on full conversations AND
    # small stores together (mean of right - wrong - made up over full, 1, 3, 10, 30 memories)
    for f, r in _load("verify_head_*.json"):
        def sc(t):
            return t["answerable"]["right_pct"] - t["answerable"]["wrong_pct"] - t["absent"]["made_up_pct"]
        regimes = [r["test_full_conversations_2_9"]] + list(r["test_small_stores_2_9"].values())
        learned = sum(sc(x["learned_verifier"]) for x in regimes) / len(regimes)
        three = sum(sc(x["three_signals"]) for x in regimes) / len(regimes)
        ck = f"verify_{r['brain']}_tune{r['tune']}"
        # and it must pass the product checks run through the real core on Kaggle (mlm/check_core.py,
        # mlm/check_server.py): the first verifier won the LoCoMo average but answered "who is the
        # president of france" from three first-person memories and refused "how old am i"
        passed = product_status.get(ck) == "passed"
        ok = learned > three and passed and (CKPT / f"{ck}.pt").exists()
        evidence["verifier"] = {"mean_score_full_and_small_stores": {"learned_verifier": round(learned, 1),
                                                                     "three_signals": round(three, 1)},
                                "product_checks": "passed" if passed else "failed or not run",
                                "picked": ck if ok else None}
        if ok:
            # the verifier was measured on the pipeline it judged: wide conversational pointer + rule+learned finder, words only
            picks.update(verifier=ck, pointer="pointer_wide_school_conv2",
                         finder={"kind": "fused", "checkpoint": "finder_school2_tune2", "fusion_weight": 0.5, "concept_layer": False},
                         refusal="pointer_wide_school_conv2.fusedwords.refusal.json")
    # pretrained reader (llm_ground_train.py) + hearing head: used only once that exact pair has passed the
    # product checks through the real core on Kaggle (mlm/check_product.py + check_server.py)
    # several readers may have passed; the newest passing entry in product_checks.json is the upgrade, and an
    # entry is only written there after its checks ran on Kaggle (no regression against the shipped one)
    for key, status in product_status.items():
        if key.startswith("llm:") and str(status).startswith("passed"):
            parts = dict(x.split(":", 1) for x in key.split("|"))
            if (CKPT / parts["llm"] / "config.json").exists() and (CKPT / f"{parts['hearing']}.pt").exists():
                picks["llm"] = {"path": parts["llm"], "k": 5}
                picks["hearing"] = parts["hearing"]
                evidence["llm"] = {"picked": parts, "product_checks": status}
                if "finder" in parts and (RESULTS / "finder_bench.json").exists():
                    # words + an open embedding model; model and weight as measured (finder_bench.py, weight
                    # chosen on the LongMemEval train half), used only with the reader it passed the checks with
                    import sys
                    sys.path.insert(0, str(RESULTS.parent))
                    from finder_bench import MODELS
                    fb = json.loads((RESULTS / "finder_bench.json").read_text(encoding="utf-8"))["finders"]
                    name, qp, mp = next(m for m in MODELS if m[0].split("/")[-1] == parts["finder"])
                    fused = fb[f"words+{parts['finder']}"]
                    picks["finder"] = {"kind": "embed", "model": name, "query_prefix": qp, "memory_prefix": mp,
                                       "fusion_weight": fused["weight_from_train"], "concept_layer": False}
                    evidence["finder"] = {"longmemeval_test_hit@5": {"words": fb["words"]["test"]["hit@5"],
                                                                     f"words+{parts['finder']}": fused["test"]["hit@5"]},
                                          "picked": picks["finder"]}
    # evidence margin: how much a memory must raise the answer's likelihood to count as evidence (citation_margin.py,
    # chosen on the LongMemEval train half); adopted only once an entry with it passed the product checks
    for f, r in _load("citation_margin*.json"):
        # a margin belongs to the reader it was measured on (v3's margins are not v2's)
        if Path(str(r.get("model", ""))).name != (picks.get("llm") or {}).get("path"):
            continue
        if any(str(v).startswith("passed") for k, v in product_status.items() if "margin:measured" in k):
            picks["citation_margin"], picks["citation_margin_all"] = r["margin"], r["margin_all_memories"]
        evidence["citation_margin"] = {k: r[k] for k in ("margin", "margin_all_memories", "test_per_memory",
                                                         "test_source_is_memory", "refused_pct")}
    # splitter
    for f, r in _load("multi_intent.json"):
        mix = r.get("MixSNIPS_clean", {})
        precise = r.get("held_conversation_boundaries", {}).get("precision_pct", 0) >= 80
        ok = precise and mix.get("counted_requests_right_pct", 0) > mix.get("if_it_always_said_one_request_pct", 100)
        picks["splitter"] = f"split_{r['brain']}" if ok and (CKPT / f"split_{r['brain']}.pt").exists() else None
        evidence["splitter"] = {"MixSNIPS": mix, "conversation_boundaries": r.get("held_conversation_boundaries"),
                                "picked": picks["splitter"]}
    for f, r in _load("reply_writer_*.json"):
        q = r.get("qa2d_dev", {})
        ck = f"writer_{r['brain']}_tune{r['tune']}"
        perspective = r.get("perspective_test", {}).get("passed", False)
        ok = perspective and q.get("wrote_a_sentence_with_the_answer_pct", 0) >= 25 and (CKPT / f"{ck}.pt").exists()
        picks["writer"] = ck if ok else None
        evidence["writer"] = {k: v for k, v in q.items() if k != "samples"} | {
            "perspective_test": r.get("perspective_test", "not run"), "picked": picks["writer"]}
    picks["evidence"] = evidence
    PICKS.write_text(json.dumps(picks, indent=2), encoding="utf-8")
    print(json.dumps(picks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
