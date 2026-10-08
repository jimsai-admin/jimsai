"""run_mdb.py — M-DB: is the database a language model that scales and learns in real time?

Task (self-supervised, no labels): take a real held-out sentence, strip it to its CONTENT
skeleton (words the realizer may never invent), regenerate the sentence from the database
rows alone, and score it against what the person actually wrote.

  fillers F   data-derived grammar words: the most frequent tokens in the current view
              (covering ~half of all running text), MINUS anything the CLL lexicon knows as
              a content concept (>= 4 letters), anything with a digit, and sourced pronouns
              (they refer — who/what is decided upstream, never guessed). Content is never
              generated, only kept — no invention by construction (asserted per sentence).
  metrics     gap accuracy (filler sequence between content words exactly right, incl.
              empty gaps), non-empty gap accuracy (only where the writer used grammar
              words — the hard part), exact-sentence rate, BLEU-4.
  baseline    the bare skeleton (no grammar words inserted).

LEARNING CURVE (the claim under test — JimsAI's analogue of scaling laws):
  scale      base rows built from growing English slices; fixed held-out set.
  realtime   NO rebuild: a language the base barely knows (Pidgin, Yoruba) is learned live
             into a workspace layer via observe(), N sentences at a time; fixed held-out set.
  unlearn    garbage learned into a user layer degrades only that user; forget_source()
             restores the exact prior score.
Kill criterion (recorded before running): if the realtime curve does not rise above its
0-sentence point, live row updates do not carry fluency and the direction needs rethinking.

Run: .venv/Scripts/python.exe experiments/dbmodel/run_mdb.py [scale] [realtime] [unlearn]
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from realize import gaps, realize  # noqa: E402
from store import BASE, LanguageStore, _h, tokenize  # noqa: E402

DATA, RESULTS = HERE / "data", HERE / "results"
N_EVAL = int(os.getenv("MDB_N_EVAL", "80"))
MAX_FILLERS = 120


def _is_heldout(s: str) -> bool:
    return hashlib.blake2b(s.encode(), digest_size=4).digest()[0] % 50 == 0


def load(lang: str) -> tuple[list[str], list[str]]:
    train, held = [], []
    seen = set()
    for s in (DATA / f"{lang}.txt").open(encoding="utf-8"):
        s = s.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        (held if _is_heldout(s) else train).append(s)
    held = [s for s in held if 6 <= len(tokenize(s)) <= 25]
    random.Random(7).shuffle(held)
    random.Random(11).shuffle(train)
    return train, held[:N_EVAL]


_shadow = None


def _content_known(tok: str) -> bool:
    global _shadow
    if _shadow is None:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        import logging
        logging.disable(logging.WARNING)
        from prototype.jimsai.cll_shadow import get_shadow
        _shadow = get_shadow()
    from prototype.jimsai.cll_shadow import surface_key
    return len(tok) >= 4 and bool(_shadow.surfaces.get(surface_key(tok)))


_pronouns: set[str] | None = None


def _is_pronoun(tok: str) -> bool:
    """Pronouns REFER (who/what) — content the discourse layer decides, not grammar glue
    the realizer may guess. Sourced from grammar.jsonl (Wiktionary, every language)."""
    global _pronouns
    if _pronouns is None:
        path = ROOT / "experiments" / "concept_model" / "data" / "grammar.jsonl"
        _pronouns = {json.loads(l)["surface"].lower() for l in path.open(encoding="utf-8")
                     if json.loads(l).get("role") == "pronoun"} if path.exists() else set()
    return tok in _pronouns


def fillers(store: LanguageStore, scopes: tuple[str, ...]) -> list[str]:
    counts = Counter(dict(store.unigram_counts(2000)))
    for s in scopes:
        for (ctx, tok), c in store.l_gram[s].items():
            if ctx == _h(()):
                counts[tok] += c
    counts.pop("</s>", None)
    total, run, out = sum(counts.values()) or 1, 0, []
    for tok, c in counts.most_common():
        if run >= 0.5 * total or len(out) >= MAX_FILLERS:
            break
        run += c
        if any(ch.isdigit() for ch in tok) or _content_known(tok) or _is_pronoun(tok):
            continue
        out.append(tok)
    return out


def _bleu(hyps: list[list[str]], refs: list[list[str]]) -> float:
    logs, hl, rl = [], 0, 0
    for n in range(1, 5):
        match = total = 0
        for h, r in zip(hyps, refs):
            hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            match += sum(min(c, rc[g]) for g, c in hc.items())
            total += max(len(h) - n + 1, 0)
        logs.append(math.log(max(match, 1e-9) / max(total, 1)))
    hl, rl = sum(map(len, hyps)), sum(map(len, refs))
    bp = 1.0 if hl > rl else math.exp(1 - rl / max(hl, 1))
    return round(100 * bp * math.exp(sum(logs) / 4), 2)


def evaluate(store: LanguageStore, held: list[str], scopes: tuple[str, ...] = (), F: list[str] | None = None) -> dict:
    # A fixed F keeps every stage of a curve on the SAME task (same skeletons).
    F = F if F is not None else fillers(store, scopes)
    fset = set(F)
    g_all = g_ok = ne_all = ne_ok = exact = 0
    base_ok = base_ne_ok = 0
    hyps, refs, t0 = [], [], time.perf_counter()
    for s in held:
        ref = tokenize(s)
        skel = [t for t in ref if t not in fset]
        if not skel:
            continue
        out = realize(store, skel, F, beam=5, inner=8, max_gap=3, scopes=scopes)
        g_ref, g_out = gaps(ref, skel), gaps(out, skel)  # asserts no invented content
        for a, b in zip(g_ref, g_out):
            g_all += 1
            g_ok += a == b
            base_ok += a == ()
            if a:
                ne_all += 1
                ne_ok += a == b
        exact += out == ref
        hyps.append(out)
        refs.append(ref)
    return {
        "n": len(hyps), "fillers": len(F),
        "gap_acc": round(g_ok / max(g_all, 1), 4),
        "nonempty_gap_acc": round(ne_ok / max(ne_all, 1), 4),
        "exact": round(exact / max(len(hyps), 1), 4),
        "bleu": _bleu(hyps, refs),
        "baseline_gap_acc": round(base_ok / max(g_all, 1), 4),
        "baseline_bleu": _bleu([[t for t in r if t not in fset] for r in refs], refs),
        "secs": round(time.perf_counter() - t0, 1),
    }


def _store(name: str, sentences=None, budget_tokens: int | None = None) -> LanguageStore:
    path = DATA / f"store_{name}.sqlite"
    if path.exists():
        return LanguageStore(path)
    st = LanguageStore(path)

    def take():
        used = 0
        for s in sentences:
            yield s
            used += len(s.split())
            if budget_tokens and used >= budget_tokens:
                return

    t0 = time.perf_counter()
    meta = st.build(take())
    print(f"    built {name}: {meta} {st.size()} in {time.perf_counter() - t0:.0f}s", flush=True)
    return st


def stage_scale(results: dict) -> None:
    train, held = load("en")
    curve, fixed = [], None
    for budget in (1_000_000, 4_000_000, 16_000_000):
        st = _store(f"en_{budget // 1_000_000}M", train, budget)
        fixed = fixed or fillers(st, ())  # frozen from the smallest base: one task across the curve
        r = evaluate(st, held, F=fixed)
        r.update(st.size())
        r["base_tokens"] = budget
        curve.append(r)
        print(f"  scale en {budget // 1_000_000:>3}M: {r}", flush=True)
    results["scale_en"] = curve


def stage_realtime(results: dict, base_name: str = "en_4M") -> None:
    st = LanguageStore(DATA / f"store_{base_name}.sqlite")
    for lang, steps in (("pcm", (0, 500, 2000, 8000, 20000)), ("yo", (0, 2000, 10000, 40000))):
        train, held = load(lang)
        scope, learned, curve = f"ws:{lang}", 0, []
        for target in steps:
            for s in train[learned:target]:
                st.observe(s, scope=scope, source=f"{lang}-wikipedia")
            learned = max(learned, min(target, len(train)))
            r = evaluate(st, held, (scope,))
            r["live_sentences"] = learned
            curve.append(r)
            print(f"  realtime {lang} +{learned:>6} live sentences: {r}", flush=True)
        results[f"realtime_{lang}"] = curve


def stage_unlearn(results: dict, base_name: str = "en_4M") -> None:
    st = LanguageStore(DATA / f"store_{base_name}.sqlite")
    _, held = load("en")
    held = held[:40]
    before = evaluate(st, held, ("user:x",))
    rng = random.Random(3)
    for s in held * 3:  # garbage: the same sentences with their grammar words scrambled
        toks = tokenize(s)
        rng.shuffle(toks)
        st.observe(" ".join(toks), scope="user:x", source="bad-upload")
    poisoned = evaluate(st, held, ("user:x",))
    other = evaluate(st, held, ("user:y",))
    removed = st.forget_source("bad-upload")
    after = evaluate(st, held, ("user:x",))
    results["unlearn"] = {"before": before, "poisoned_user_x": poisoned, "unaffected_user_y": other,
                          "forgotten_events": removed, "after_forget": after}
    print(f"  unlearn: before {before['gap_acc']} -> poisoned {poisoned['gap_acc']} "
          f"(other user {other['gap_acc']}) -> after forget {after['gap_acc']}", flush=True)


def main(argv: list[str]) -> int:
    RESULTS.mkdir(exist_ok=True)
    stages = argv or ["scale", "realtime", "unlearn"]
    out = RESULTS / "mdb_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name in stages:
        print(f"[{name}]", flush=True)
        {"scale": stage_scale, "realtime": stage_realtime, "unlearn": stage_unlearn}[name](results)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
