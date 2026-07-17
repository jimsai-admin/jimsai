"""senses_eval.py — does the MEASURED sense signal carry real, useful information?

The honest gate before wiring tone into generation (per the design review): prove the
sourced per-concept affect signal AGREES WITH INDEPENDENT human judgment, on a
lexicon JimsAI was NOT built from — otherwise it is just re-describing its own inputs.

External benchmark: AFINN (Nielsen 2011), a human-rated sentiment lexicon
(word -> integer -5..+5), built separately from the Warriner/Lancaster/NRC norms
behind senses.jsonl. We compare, on the overlap:

  1. POLARITY AGREEMENT — sign(JimsAI concept valence - 0.5) vs sign(AFINN score),
     against a majority-class baseline and chance (50%).
  2. RANK CORRELATION — Spearman between JimsAI valence and AFINN score.
  3. COVERAGE — what fraction of AFINN words JimsAI can score at all (the honest
     limitation: the norms skew to concrete everyday words).

Run:  python benchmarks/senses_eval.py
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "concept_model" / "data"
AFINN_URL = "https://raw.githubusercontent.com/fnielsen/afinn/master/afinn/data/AFINN-en-165.txt"
UA = "JimsAI-CLL-research/0.1 (jimstechinnovations@gmail.com)"


def surface_key(surface: str) -> str:
    text = unicodedata.normalize("NFD", surface.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w]+", " ", text).strip()


def load_afinn() -> dict[str, int]:
    req = urllib.request.Request(AFINN_URL, headers={"User-Agent": UA})
    text = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="replace")
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        w = surface_key(parts[0])
        if not w or " " in w:
            continue
        try:
            out[w] = int(parts[1])
        except ValueError:
            pass
    return out


def load_concept_valence() -> dict[str, float]:
    out: dict[str, float] = {}
    path = DATA / "senses.jsonl"
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "valence" in r:
            out[r["concept"]] = float(r["valence"])
    return out


def load_surface_to_concepts() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in (DATA / "lexicon.jsonl").open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("lang") != "en":
            continue
        s = surface_key(r.get("surface", ""))
        if s and " " not in s and r.get("concept"):
            out.setdefault(s, []).append(r["concept"])
    return out


def spearman(pairs: list[tuple[float, float]]) -> float:
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        rk = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    xs = ranks([p[0] for p in pairs])
    ys = ranks([p[1] for p in pairs])
    n = len(pairs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = sum((xs[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ys[i] - my) ** 2 for i in range(n)) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Loading independent benchmark (AFINN) + JimsAI concept senses ...")
    afinn = load_afinn()
    valence = load_concept_valence()
    s2c = load_surface_to_concepts()
    print(f"  AFINN words={len(afinn)}  concepts with valence={len(valence)}  en surfaces={len(s2c)}")

    NEUTRAL_BAND = 0.05  # |valence-0.5| below this = no polar claim
    pairs: list[tuple[float, float]] = []   # (jims_valence[0..1], afinn_score)
    agree = polar = covered = 0
    afinn_pos = 0
    for word, score in afinn.items():
        concepts = s2c.get(word)
        if not concepts:
            continue
        vals = [valence[c] for c in concepts if c in valence]
        if not vals:
            continue
        covered += 1
        jval = sum(vals) / len(vals)
        pairs.append((jval, float(score)))
        if score > 0:
            afinn_pos += 1
        # polarity agreement (skip JimsAI-neutral within the deadband)
        if abs(jval - 0.5) >= NEUTRAL_BAND and score != 0:
            polar += 1
            if (jval > 0.5) == (score > 0):
                agree += 1

    coverage = covered / len(afinn) if afinn else 0.0
    acc = agree / polar if polar else 0.0
    majority = max(afinn_pos, len(afinn) - afinn_pos) / len(afinn) if afinn else 0.0
    rho = spearman(pairs) if len(pairs) > 2 else 0.0

    print("\n==== MEASURED senses vs independent human sentiment (AFINN) ====")
    print(f"  rank correlation   : {rho:+.3f}  (Spearman, n={len(pairs)})  <-- load-bearing metric")
    print(f"  polarity agreement : {acc:6.1%}  ({agree}/{polar})   [majority-class {majority:.1%} — SKEWED, see note]")
    print(f"  coverage           : {coverage:6.1%}  ({covered}/{len(afinn)} AFINN words scorable)")
    print()
    # Spearman is the honest verdict: it is robust to the class imbalance that
    # inflates raw polarity agreement (the overlap set is mostly one polarity, so a
    # trivial always-majority guesser already scores ~{majority}). A strong positive
    # rank correlation with an INDEPENDENT human lexicon cannot be faked that way — it
    # means the graded valence genuinely tracks human judgment, so the signal is real
    # information, not a re-description of the model's own inputs.
    verdict = "SIGNAL IS REAL (graded valence tracks independent human judgment)" if rho >= 0.5 \
        else "WEAK / INCONCLUSIVE"
    print(f"  VERDICT: {verdict}")
    print()
    print("  Honest caveats:")
    print(f"   - polarity agreement is inflated by class imbalance (majority-class {majority:.1%});")
    print("     trust the Spearman correlation, not the raw agreement %.")
    print("   - LOW coverage is the real limit, and it is bottlenecked by the LEXICON's")
    print(f"     single-token en->concept map ({len(s2c)} surfaces), NOT the norms (Lancaster")
    print("     alone rates 36,809 words). Enriching the lexicon lifts senses coverage")
    print("     directly. Where there is no profile, JimsAI stays NEUTRAL — never a")
    print("     fabricated tone (an LLM always emits some tone, right or wrong).")
    print("   - MEASURED tier only: no embedding-regression, so this is not embedding")
    print("     information re-labeled — it is sourced human ratings keyed to concepts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
