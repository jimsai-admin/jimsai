"""fetch_senses.py — source per-concept SENSE vectors from public norm datasets.

Why this exists: the concept lexicon says WHAT a word refers to, but nothing about
how it is EXPERIENCED — how strongly it is touched, seen, tasted, or how it feels
(its tone/affect). Human language grounds meaning in exactly those dimensions, and a
de-LLM system can source them as DATA rather than learn them from an LLM. We attach,
to every concept, a small vector of:

  • perception (the five senses + interoception, 0..1 strong→weak):
        touch, sound, sight, taste, smell, interoception
  • motor  (how the body enacts it):  foot, hand, head, mouth, torso
  • affect (tone):                     valence, arousal, dominance
  • emotion (register/humor cues):     anger, anticipation, disgust, fear, joy,
                                       sadness, surprise, trust

Sources (all public, citable — DATA, not a hardcoded table):
  • Lancaster Sensorimotor Norms (Lynott, Connell, Brysbaert, Brand & Carney 2020),
    39,707 words × perceptual/action strength (0..5). CC-BY.
  • Warriner, Kuperman & Brysbaert (2013) valence/arousal/dominance for 13,915 words.
  • NRC Emotion Lexicon (EmoLex; Mohammad & Turney 2013), 8 emotions per word.

Because the vector is keyed on the CONCEPT (via the surface→concept lexicon), it is
cross-lingual for free: a Yoruba or French word resolving to the same concept
inherits its senses. Words with no norm entry are left absent here; the runtime
derives them at learn time from concept-graph neighbours (real-time learning).

Schema (senses.jsonl):
  {concept, n, touch, sound, sight, taste, smell, interoception,
   foot, hand, head, mouth, torso, valence, arousal, dominance,
   anger, anticipation, disgust, fear, joy, sadness, surprise, trust}

Usage:  python experiments/concept_model/fetch_senses.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import unicodedata
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
UA = "JimsAI-CLL-research/0.1 (jimstechinnovations@gmail.com)"

LANCASTER_URL = "https://raw.githubusercontent.com/seantrott/cs_norms/main/data/lexical/lancaster_norms.csv"
WARRINER_URL = "https://raw.githubusercontent.com/JULIELab/XANEW/master/Ratings_Warriner_et_al.csv"
EMOLEX_URL = "https://raw.githubusercontent.com/dinbav/LeXmo/master/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"

# Lancaster mean column -> our sense name, and the scale max for 0..1 normalization.
LANCASTER_SENSE = {
    "Haptic.mean": "touch", "Auditory.mean": "sound", "Visual.mean": "sight",
    "Gustatory.mean": "taste", "Olfactory.mean": "smell", "Interoceptive.mean": "interoception",
    "Foot_leg.mean": "foot", "Hand_arm.mean": "hand", "Head.mean": "head",
    "Mouth.mean": "mouth", "Torso.mean": "torso",
}
LANCASTER_MAX = 5.0
EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
PERCEPTION_KEYS = ["touch", "sound", "sight", "taste", "smell", "interoception"]
MOTOR_KEYS = ["foot", "hand", "head", "mouth", "torso"]
AFFECT_KEYS = ["valence", "arousal", "dominance"]
ALL_KEYS = PERCEPTION_KEYS + MOTOR_KEYS + AFFECT_KEYS + EMOTIONS


def surface_key(surface: str) -> str:
    """Same normalization the CLL uses: strip accents, lowercase, collapse to words."""
    text = unicodedata.normalize("NFD", surface.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w]+", " ", text).strip()


def _download(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    print(f"  downloading {url.rsplit('/', 1)[-1]} ...", flush=True)
    return urllib.request.urlopen(req, timeout=120).read().decode("utf-8", errors="replace")


def load_lexicon_surface_to_concepts() -> dict[str, set[str]]:
    """English surface_key -> {concept ids}. Norm words are English; the concept
    keying is what makes the senses cross-lingual downstream."""
    path = DATA / "lexicon.jsonl"
    if not path.exists():
        print("  ! data/lexicon.jsonl missing — run seed/build_lexicon first")
        return {}
    s2c: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("lang") != "en":
                continue
            surf = surface_key(row.get("surface", ""))
            concept = row.get("concept")
            if surf and " " not in surf and concept:  # single-token surfaces only
                s2c[surf].add(concept)
    return s2c


def parse_lancaster(text: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        word = surface_key(row.get("Word", ""))
        if not word or " " in word:
            continue
        vec: dict[str, float] = {}
        for col, name in LANCASTER_SENSE.items():
            try:
                vec[name] = max(0.0, min(1.0, float(row[col]) / LANCASTER_MAX))
            except (KeyError, TypeError, ValueError):
                pass
        if vec:
            out[word] = vec
    return out


def parse_warriner(text: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    reader = csv.DictReader(io.StringIO(text))
    # Columns: V.Mean.Sum / A.Mean.Sum / D.Mean.Sum on a 1..9 scale.
    for row in reader:
        word = surface_key(row.get("Word", ""))
        if not word or " " in word:
            continue
        try:
            v = (float(row["V.Mean.Sum"]) - 1) / 8.0
            a = (float(row["A.Mean.Sum"]) - 1) / 8.0
            d = (float(row["D.Mean.Sum"]) - 1) / 8.0
        except (KeyError, TypeError, ValueError):
            continue
        out[word] = {"valence": round(v, 4), "arousal": round(a, 4), "dominance": round(d, 4)}
    return out


def parse_emolex(text: str) -> dict[str, dict[str, float]]:
    """EmoLex is long-format: <word>\t<emotion>\t<0|1>. positive/negative sentiment
    rows are ignored — valence already covers polarity (via Warriner)."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        word, emotion, flag = surface_key(parts[0]), parts[1].strip(), parts[2].strip()
        if not word or " " in word or emotion not in EMOTIONS:
            continue
        try:
            if int(flag):
                out[word][emotion] = 1.0
        except ValueError:
            continue
    return out


def main() -> int:
    DATA.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    s2c = load_lexicon_surface_to_concepts()
    print(f"  lexicon: {len(s2c)} single-token English surfaces -> concepts")
    if not s2c:
        return 1

    print("Sourcing norm datasets:")
    lancaster = parse_lancaster(_download(LANCASTER_URL))
    warriner = parse_warriner(_download(WARRINER_URL))
    emolex = parse_emolex(_download(EMOLEX_URL))
    print(f"  lancaster={len(lancaster)} warriner={len(warriner)} emolex={len(emolex)} words")

    # Merge per word, then aggregate onto concepts (mean over contributing words).
    words = set(lancaster) | set(warriner) | set(emolex)
    concept_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for word in words:
        concepts = s2c.get(word)
        if not concepts:
            continue
        merged: dict[str, float] = {}
        merged.update(lancaster.get(word, {}))
        merged.update(warriner.get(word, {}))
        merged.update(emolex.get(word, {}))
        if not merged:
            continue
        for concept in concepts:
            for k, v in merged.items():
                concept_acc[concept][k].append(v)

    rows: list[dict] = []
    for concept, dims in concept_acc.items():
        row: dict[str, object] = {"concept": concept, "n": max(len(v) for v in dims.values())}
        for key in ALL_KEYS:
            vals = dims.get(key)
            if vals:
                row[key] = round(sum(vals) / len(vals), 4)
        rows.append(row)
    rows.sort(key=lambda r: r["concept"])

    out = DATA / "senses.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} concept sense-vectors -> {out}")

    manifest = DATA / "manifest.json"
    m = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    m.setdefault("senses", []).append({
        "retrieved_at": now, "concepts": len(rows),
        "sources": ["lancaster_sensorimotor", "warriner_vad", "nrc_emolex"],
    })
    manifest.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from seed_lexicon import publish_artifacts
        publish_artifacts(["senses.jsonl"])
    except Exception as exc:
        print(f"note: R2 publish skipped ({exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
