"""senses.py — per-concept sense vectors (perception + affect + emotion).

The runtime side of the senses layer. It loads the sourced `senses.jsonl` artifact
(see experiments/concept_model/fetch_senses.py) from R2 — same single-source-of-truth
pattern as the lexicon and grammar — and exposes it to the rest of the de-LLM system:

  • vector(concept)          -> the concept's sense dict, or None
  • aggregate(concepts)      -> element-wise mean over the concepts that have data
  • tone(concepts)           -> a compact {valence, arousal, dominance, emotion,
                                 register} profile the realizer uses to pick TONE
  • derive(neighbors)        -> a vector for a NEWLY learned concept, averaged from
                                 its concept-graph neighbours (real-time learning:
                                 a word gains senses the moment it is connected)

No language model is involved. The vectors are DATA; this module only loads,
averages, and thresholds them. Everything degrades gracefully to "no profile"
(neutral tone) when the artifact is absent, so senses never gate availability.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

PERCEPTION = ("touch", "sound", "sight", "taste", "smell", "interoception")
MOTOR = ("foot", "hand", "head", "mouth", "torso")
AFFECT = ("valence", "arousal", "dominance")
EMOTIONS = ("anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust")
ALL_DIMS = PERCEPTION + MOTOR + AFFECT + EMOTIONS


class SenseIndex:
    """Loaded once from R2 (graceful local/empty fallback). Read-only at runtime."""

    def __init__(self) -> None:
        self.by_concept: dict[str, dict[str, float]] = {}
        self.loaded = False
        self.negative_valence = 0.5
        repo_data = Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data"
        path: Path | None = None
        try:
            from .cloud_artifact import artifact_path

            prefix = os.getenv("JIMS_LEXICON_R2_PREFIX", "concept-model")
            path = artifact_path(
                f"{prefix}/senses.jsonl", local_fallback=repo_data / "senses.jsonl"
            ) or (repo_data / "senses.jsonl")
        except Exception:
            path = repo_data / "senses.jsonl"
        if not path or not path.exists():
            return
        try:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    concept = row.get("concept")
                    if not concept:
                        continue
                    self.by_concept[concept] = {
                        k: float(row[k]) for k in ALL_DIMS if k in row and isinstance(row[k], (int, float))
                    }
            self.loaded = bool(self.by_concept)
            # Data-derived "clearly negative" valence: one standard deviation below
            # the mean of the sourced valences (not a hand-picked number).
            vals = [v["valence"] for v in self.by_concept.values() if "valence" in v]
            if vals:
                mean = sum(vals) / len(vals)
                sd = (sum((x - mean) ** 2 for x in vals) / len(vals)) ** 0.5
                self.negative_valence = mean - sd
        except Exception:
            self.loaded = False

    def vector(self, concept: str) -> dict[str, float] | None:
        return self.by_concept.get(concept)

    def aggregate(self, concepts) -> dict[str, float]:
        """Element-wise mean over the concepts that carry each dimension. A dimension
        present on even one concept is reported; missing everywhere -> absent."""
        acc: dict[str, list[float]] = defaultdict(list)
        for concept in concepts:
            vec = self.by_concept.get(concept)
            if not vec:
                continue
            for k, v in vec.items():
                acc[k].append(v)
        return {k: round(sum(vs) / len(vs), 4) for k, vs in acc.items() if vs}

    def derive(self, neighbor_concepts) -> dict[str, float]:
        """Vector for a concept that has NO sourced norms, averaged from its graph
        neighbours — real-time learning: a new word inherits the senses of what it
        is connected to. Same computation as aggregate; separated for intent/telemetry."""
        return self.aggregate(neighbor_concepts)

    def tone(self, concepts) -> dict[str, object]:
        """Compact tone profile for the realizer. Register is driven by the affective
        PEAK, not the mean: one charged concept ("murder") colors the whole utterance
        even amid neutral words, exactly as it does for a human reader. Averaging
        would wash that out (murder 0.06 + neutral words -> ~0.5 -> falsely neutral).
        Deterministic — this is how tone/register is chosen WITHOUT a model.

        register: "sober" | "warm" | "neutral";  humor: bool;  emotion: str | None
        """
        valences = [v["valence"] for c in concepts if (v := self.by_concept.get(c)) and "valence" in v]
        arousals = [v["arousal"] for c in concepts if (v := self.by_concept.get(c)) and "arousal" in v]
        # Peak emotion: the strongest single emotion signal across the concepts.
        peak_emo: dict[str, float] = {}
        for c in concepts:
            v = self.by_concept.get(c)
            if not v:
                continue
            for e in EMOTIONS:
                # A negative emotion tag counts only when the SAME concept's valence is
                # also clearly negative (> 1 sd below the mean sourced valence): two
                # independent sourced signals must agree. EmoLex tags "need" with
                # sadness at a neutral valence (0.55), and the concept "sentence" (a
                # line of text, 0.497) carries the punishment sense's anger/fear —
                # neither "the team needs two days" nor "the Zezepu line" is sad news.
                if e in ("anger", "fear", "sadness", "disgust") and v.get("valence", 0.0) > self.negative_valence:
                    continue
                if e in v and v[e] > peak_emo.get(e, 0.0):
                    peak_emo[e] = v[e]
        if not valences and not peak_emo:
            return {"register": "neutral", "humor": False, "emotion": None, "has_profile": False}

        # CONSERVATIVE + EMOTION-ANCHORED. Sentence-level register composed from raw
        # valence is noisy: structural words carry mild affect ("name" ~0.38) and a
        # broad lexicon adds spurious concept matches, so a loose valence threshold
        # mislabels neutral facts. Categorical emotion (EmoLex) is robust — names and
        # function words have no emotion tag — so it drives register, with a STRICT
        # valence backstop for strongly-charged words that lack an emotion label.
        # Default is neutral: better an unshaded honest answer than a wrong tone
        # (e.g. never "That's wonderful" to "my father is very sick").
        NEG_EMO = ("anger", "fear", "sadness", "disgust")
        arousal = max(arousals) if arousals else 0.5
        neg_emo_present = any(peak_emo.get(e, 0) >= 1.0 for e in NEG_EMO)
        joy = peak_emo.get("joy", 0) >= 1.0
        min_val = min(valences) if valences else 0.5
        max_val = max(valences) if valences else 0.5

        # Asymmetric risk: a wrongly-EMPATHETIC reply is mildly awkward; a wrongly-
        # CELEBRATORY one ("That's wonderful" to grief) is offensive. So sober fires
        # readily on any negative signal, while warm is held to a stricter bar — joy
        # must be the DOMINANT emotion and nothing may read even mildly negative — so
        # an out-of-coverage negative word ("grieving") leaves the reply neutral, not
        # falsely warm. Residual risk from uncovered negatives shrinks as coverage grows.
        dominant = max(peak_emo, key=peak_emo.get) if peak_emo else None
        register = "neutral"
        if neg_emo_present or min_val <= 0.28:
            register = "sober"
        elif joy and not neg_emo_present and min_val >= 0.5:
            register = "warm"
        peak_val = min_val if register == "sober" else (max_val if register == "warm" else None)
        humor = bool(register == "warm" and peak_emo.get("surprise", 0) >= 1.0)
        return {
            "register": register,
            "humor": humor,
            "emotion": dominant,
            "valence": round(peak_val, 4) if peak_val is not None else None,
            "arousal": round(arousal, 4),
            "has_profile": True,
        }


_senses: SenseIndex | None = None


def get_senses() -> SenseIndex:
    global _senses
    if _senses is None:
        _senses = SenseIndex()
    return _senses
