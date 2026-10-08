"""similarity.py — learned word relatedness (distributional vectors), any language.

Paraphrase ("seek to measure … animals" vs "measure … organisms") was the largest cause
of JimsAI finding nothing on real text. Which words are related is LEARNED from raw text
by experiments/dbmodel/learn_vectors.py (PPMI + SVD over co-occurrence counts) and
shipped as an artifact (vectors.npy + vectors.json) — no word list, no rules, and a new
language or domain is added by learning from its text, not by writing code.

"Related" means a cosine similarity above the artifact's own data-derived threshold (the
99th percentile of similarity between random word pairs). Words are folded like CLL
surface keys. Fail-safe: without the artifact every call returns 0 (exact matching only).
"""

from __future__ import annotations

import json
import os
import threading
import unicodedata
from pathlib import Path

_lock = threading.Lock()
_model: "WordSimilarity | None" = None


def _fold(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", (word or "").lower()) if not unicodedata.combining(ch))


class WordSimilarity:
    def __init__(self) -> None:
        self.loaded = False
        self.index: dict[str, int] = {}
        self.vectors = None
        self.threshold = 1.0
        try:
            import numpy as np

            explicit = os.getenv("JIMS_VECTORS_PATH", "").strip()  # experiments: path stem
            if explicit:
                npy, meta = Path(explicit + ".npy"), Path(explicit + ".json")
            else:
                from .cloud_artifact import artifact_path

                prefix = os.getenv("JIMS_LEXICON_R2_PREFIX", "concept-model")
                repo = Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data"
                npy = artifact_path(f"{prefix}/vectors.npy", local_fallback=repo / "vectors.npy")
                meta = artifact_path(f"{prefix}/vectors.json", local_fallback=repo / "vectors.json")
            if not (npy and meta and Path(npy).exists() and Path(meta).exists()):
                return
            info = json.loads(Path(meta).read_text(encoding="utf-8"))
            self.vectors = np.load(npy).astype("float32")
            self.index = {w: i for i, w in enumerate(info["vocab"])}
            self.threshold = float(info["threshold"])
            self.loaded = True
        except Exception:
            self.loaded = False

    def best(self, term: str, words: list[str]) -> float:
        """Highest relatedness of `term` to any of `words`, or 0.0 when none is above
        the learned threshold (or a word is unknown)."""
        if not self.loaded:
            return 0.0
        i = self.index.get(_fold(term))
        if i is None:
            return 0.0
        ids = [j for j in (self.index.get(_fold(w)) for w in words) if j is not None and j != i]
        if not ids:
            return 0.0
        sims = self.vectors[ids] @ self.vectors[i]
        top = float(sims.max())
        return top if top >= self.threshold else 0.0


def get_similarity() -> WordSimilarity:
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                _model = WordSimilarity()
    return _model
