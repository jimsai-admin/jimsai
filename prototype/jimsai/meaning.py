"""meaning.py — meaning drawers: words that keep occurring in the same passages.

Learned from raw text by experiments/concept_model/learn_meaning_drawers.py (local
exchange moves maximising how well drawers predict the passage a word occurs in) and
shipped as an artifact (meaning_drawers.json) — no word list; a language or domain is
added by learning from its text.

Used to credit a question word that a sentence lacks when the sentence has a word from
the same meaning drawer ("animals" vs "organisms"). Off unless JIMS_MEANING is on; fail-
safe without the artifact (every call returns False).
"""

from __future__ import annotations

import json
import os
import threading
import unicodedata
from pathlib import Path

_lock = threading.Lock()
_drawers: dict[str, int] | None = None


def enabled() -> bool:
    return os.getenv("JIMS_MEANING", "off").strip().lower() in {"1", "on", "true", "yes"}


def _fold(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", (word or "").lower()) if not unicodedata.combining(ch))


def _load() -> dict[str, int]:
    global _drawers
    if _drawers is None:
        with _lock:
            if _drawers is None:
                _drawers = {}
                try:
                    explicit = os.getenv("JIMS_MEANING_PATH", "").strip()
                    if explicit:
                        path = Path(explicit)
                    else:
                        from .cloud_artifact import artifact_path

                        repo = Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data"
                        path = artifact_path(f"{os.getenv('JIMS_LEXICON_R2_PREFIX', 'concept-model')}/meaning_drawers.json",
                                             local_fallback=repo / "meaning_drawers.json")
                    if path and Path(path).exists():
                        _drawers = json.loads(Path(path).read_text(encoding="utf-8")).get("drawers", {})
                except Exception:
                    _drawers = {}
    return _drawers


def shares_drawer(term: str, words: list[str]) -> bool:
    """True when `term` and some word in `words` sit in the same meaning drawer."""
    drawers = _load()
    d = drawers.get(_fold(term))
    if d is None:
        return False
    t = _fold(term)
    return any(drawers.get(_fold(w)) == d for w in words if _fold(w) != t)
