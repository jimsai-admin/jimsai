"""memory_index.py — find the memory by meaning, one word one vote.

ConceptIndex (paragraph_linked.py) scores IDF-weighted CLL key overlap. On personal memories it
broke three ways (measured in the console, 2026-10-14):
  * a word the lexicon lacks vanishes ("nurse", "age"; short names "tolu", "aji" < 5 letters),
  * a polysemous word votes once PER SENSE ("work" -> 4 concepts -> 4 votes, so "where does my
    sister work" picked "i moved to lagos for work"),
  * query-side typo repair invents a concept the memory side never gets ("tolu" -> an anagram).
Here every query WORD casts one vote. It matches a memory if any of its CLL concepts, or the word
itself, is in the memory. The vote's weight is learned from data, no word list:
  background rarity  idf of the word across 1M lines of everyday text (BabyLM): "my", "does",
                     "what" weigh almost nothing; an unseen name weighs the most
  local rarity       idf across the stored memories (distinctive in THIS brain)
coverage = share of the question's total weight found in the chosen memory (for refusal).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import live_train as L

HERE = Path(__file__).parent
WORD_DF = HERE / "data" / "word_df_babylm10M.json"


def background_df() -> tuple[dict[str, int], int]:
    if not WORD_DF.exists():
        import babylm_train as B
        lines = B.lines("train", "babylm10M")
        df = Counter()
        for t in lines:
            df.update(set(L.tokenize(t)))
        WORD_DF.write_text(json.dumps({"n": len(lines), "df": {w: c for w, c in df.items() if c >= 2}}), encoding="utf-8")
    d = json.loads(WORD_DF.read_text(encoding="utf-8"))
    return d["df"], d["n"]


def _words(text: str) -> list[str]:
    return [w for w in L.tokenize(text) if any(ch.isalnum() for ch in w)]


class MemoryIndex:
    def __init__(self, shadow, bg: tuple[dict[str, int], int] | None = None):
        self.shadow = shadow
        self.bg_df, self.bg_n = bg or background_df()
        self.docs: list[str] = []
        self.keys: list[set[str]] = []
        self.df: Counter = Counter()
        self._word_keys: dict[tuple[str, str], frozenset[str]] = {}

    def word_keys(self, w: str, mode: str) -> frozenset[str]:
        k = self._word_keys.get((w, mode))
        if k is None:
            c, l = self.shadow.encode(w, mode=mode)
            k = self._word_keys[(w, mode)] = frozenset(c) | frozenset(l) | {f"W:{w}"}
        return k

    def add(self, text: str) -> None:
        c, l = self.shadow.encode(text, mode="document")
        k = set(c) | set(l)
        for w in _words(text):
            k |= self.word_keys(w, "document")
        self.docs.append(text)
        self.keys.append(k)
        self.df.update(k)

    def add_keys(self, text: str, keys: set[str]) -> None:
        """Store a memory whose keys were already computed (same text, same keys as add())."""
        self.docs.append(text)
        self.keys.append(keys)
        self.df.update(keys)

    def bg_idf(self, w: str) -> float:
        return math.log((self.bg_n + 1) / (self.bg_df.get(w, 0) + 1))

    def rank(self, question: str, exclude: int | None = None) -> list[tuple[float, int]]:
        """[(score, memory index)] best first; one vote per distinct question word."""
        qw = list(dict.fromkeys(_words(question)))
        n = len(self.docs)
        votes = []
        for w in qw:
            ks = self.word_keys(w, "query") | self.word_keys(w, "document")
            local = max((math.log((n + 1) / (self.df[k] + 1)) + 1.0 for k in ks if self.df[k]), default=math.log(n + 1) + 1.0)
            votes.append((ks, self.bg_idf(w) * local))
        self.total = sum(v for _, v in votes) or 1.0
        scores = [(sum(v for ks, v in votes if ks & keys), j) for j, keys in enumerate(self.keys) if j != exclude]
        scores.sort(key=lambda t: (-t[0], t[1]))
        return scores

    def link_top(self, question: str, k: int) -> list[int]:
        return [j for _, j in self.rank(question)[:k]]

    def link(self, question: str) -> int:
        return self.link_top(question, 1)[0]

    def best(self, question: str, exclude: int | None = None) -> tuple[int, float, float]:
        """(memory, coverage, lead) - the same signals learned_refusal.py uses."""
        s = self.rank(question, exclude)
        (s1, j1), s2 = s[0], (s[1][0] if len(s) > 1 else 0.0)
        # lead as a share of the WHOLE question's weight: with two memories, one matched "is" in
        # one of them made (s1 - s2) / s1 = 100% and the brain answered "who is the president
        # of france" from "my name is aji" (console, 2026-10-14)
        return j1, s1 / self.total, (s1 - s2) / self.total
