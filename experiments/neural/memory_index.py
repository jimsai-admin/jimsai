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
        """The word itself, plus its CLL meanings when a concept layer is given (shadow=None:
        words only - no CLL rules at all)."""
        k = self._word_keys.get((w, mode))
        if k is None:
            if self.shadow is None:
                k = frozenset({f"W:{w}"})
            else:
                c, l = self.shadow.encode(w, mode=mode)
                k = frozenset(c) | frozenset(l) | {f"W:{w}"}
            self._word_keys[(w, mode)] = k
        return k

    def add(self, text: str) -> None:
        if self.shadow is None:
            k = set()
        else:
            c, l = self.shadow.encode(text, mode="document")
            k = set(c) | set(l)
        for w in _words(text):
            k |= self.word_keys(w, "document")
        self.docs.append(text)
        self.keys.append(k)
        self.df.update(k)

    def empty(self) -> "MemoryIndex":
        """A new, empty store of the same kind sharing this one's caches."""
        e = MemoryIndex(self.shadow, (self.bg_df, self.bg_n))
        e._word_keys = self._word_keys
        return e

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


class FusedIndex(MemoryIndex):
    """The word-vote rule fused with the brain's own learned finder (dense_finder.py).

    Measured on LoCoMo conversations it never saw (2-9; weight set on 0-1): first pick right
    36.5% (rule) / 19.7% (learned alone) / 39.8% (fused); top 5 57.5 / 37.0 / 60.9.
    score = (1 - w) * z(word-vote score) + w * z(learned similarity), z over this store.
    Signals for the "I don't know" decision: coverage = the rule's share of the question found in
    the chosen memory; lead = fused score gap to the runner-up (z units)."""

    def __init__(self, shadow, finder, vocab, weight: float = 0.5, bg=None, cache: dict | None = None):
        super().__init__(shadow, bg)
        self.finder, self.vocab, self.weight = finder, vocab, weight
        self.vec_cache = cache if cache is not None else {}
        self.vecs: list = []

    def empty(self) -> "FusedIndex":
        e = FusedIndex(self.shadow, self.finder, self.vocab, self.weight, (self.bg_df, self.bg_n), self.vec_cache)
        e._word_keys = self._word_keys
        return e

    def _vec(self, text: str):
        import torch
        v = self.vec_cache.get(text)
        if v is None:
            with torch.no_grad():
                v = self.vec_cache[text] = self.finder.encode([text], self.vocab, "memory")[0].cpu()
        return v

    def add(self, text: str) -> None:
        super().add(text)
        self.vecs.append(self._vec(text))

    def add_keys(self, text: str, keys: set[str]) -> None:
        super().add_keys(text, keys)
        self.vecs.append(self._vec(text))

    def rank(self, question: str, exclude: int | None = None) -> list[tuple[float, int]]:
        import torch
        wv_ranked = super().rank(question, exclude)                 # sets self.total
        keep = [j for j in range(len(self.docs)) if j != exclude]
        wv = torch.zeros(len(self.docs))
        for s, j in wv_ranked:
            wv[j] = s
        with torch.no_grad():
            q = self.finder.encode([question], self.vocab, "question")[0].cpu()
        dn = torch.stack(self.vecs) @ q
        self._dn = dn                                              # raw similarity per memory (relevance gate)
        self._q = q                                                # the question's embedding (about-the-person head)
        idx = torch.tensor(keep)
        def z(v):
            v = v[idx]
            return (v - v.mean()) / (v.std(unbiased=False) + 1e-6)
        fused = (1 - self.weight) * z(wv) + self.weight * z(dn)
        self._wv = wv
        out = [(float(f), j) for f, j in zip(fused.tolist(), keep)]
        out.sort(key=lambda t: (-t[0], t[1]))
        return out

    def best(self, question: str, exclude: int | None = None) -> tuple[int, float, float]:
        s = self.rank(question, exclude)
        f1, j1 = s[0]
        f2 = s[1][0] if len(s) > 1 else f1 - 1.0          # one memory: a fixed one-unit lead
        return j1, float(self._wv[j1]) / self.total, f1 - f2


class EmbedFinder:
    """An open sentence-embedding model as the learned half of FusedIndex (finder_bench.py measures
    which model and weight). Same interface as dense_finder: encode(texts, vocab, role)."""

    def __init__(self, name: str, query_prefix: str = "", memory_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device="cpu")
        self.model.max_seq_length = 256
        self.prefix = {"question": query_prefix, "memory": memory_prefix}

    def encode(self, texts: list[str], vocab=None, role: str = "memory"):
        import torch
        v = self.model.encode([self.prefix[role] + t for t in texts], normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=False)
        return torch.from_numpy(v).float()
