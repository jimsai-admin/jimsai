"""store.py — M-DB: the language model AS database rows.

Every "parameter" is an inspectable row: (context, next token) -> count, plus per-context
totals. Probability is computed at query time from those rows (interpolated absolute
discounting, normalised), so the model is exactly its data. JimsAI learns the way a person
does — continuously, from everything, and able to unlearn:

  * LAYERS   view = base + workspace + user. The base is shared (built from a corpus); each
             workspace/user has its own rows on top, so what one tenant teaches shapes its
             own answers without touching anyone else's.
  * LEARN    every input is an EVENT (scope, source, text, weight). `observe()` applies it
             immediately — the next query already reflects it. No retraining, no gate on
             what may be learned: safety comes from inspectability, not from refusing data.
  * UNLEARN  `forget(event_id)` subtracts exactly that event's counts (provenance per event).
  * CORRECT  a user correction is a weighted event in their layer.
  * EVIDENCE `explain()` shows, per generated token, the rows and the layer that chose it.

This is the projection pattern (experiments/ele/projection.py IncrementalView): an
append-only event log, current state as a view, O(1) per event. Base rows live in SQLite;
the live layers are in-memory here (Redis/Postgres in production).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import sqlite3
import struct
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BOS, EOS = "<s>", "</s>"
ORDER = 4
DISCOUNT = 0.75
BASE = "base"
# Words + combining marks (Yoruba tone/under-dots survive), or single punctuation marks.
_TOKEN = re.compile(r"[\ẁ-ͯ]+(?:['’][\ẁ-ͯ]+)*|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def _h(tokens: tuple[str, ...]) -> int:
    """Stable signed 64-bit key for a context (Python's hash() is per-process salted)."""
    return struct.unpack("<q", hashlib.blake2b("\x1f".join(tokens).encode(), digest_size=8).digest())[0]


def _grams(text: str):
    """(context key, token, order) for every 1..ORDER-gram of a sentence."""
    toks = [BOS] * (ORDER - 1) + tokenize(text) + [EOS]
    for i in range(ORDER - 1, len(toks)):
        for n in range(1, ORDER + 1):
            ctx = tuple(toks[i - n + 1:i])
            if n > 2 and all(t == BOS for t in ctx):
                continue  # pure-padding contexts beyond the bigram add nothing
            yield _h(ctx), toks[i], n


@dataclass(frozen=True)
class Event:
    id: int
    scope: str
    source: str
    text: str
    weight: int


class LanguageStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db = sqlite3.connect(str(self.path))
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA synchronous=OFF")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS gram (ctx INTEGER, tok TEXT, n INTEGER, c INTEGER, PRIMARY KEY (ctx, tok)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS ctx  (ctx INTEGER PRIMARY KEY, total INTEGER, types INTEGER) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
            """
        )
        # Live layers: scope -> counts. Events keep provenance so any of them can be unlearned.
        self.events: dict[int, Event] = {}
        self._ids = itertools.count(1)
        self.l_gram: dict[str, Counter] = defaultdict(Counter)
        self.l_total: dict[str, Counter] = defaultdict(Counter)
        self.l_types: dict[str, Counter] = defaultdict(Counter)
        self._vocab_n: int | None = None

    # ── base rows (offline, from a corpus) ─────────────────────────────────────────
    def build(self, sentences, flush_at: int = 4_000_000, min_count_high: int = 2) -> dict:
        """Count all 1..ORDER-grams into the base. Singleton rows of order >= 3 are pruned
        after counting; their mass stays in the context totals (falls to backoff)."""
        pending: Counter = Counter()
        n_sent = n_tok = 0

        def flush():
            self.db.executemany(
                "INSERT INTO gram (ctx, tok, n, c) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(ctx, tok) DO UPDATE SET c = c + excluded.c",
                ((ctx, tok, n, c) for (ctx, tok, n), c in pending.items()),
            )
            self.db.commit()
            pending.clear()

        for sent in sentences:
            n_sent += 1
            for key in _grams(sent):
                pending[key] += 1
                n_tok += key[2] == 1
            if len(pending) >= flush_at:
                flush()
        flush()
        self.db.execute("DELETE FROM ctx")
        self.db.execute("INSERT INTO ctx SELECT ctx, SUM(c), COUNT(*) FROM gram GROUP BY ctx")
        self.db.execute("DELETE FROM gram WHERE n >= 3 AND c < ?", (min_count_high,))
        meta = {"sentences": n_sent, "tokens": n_tok}
        self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
        self.db.commit()
        self.db.execute("VACUUM")
        self._vocab_n = None
        self._base_count.cache_clear()
        self._base_ctx.cache_clear()
        return meta

    # ── real-time learning / unlearning ───────────────────────────────────────────
    def _apply(self, ev: Event, sign: int) -> None:
        g, tot, typ = self.l_gram[ev.scope], self.l_total[ev.scope], self.l_types[ev.scope]
        for ctx, tok, _n in _grams(ev.text):
            key = (ctx, tok)
            before = g[key]
            g[key] += sign * ev.weight
            tot[ctx] += sign * ev.weight
            if self._base_count(ctx, tok) == 0:  # a continuation new to this layer's view
                if before <= 0 < g[key]:
                    typ[ctx] += 1
                elif g[key] <= 0 < before:
                    typ[ctx] -= 1
            if g[key] == 0:
                del g[key]
        self._view_ctx.cache_clear()

    def observe(self, text: str, scope: str, source: str = "", weight: int = 1) -> int:
        """Learn from any text, now. Returns the event id (the handle to unlearn it)."""
        ev = Event(next(self._ids), scope, source, text, weight)
        self.events[ev.id] = ev
        self._apply(ev, +1)
        return ev.id

    def correct(self, text: str, scope: str, source: str = "user-correction", weight: int = 5) -> int:
        """A user/workspace correction: the right phrasing, weighted above passive usage."""
        return self.observe(text, scope, source, weight)

    def forget(self, event_id: int) -> bool:
        """Unlearn one event exactly (its counts are subtracted from its layer)."""
        ev = self.events.pop(event_id, None)
        if ev is None:
            return False
        self._apply(ev, -1)
        return True

    def forget_source(self, source: str) -> int:
        ids = [e.id for e in self.events.values() if e.source == source]
        for i in ids:
            self.forget(i)
        return len(ids)

    # ── queries: view over (base, *scopes) ─────────────────────────────────────────
    @lru_cache(maxsize=2_000_000)
    def _base_count(self, ctx: int, tok: str) -> int:
        row = self.db.execute("SELECT c FROM gram WHERE ctx = ? AND tok = ?", (ctx, tok)).fetchone()
        return row[0] if row else 0

    @lru_cache(maxsize=500_000)
    def _base_ctx(self, ctx: int) -> tuple[int, int]:
        row = self.db.execute("SELECT total, types FROM ctx WHERE ctx = ?", (ctx,)).fetchone()
        return (row[0], row[1]) if row else (0, 0)

    @lru_cache(maxsize=500_000)
    def _view_ctx(self, ctx: int, scopes: tuple[str, ...]) -> tuple[int, int]:
        total, types = self._base_ctx(ctx)
        for s in scopes:
            total += self.l_total[s][ctx]
            types += self.l_types[s][ctx]
        return total, types

    def count(self, ctx: int, tok: str, scopes: tuple[str, ...] = ()) -> int:
        return self._base_count(ctx, tok) + sum(self.l_gram[s][(ctx, tok)] for s in scopes)

    def vocab_size(self) -> int:
        if self._vocab_n is None:
            self._vocab_n = self._base_ctx(_h(()))[1] or 1
        return self._vocab_n

    def prob(self, history: tuple[str, ...], tok: str, scopes: tuple[str, ...] = ()) -> float:
        """Interpolated absolute discounting over orders 1..ORDER, uniform floor."""
        p = 1.0 / (self.vocab_size() + 1)  # unseen-word floor (e.g. a brand-new name)
        for n in range(0, ORDER):
            ctx = _h(tuple(history[len(history) - n:]) if n else ())
            total, types = self._view_ctx(ctx, scopes)
            if total <= 0:
                continue
            c = self.count(ctx, tok, scopes)
            p = max(c - DISCOUNT, 0.0) / total + (DISCOUNT * max(types, 1) / total) * p
        return p

    def logprob(self, history: tuple[str, ...], tok: str, scopes: tuple[str, ...] = ()) -> float:
        return math.log(self.prob(tuple(history[-(ORDER - 1):]), tok, scopes))

    def explain(self, tokens: list[str], scopes: tuple[str, ...] = ()) -> list[dict]:
        """Evidence per token: the longest context with support, its count in each layer,
        and the probability — 'why did JimsAI phrase it this way?'"""
        out, hist = [], (BOS,) * (ORDER - 1)
        for tok in tokens + [EOS]:
            ev = {"token": tok, "p": round(self.prob(hist[-(ORDER - 1):], tok, scopes), 5), "context": (), "by_layer": {}}
            for n in range(ORDER - 1, -1, -1):
                ctx_toks = tuple(hist[len(hist) - n:]) if n else ()
                ctx = _h(ctx_toks)
                layers = {BASE: self._base_count(ctx, tok), **{s: self.l_gram[s][(ctx, tok)] for s in scopes}}
                if any(layers.values()):
                    ev["context"], ev["by_layer"] = ctx_toks, {k: v for k, v in layers.items() if v}
                    break
            out.append(ev)
            hist = (hist + (tok,))[-(ORDER - 1):]
        return out

    def unigram_counts(self, limit: int) -> list[tuple[str, int]]:
        return self.db.execute(
            "SELECT tok, c FROM gram WHERE ctx = ? ORDER BY c DESC LIMIT ?", (_h(()), limit)
        ).fetchall()

    def size(self) -> dict:
        g = self.db.execute("SELECT COUNT(*) FROM gram").fetchone()[0]
        c = self.db.execute("SELECT COUNT(*) FROM ctx").fetchone()[0]
        return {"gram_rows": g, "ctx_rows": c, "file_mb": round(self.path.stat().st_size / 1e6, 1)}
