"""realize.py — generation as search over database rows, constrained to verified content.

Input: a content SKELETON (the verified words, in order). Output: a sentence that
contains exactly those content words, in that order, with grammar words (from the
data-derived filler set F) inserted between them where the stored statistics say a
person would put them. The search space contains no other content, so the realizer
cannot invent an entity, value, or claim — the M4b guarantee, with the scorer replaced
by corpus rows (store.LanguageStore) instead of neural weights.

Hypotheses are compared at the same content position (after emitting skeleton word i),
so "of the city" and "of city" compete on P(… city) fairly, not on length.
"""

from __future__ import annotations

from store import BOS, EOS, ORDER, LanguageStore


def realize(store: LanguageStore, skeleton: list[str], fillers: list[str],
            beam: int = 8, inner: int = 12, max_gap: int = 3,
            scopes: tuple[str, ...] = ()) -> list[str]:
    """`scopes` selects the layered view (e.g. ("ws:acme", "user:ada")) over the base."""
    hyps = [(0.0, (BOS,) * (ORDER - 1), ())]
    for target in list(skeleton) + [EOS]:
        frontier, done = hyps, []
        for g in range(max_gap + 1):
            for score, hist, out in frontier:
                done.append((score + store.logprob(hist, target, scopes), (hist + (target,))[-(ORDER - 1):], out + (target,)))
            if g == max_gap:
                break
            grown = []
            for score, hist, out in frontier:
                for f in fillers:
                    grown.append((score + store.logprob(hist, f, scopes), (hist + (f,))[-(ORDER - 1):], out + (f,)))
            grown.sort(key=lambda h: -h[0])
            frontier = grown[:inner]
        done.sort(key=lambda h: -h[0])
        hyps = done[:beam]
    return list(hyps[0][2][:-1])  # drop </s>


def gaps(tokens: list[str], skeleton: list[str]) -> list[tuple[str, ...]]:
    """Filler sequences before/between/after the skeleton words (len(skeleton)+1 gaps).
    Raises if the skeleton is not an exact in-order subsequence — the no-invention check."""
    out, cur, i = [], [], 0
    for t in tokens:
        if i < len(skeleton) and t == skeleton[i]:
            out.append(tuple(cur)); cur = []; i += 1
        else:
            cur.append(t)
    if i != len(skeleton):
        raise AssertionError("content skeleton not preserved")
    out.append(tuple(cur))
    return out
