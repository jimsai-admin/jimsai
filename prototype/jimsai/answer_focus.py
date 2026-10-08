"""answer_focus.py — answer the question asked, not "repeat the stored sentence".

A taught self-fact is often several facts in one sentence ("My name is Adaeze and I work
at Kovrinth Labs as a data engineer"). Asked "Where do I work?", JimsAI used to voice the
whole sentence with only the possessive flipped ("Your name is Adaeze and I work at …").

The answer is the CLAUSE of the fact the question is about, minus what the question
already says — a projection of the question onto the fact, language-independent:

  * clauses   a fact splits at sentence punctuation and before a first-person SUBJECT
              that starts a new predicate ("… and | I work at …"); grammatical person
              comes from the sourced paradigms (grammar.jsonl), never a word list.
  * relevance the clause sharing the most content with the question (CLL concepts +
              name literals + shared words) is the one being asked about.
  * voicing   a clause opened by a 1st-person POSSESSIVE flips whole ("Your name is
              Adaeze."). A clause opened by a 1st-person SUBJECT answers with what
              follows the last word the question shares ("Where do I work?" -> "At
              Kovrinth Labs as a data engineer.") — the asker already said "I work";
              this also sidesteps verb agreement ("I am" -> "you am").

Fail-safe: anything unclear returns the claim unchanged (the previous behaviour). It
never adds a word — the output is a sub-span of the verified claim (plus the trusted
person flip), so it cannot fabricate.
"""

from __future__ import annotations

import re

# Numbers with separators stay whole ("300,000", "2.7%", "1,500.25"); hyphenated words
# stay whole ("oxygen-18", "algebro-geometric"); otherwise words or single marks.
_TOK = re.compile(r"\d+(?:[.,]\d+)+%?|\d+%|[\w'’]+(?:-[\w'’]+)*|[^\w\s]")
_QMARKS = ("?", "？", "؟")


def _key(tok: str) -> str:
    from .cll_shadow import surface_key

    return surface_key(tok)


def _is_question(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    if q.rstrip(" .").endswith(_QMARKS):
        return True
    try:
        from .question_openers import has_question_sentence

        if has_question_sentence(q):
            return True
    except Exception:
        pass
    words = re.findall(r"[^\W\d_]+", q)
    if not words:
        return False
    try:
        from .question_openers import get_question_openers
        from .surface_realizer import get_grammar

        g = get_grammar()
        # Discourse markers often precede the question word ("wait what was…",
        # "so where…", "abeg wetin…"), so the opening few words are checked, not one.
        if any("interrogative" in g.closed_roles_any(w) for w in words[:3]):
            return True
        return get_question_openers().is_question_opener(words[0])
    except Exception:
        return False


def _content(text: str, shadow) -> set[str]:
    concepts, literals = shadow.encode(text, mode="query")
    words = {_key(t) for t in _TOK.findall(text) if t[:1].isalnum() and len(t) >= 3}
    return set(concepts) | set(literals) | words


def focus_answer(claim: str, question: str, lang: str = "en") -> str:
    try:
        from .cll_shadow import get_shadow
        from .surface_realizer import flip_person, get_grammar

        g, shadow = get_grammar(), get_shadow()
        if not (g.loaded and getattr(shadow, "loaded", False) and _is_question(question)):
            return claim
        toks = _TOK.findall(claim)
        def _p1(t: str):
            for form in (t.lower(), re.split(r"['’]", t.lower())[0]):  # "I'm" -> "i"
                hit = g.first_person(lang, form) or g.first_person("en", form)
                if hit:
                    return hit
            return None

        person1 = [_p1(t) for t in toks]
        if not any(person1):
            return claim  # not a self-fact: voice as before

        # ── clauses ──
        bounds = [0]
        for i in range(1, len(toks)):
            if toks[i] in (".", ";", "!", "?"):
                bounds.append(i + 1)
            elif (person1[i] and person1[i][0] == "pronoun" and i + 1 < len(toks)
                  and toks[i + 1][:1].isalnum()):
                bounds.append(i)  # a 1st-person subject opening a new predicate
        bounds = sorted(set(b for b in bounds if b < len(toks))) + [len(toks)]
        clauses = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
        if len(clauses) < 1:
            return claim

        # ── relevance ──
        q_content = _content(question, shadow)
        scored = sorted(
            ((len(_content(" ".join(toks[a:b]), shadow) & q_content), (a, b)) for a, b in clauses),
            reverse=True,
        )
        if not scored or scored[0][0] == 0:
            return claim
        if len(scored) > 1 and scored[1][0] == scored[0][0]:
            return claim  # the question touches two clauses equally: keep the whole fact
        best = scored[0][1]
        a, b = best

        # Trim trailing glue the split left behind ("… Adaeze and") and punctuation:
        # a short word that carries no concept, name or digit.
        while b > a + 1:
            t = toks[b - 1]
            c, l = shadow.encode(t, mode="query")
            if not t[:1].isalnum() or (not c and not l and not any(ch.isdigit() for ch in t) and len(t) <= 3):
                b -= 1
            else:
                break
        span = toks[a:b]
        if not span:
            return claim

        # ── voicing ──
        opener = person1[a]
        if opener and opener[0] == "pronoun":
            q_words = {_key(t) for t in _TOK.findall(question)}
            last_shared = max((i for i in range(len(span)) if _key(span[i]) in q_words and i > 0), default=None)
            if last_shared is not None and last_shared + 1 < len(span):
                rest = span[last_shared + 1:]
                text = _join(rest)
                # The fragment must still carry the NEW information — every name the
                # clause has that the question lacks. A cut that drops it ("what db did
                # we pick for kwendal" -> "that one, works fine", losing "pozidb") is
                # not an answer; voice the whole clause instead.
                _, clause_lits = shadow.encode(_join(span), mode="query")
                _, q_lits = shadow.encode(question, mode="query")
                _, rest_lits = shadow.encode(text, mode="query")
                if (set(clause_lits) - set(q_lits)) <= set(rest_lits):
                    return text[:1].upper() + text[1:] + "."
        voiced = flip_person(_join(span), lang)
        voiced = voiced[:1].upper() + voiced[1:]
        return voiced if voiced.endswith((".", "!", "?")) else voiced + "."
    except Exception:
        return claim


def _join(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if out and t[:1].isalnum():
            out += " "
        out += t
    return out


_answer_types: dict | None = None


def _expected_type(question: str) -> dict | None:
    """Answer-type prior for the question's opener, LEARNED from real QA data
    (experiments/qa/learn_answer_types.py -> answer_types.json): e.g. "what year" ->
    digit 1.00, "who was" -> capitalised 0.91. None when no learned opener applies."""
    global _answer_types
    if _answer_types is None:
        _answer_types = {}
        try:
            import json
            import os
            from pathlib import Path

            from .cloud_artifact import artifact_path

            repo = Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data" / "answer_types.json"
            path = artifact_path(f"{os.getenv('JIMS_LEXICON_R2_PREFIX', 'concept-model')}/answer_types.json",
                                 local_fallback=repo)
            if path and path.exists():
                _answer_types = json.loads(path.read_text(encoding="utf-8")).get("openers", {})
        except Exception:
            _answer_types = {}
    words = re.findall(r"[\w']+", (question or "").lower())
    for i, w in enumerate(words[:3]):
        if i + 1 < len(words) and f"{w} {words[i + 1]}" in _answer_types:
            return _answer_types[f"{w} {words[i + 1]}"]
        if w in _answer_types:
            return _answer_types[w]
    return None


def focus_general(claim: str, question: str) -> str | None:
    """Direct answer for a question about ANY fact (not just self-facts): the part of
    the best sentence the question does not already contain. "What are the points of
    algebro-geometric objects?" vs "Prime ideals are the points of algebro-geometric
    objects, …" -> "Prime ideals". The classic reading-comprehension cue, language-
    independent: word overlap + the CLL's own notion of content (concept / name / digit).

    Returns a short span (sub-span of the verified claim — never new words) or None
    when there is no clear one (then the sentence alone is the answer, as before)."""
    try:
        from .cll_shadow import get_shadow

        shadow = get_shadow()
        if not getattr(shadow, "loaded", False) or not _is_question(question):
            return None
        toks = _TOK.findall(claim)
        q_keys = {_key(t) for t in _TOK.findall(question) if t[:1].isalnum()}
        common = getattr(shadow, "_common_words", set())

        def content(t: str) -> bool:
            if not t[:1].isalnum():
                return False
            if any(ch.isdigit() for ch in t):
                return True
            c, l = shadow.encode(t, mode="document")
            return bool(c or l) and _key(t) not in common or (bool(l) and len(t) >= 3)

        new = [t[:1].isalnum() and _key(t) not in q_keys for t in toks]
        # Runs of NEW words (any word the question lacks — "Prime" in "Prime ideals"
        # is common vocabulary but still part of the answer); one shared word may
        # bridge two new parts ("integers OF quadratic number fields"). A run is
        # scored by how much CONTENT it carries.
        runs, i = [], 0
        while i < len(toks):
            if new[i]:
                j, last_new = i, i
                while j + 1 < len(toks) and toks[j + 1][:1].isalnum():
                    if new[j + 1]:
                        last_new = j + 1
                    elif j + 2 < len(toks) and new[j + 2] and toks[j + 2][:1].isalnum():
                        pass  # bridge a single shared word
                    else:
                        break
                    j += 1
                runs.append((i, last_new))
                i = last_new + 1
            else:
                i += 1
        if not runs:
            return None
        expect = _expected_type(question)

        def fit(a: int, b: int) -> float:
            """Likelihood of the run under the learned answer type for this opener."""
            if not expect:
                return 1.0
            words = [t for t in toks[a:b + 1] if t[:1].isalnum()]
            has_digit = any(any(ch.isdigit() for ch in t) for t in words)
            starts_cap = bool(words) and words[0][:1].isupper()
            p = expect["p_digit"] if has_digit else 1 - expect["p_digit"]
            p *= expect["p_cap"] if starts_cap else 1 - expect["p_cap"]
            med = float(expect.get("len_med") or 2)
            return p / (1.0 + abs(len(words) - med) / (med + 1.0))

        shared_content = [
            (not new[k]) and toks[k][:1].isalnum() and _key(toks[k]) not in common for k in range(len(toks))
        ]

        def near(a: int, b: int, window: int = 4) -> int:
            """Question CONTENT words right beside the run — the answer sits next to
            what the question asks about ("PRIME IDEALS [are the points of …]")."""
            return sum(shared_content[k] for k in range(max(0, a - window), min(len(toks), b + 1 + window))
                       if not a <= k <= b)

        scored = [(sum(content(t) for t in toks[a:b + 1]), fit(a, b) * (1 + near(a, b)), a, b) for a, b in runs]
        score, _, a, b = max(scored, key=lambda x: (x[1] if x[0] else -1.0, x[0], -(x[3] - x[2])))
        span = toks[a:b + 1]
        if score == 0 or len(span) > 12 or len(span) >= len([t for t in toks if t[:1].isalnum()]) - 1:
            return None
        text = _join(span).strip(" ,;:")
        return text[:1].upper() + text[1:] if text else None
    except Exception:
        return None
