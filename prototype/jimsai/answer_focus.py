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

_TOK = re.compile(r"[\w'’]+|[^\w\s]")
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
