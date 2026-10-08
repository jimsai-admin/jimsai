"""question_openers.py — which words open QUESTIONS, learned from usage, any language.

People often leave off the "?" ("whats muvrenko replacing again", "abeg where zorvenqia
dey stay now"), and without it a question was read as a statement to remember. A word
list of question words is not acceptable (it never covers the next language), and the
sourced interrogatives (grammar.jsonl, role "interrogative") only exist where Wiktionary
documents them. So JimsAI LEARNS question openers from the messages it receives: every
message that ends in a question mark is evidence that its first word opens questions;
every message that does not is evidence against. A first word that has opened questions
at least as often as anything else — with minimal support — is a question opener.

Real-time and per-language by construction (it learns Pidgin "wetin", Yoruba "báwo" from
the people who write them), persisted in Redis via CloudCounter so it survives Lambda
cold starts and keeps growing — the same pattern as the learned common vocabulary.
"""

from __future__ import annotations

import os
import re
import threading

from .cloud_counter import CloudCounter

_FIRST = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_QMARKS = ("?", "？", "؟", "¿")


def _first_word(text: str) -> str | None:
    m = _FIRST.search(text or "")
    if not m:
        return None
    from .cll_shadow import surface_key

    return surface_key(m.group(0)) or None


class QuestionOpeners:
    def __init__(self) -> None:
        self._q = CloudCounter(os.getenv("JIMS_QOPEN_NS", "jims:speech:q_open"))
        self._s = CloudCounter(os.getenv("JIMS_SOPEN_NS", "jims:speech:s_open"))
        self._min_support = int(os.getenv("JIMS_QOPEN_MIN", "3"))

    def observe(self, text: str) -> None:
        """Learn from one incoming message (call for EVERY message)."""
        w = _first_word(text)
        if not w:
            return
        if text.rstrip().endswith(_QMARKS) or text.lstrip().startswith("¿"):
            self._q.incr(w)
        else:
            self._s.incr(w)

    def is_question_opener(self, word: str) -> bool:
        w = _first_word(word)
        if not w:
            return False
        q, s = self._q.get(w), self._s.get(w)
        return q >= self._min_support and q >= s


_SENTENCE = re.compile(r"[^.!?？؟]*[.!?？؟]+")


def has_question_sentence(text: str) -> bool:
    """True if any sentence of 3+ words in the message is closed by a question mark,
    wherever it sits: "ok so basically um What database does Gomite use? thx" is a
    question even though it does not END with "?". A bare 1-2 word "X?" is a topic
    marker ("kwendal? oh we went with pozidb"), not a question."""
    for m in _SENTENCE.finditer(text or ""):
        seg = m.group(0).strip()
        if seg.rstrip(".!").endswith(("?", "？", "؟")) and len(re.findall(r"[\w']+", seg)) >= 3:
            return True
    return False


def asking_text(text: str) -> str:
    """The part of a message that ASKS: its question sentences (3+ words, closed by a
    question mark) when it has any, else the whole message. A question buried in
    noise or chatter is answered from what it asks, not from every word around it."""
    asks = [m.group(0).strip() for m in _SENTENCE.finditer(text or "")
            if m.group(0).strip().rstrip(".!").endswith(("?", "？", "؟"))
            and len(re.findall(r"[\w']+", m.group(0))) >= 3]
    return " ".join(asks) if asks else (text or "")


_inst: QuestionOpeners | None = None
_lock = threading.Lock()


def get_question_openers() -> QuestionOpeners:
    global _inst
    if _inst is None:
        with _lock:
            if _inst is None:
                _inst = QuestionOpeners()
    return _inst
