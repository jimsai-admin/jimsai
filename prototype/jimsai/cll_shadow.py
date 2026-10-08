"""
Concept Language Layer — shadow-mode concept index for the production pipeline.

Activated by JIMS_CONCEPT_INDEX=shadow. In shadow mode this module OBSERVES
every retrieval: it encodes the query and the visible signatures into concept
IDs (from the from-source lexicon built by experiments/concept_model/
build_lexicon.py) and logs what concept-intersection retrieval WOULD have
returned next to what the production engine actually returned. Zero behavior
change — it exists to gather evidence before JIMS_CONCEPT_INDEX=on is judged
by the generative harness (P4 multilingual is the success bar).

Design doc: docs/concept_language_layer.md. Anti-hardcoding protocol applies:
this module contains no vocabulary and no language-specific branches; all
language data comes from the lexicon file (env JIMS_CONCEPT_LEXICON_PATH).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger("jimsai.cll_shadow")

_CJK_RUN = re.compile(r"[一-鿿]+")
_TOKEN = re.compile(r"[^\W_]+")
# Same tokenisation, but combining marks stay inside the word (Yoruba ọ̀, decomposed é).
_TOKEN_MARKED = re.compile(r"[^\W_](?:[^\W_]|[̀-ͯ])*")


def _oov_names_enabled() -> bool:
    """Case-independent OOV name-evidence (JIMS_OOV_NAMES, default on). A toggle
    so the messy-input recall fix can be A/B'd against gap-honesty cleanly."""
    return os.getenv("JIMS_OOV_NAMES", "1").lower() not in {"0", "false", "no", "off"}


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def surface_key(surface: str) -> str:
    text = _strip_marks(surface.lower())
    text = re.sub(r"[^\w一-鿿]+", " ", text).strip()
    text = re.sub(r"(?<=[一-鿿]) (?=[一-鿿])", "", text)
    return re.sub(r"\s+", " ", text)


class ConceptShadowIndex:
    """Language-agnostic concept encoder + posting-list index, shadow-only."""

    def __init__(self, lexicon_path: str | None = None):
        # The lexicon is a GROWING reference artifact, so it is not bundled in the
        # deployment package. It lives in R2 (single source of truth for local AND
        # deploy); the repo's data/ file is only the offline-dev fallback. An
        # explicit path (arg or JIMS_CONCEPT_LEXICON_PATH) still wins, for tests.
        repo_data = Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data"
        prefix = os.getenv("JIMS_LEXICON_R2_PREFIX", "concept-model")
        explicit = lexicon_path or os.getenv("JIMS_CONCEPT_LEXICON_PATH", "")
        # The compiled, shared snapshot (lexicon_snapshot.py) replaces the full jsonl
        # parse — and the 82 MB download — whenever no explicit path pins a file.
        snapshot = None
        if not explicit:
            from .lexicon_snapshot import get_snapshot

            snapshot = get_snapshot()
        if explicit:
            path = Path(explicit)
        elif snapshot is not None:
            path = Path("lexicon-snapshot")
        else:
            from .cloud_artifact import artifact_path

            path = artifact_path(
                f"{prefix}/lexicon.jsonl",
                local_fallback=repo_data / "lexicon.jsonl",
            ) or (repo_data / "lexicon.jsonl")
        # surface key → list of concept ids (source/popularity order), all languages pooled:
        # shadow mode cannot trust query language detection, so it matches every language's
        # surfaces at once (recall-first; production 'on' mode can add language priors).
        self.surfaces: dict[str, list[str]] = defaultdict(list)
        self.loaded = False
        # Typo-robust O(1) lookups over the growing lexicon (no word lists):
        #   skeleton — (first char, last char, sorted interior): identifies a
        #     word from its anchors, robust to interior transpositions
        #     ("proejct" → "project"), the dominant real-typo class.
        #   anagram  — sorted full letters: catches transpositions that move
        #     the boundary characters. Both require a UNIQUE candidate.
        self._skeleton: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        self._anagram: dict[str, set[str]] = defaultdict(set)
        # Original surface forms per single-word key (case + marks intact): what the
        # exact-form rule for common words checks against (see _exact_concepts).
        self._forms: dict[str, list[list[str]]] = {}
        self._closed: set[str] | None = None
        if snapshot is not None or path.exists():
            if snapshot is not None:
                self.surfaces = defaultdict(list, snapshot["surfaces"])
                self._forms = snapshot.get("forms", {})
            else:
                with path.open(encoding="utf-8") as fh:
                    for line in fh:
                        row = json.loads(line)
                        key = surface_key(row["surface"])
                        if key and row["concept"] not in self.surfaces[key]:
                            self.surfaces[key].append(row["concept"])
                        if key and " " not in key:
                            pair = [unicodedata.normalize("NFC", row["surface"]), row["concept"]]
                            if pair not in self._forms.setdefault(key, []):
                                self._forms[key].append(pair)
            for key in self.surfaces:
                if " " in key or _CJK_RUN.search(key):
                    continue
                if len(key) >= 5:
                    self._skeleton[(key[0], key[-1], "".join(sorted(key[1:-1])))].add(key)
                if len(key) >= 4:
                    self._anagram["".join(sorted(key))].add(key)
            self.loaded = True
            self._max_phrase = max((k.count(" ") + 1 for k in self.surfaces), default=1)
            self._max_cjk = max((len(k) for k in self.surfaces if _CJK_RUN.fullmatch(k)), default=4)
            logger.info("CLL shadow index loaded: %d surface keys from %s", len(self.surfaces), path)
        else:
            logger.warning("CLL shadow: lexicon not found at %s — shadow disabled", path)
        # Common vocabulary (from source, per language) — the words the noun-only
        # lexicon misses (verbs/adverbs/function words). Marking them "known, not
        # a name" is what makes "OOV ⇒ probably a name" reliable on messy
        # lowercase prose; without it, "going"/"where" get mistaken for entities.
        # Data, not a hardcoded stop-list — experiments/concept_model/fetch_common_words.py.
        self._common_words: set[str] = set()
        if snapshot is not None:
            common_path = None
            self._common_words = set(snapshot["common_keys"])
            logger.info("CLL shadow: %d common words loaded", len(self._common_words))
        elif explicit:
            common_path = path.parent / "common_words.jsonl"
        else:
            from .cloud_artifact import artifact_path

            common_path = artifact_path(
                f"{prefix}/common_words.jsonl",
                local_fallback=repo_data / "common_words.jsonl",
            ) or (repo_data / "common_words.jsonl")
        # Ordinary words LEARNED from casing (not names) — used only by the entity gate
        # (is_ordinary), never to drop a word's literal/ranking role.
        self._ordinary: set[str] = set(snapshot.get("ordinary_keys", [])) if snapshot is not None else set()
        if snapshot is None:
            learned_path = (path.parent / "learned_common.jsonl") if explicit else (repo_data / "learned_common.jsonl")
            if learned_path.exists():
                with learned_path.open(encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            k = surface_key(json.loads(line)["surface"])
                        except Exception:
                            continue
                        if k:
                            self._ordinary.add(k)
        if common_path is not None and common_path.exists():
            with common_path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        k = surface_key(json.loads(line)["surface"])
                    except Exception:
                        continue
                    if k:
                        self._common_words.add(k)
            logger.info("CLL shadow: %d common words loaded", len(self._common_words))
        self._sig_concepts: dict[str, frozenset[str]] = {}
        # Owner scope per indexed signature (workspace_id, user_id): routing evidence
        # must only count what the asking workspace/user can see.
        self._sig_scope: dict[str, tuple[str | None, str | None]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._assertive: dict[str, set[str]] = defaultdict(set)
        # Corpus name-memory: tokens seen capitalized MID-sentence anywhere in
        # an indexed document are name-evidenced everywhere (frequency is the
        # wrong signal — popular entities stay names however often discussed).
        self._name_evidence: set[str] = set()
        self._doc_count = 0
        # LEARNED common vocabulary — for languages no external frequency list
        # covers (low-resource: Yoruba, Pidgin, …). Background spread of each OOV
        # literal across DISTINCT SCOPES (workspaces/users): a token many separate
        # people use is common vocabulary (Zipf), not a name — the same
        # distributional signal ELE uses, language-universal, no word list.
        # Cold-start honest: a brand-new language must be SEEN before its common
        # words are learned (you cannot know them a priori). Threshold is a scope
        # count; one team's entity never spreads across this many workspaces.
        # Distributionally-learned common vocabulary (any language). Cloud-backed so
        # it SURVIVES Lambda cold starts and accumulates over time instead of
        # resetting each invocation; degrades to in-memory if Redis is unavailable.
        from .cloud_counter import CloudCounter
        # Counted per DISTINCT SCOPE (workspace, else user), not per document: a word
        # common to a language spreads across many people's workspaces, while an entity
        # one team discusses over and over stays inside theirs. Per-document counting
        # made a frequently-discussed name ("zorvenqia", taught then asked about 3x)
        # turn "common" and stop being a name — the more you talked about something,
        # the more JimsAI forgot it was a name. New namespace: the old per-document
        # counts carried exactly that pollution.
        self._bg_df = CloudCounter(os.getenv("JIMS_BG_DF_NS", "jims:cll:bg_scopes"))
        self._bg_seen = CloudCounter(os.getenv("JIMS_BG_SEEN_NS", "jims:cll:bg_seen"))
        self._common_df_threshold = int(os.getenv("JIMS_COMMON_DF", "4"))

    def _closed_words(self) -> set[str]:
        """Sourced closed-class words (pronouns of any person, possessives,
        determiners — grammar.jsonl, every language)."""
        if self._closed is None:
            try:
                from .surface_realizer import get_grammar

                g = get_grammar()
                # Noun-phrase grammar only. Interrogatives are applied per detected
                # language by speech-act detection, never across languages here (the
                # scraped French set includes "audit", an English content word).
                self._closed = {
                    w for per_lang in getattr(g, "closed", {}).values()
                    for w, roles in per_lang.items() if set(roles) - {"interrogative"}
                }
            except Exception:
                self._closed = set()
        return self._closed

    def _single_word_concepts(self, key: str, raw: str, orig: str | None, mid_sentence: bool) -> list[str]:
        """Concepts a single word may evoke. Case/diacritic folding is how the index
        recovers variants of CONTENT words, but it also lets grammar words collide
        with unrelated entries: "as" -> arsenic (symbol "As"), "the" -> tea (French
        "thé"), "at" -> Appalachian Trail ("AT"). Those false concepts then poisoned
        tone ("I'm sorry to hear that" for "…as a data engineer"), relevance and
        speech-act detection. Two data-driven rules, no word list:
          * a sourced closed-class word is grammar, never a concept;
          * a COMMON word (sourced frequency data) evokes a concept only through an
            exact surface form — same diacritics, and a capitalised-only form
            (symbol/name) only when the token itself is capitalised mid-sentence,
            the same name-evidence rule the index already uses."""
        cands = self.surfaces.get(key, [])
        if raw.lower() in self._closed_words():
            return []
        if orig is None or not self._forms or surface_key(raw) not in self._common_words:
            return cands[:3]
        allowed = set()
        for form, concept in self._forms.get(key, ()):
            if form.lower() != orig.lower():
                continue  # differs in diacritics: a different word ("thé" is not "the")
            if form != form.lower() and not (mid_sentence and form == orig):
                continue  # symbol/name form, but the token is not a mid-sentence capital
            allowed.add(concept)
        return [c for c in cands if c in allowed][:3]

    def _typo_repair(self, word: str) -> str | None:
        """O(1) recovery of a misspelled CONTENT word from its letter anchors.
        Only fires on a unique candidate; unknown-but-correct words stay
        unknown (soft literals) rather than being guessed at."""
        if len(word) >= 5:
            candidates = self._skeleton.get((word[0], word[-1], "".join(sorted(word[1:-1])))) or set()
            candidates = candidates - {word}
            if len(candidates) == 1:
                return next(iter(candidates))
        if len(word) >= 4:
            candidates = self._anagram.get("".join(sorted(word))) or set()
            candidates = candidates - {word}
            if len(candidates) == 1:
                return next(iter(candidates))
        # NOTE: a general edit-distance-1 repair was tried and rejected — it produced
        # confident-WRONG unique corrections ("meltin" -> "melvin", "pressue" ->
        # "perseus"), because an insertion/deletion typo can land uniquely on an
        # UNRELATED word. The skeleton/anagram keys are safe precisely because they
        # preserve the letter multiset (a scramble is almost surely the intended
        # word). Repairing insertion/deletion typos safely needs frequency/context
        # disambiguation (roadmap), not a bare unique-candidate rule; until then an
        # unrecovered typo stays a soft literal — a miss is safer than a wrong word.
        return None

    # ── encoding ──

    def encode(self, text: str, mode: str = "query") -> tuple[set[str], set[str]]:
        """→ (concept ids, hard literal keys). No language argument by design.

        Asymmetric literal policy (M1 shadow finding, 2026-07-07):
        - mode="document" (indexing): recall-first — ANY capitalized or
          digit-bearing unknown token indexes as a literal, including
          sentence-initial ones. A record must never lose its entity because
          the entity opened the sentence ("Tepogi is in ..." must index
          L:tepogi, or literal-gated queries veto the correct record).
        - mode="query": precision — digits or MID-sentence capitals as before
          (French "Quelle ..." must not gate), plus corpus-memory promotion: a
          sentence-initial capitalized token DOES count as a literal when the
          index has already seen it as one (orthography alone is not name
          evidence, but corpus memory is).
        """
        concepts: set[str] = set()
        literals: set[str] = set()
        text = re.sub(r"(?<=[一-鿿])[^\w一-鿿]+(?=[一-鿿])", "", text)
        for match in re.finditer(r"[一-鿿]+|[^一-鿿]+", text):
            chunk = match.group(0)
            if _CJK_RUN.fullmatch(chunk):
                i = 0
                while i < len(chunk):
                    for size in range(min(self._max_cjk, len(chunk) - i), 0, -1):
                        piece = chunk[i : i + size]
                        if piece in self.surfaces or size == 1:
                            concepts.update(self.surfaces.get(piece, [])[:3])
                            i += size
                            break
            else:
                stripped = _strip_marks(chunk)
                # Sentence-initial capitalization is orthography, not name
                # evidence: only mid-sentence capitals or digits mark a token
                # as name-like. (Discovered live: French "Quelle ..." became a
                # spurious gating literal and vetoed a correct match.)
                # Clause boundaries include ':' — a colon introduces a clause
                # ("prompt: Which city…"), so the following token is clause-
                # initial and its capitalization is orthography, not name
                # evidence. Punctuation semantics, not language vocabulary.
                sentence_initial: set[int] = set()
                pos = 0
                for sentence_match in re.finditer(r"[^.!?。？！:：]+", stripped):
                    first = _TOKEN.search(sentence_match.group(0))
                    if first:
                        sentence_initial.add(pos)
                    pos += len(_TOKEN.findall(sentence_match.group(0)))
                words = _TOKEN.findall(stripped)
                # The same tokens with case and diacritics intact (aligned 1:1), for
                # the exact-form rule; None if alignment is not certain.
                orig_words = _TOKEN_MARKED.findall(unicodedata.normalize("NFC", chunk))
                if len(orig_words) != len(words):
                    orig_words = None
                i = 0
                while i < len(words):
                    matched = False
                    for size in range(min(self._max_phrase, len(words) - i), 0, -1):
                        phrase = " ".join(w.lower() for w in words[i : i + size])
                        if phrase in self.surfaces:
                            if size == 1:
                                concepts.update(self._single_word_concepts(
                                    phrase, words[i], orig_words[i] if orig_words else None,
                                    mid_sentence=i not in sentence_initial,
                                ))
                            else:
                                concepts.update(self.surfaces[phrase][:3])
                            i += size
                            matched = True
                            break
                    if not matched:
                        raw = words[i]
                        key = f"L:{raw.lower()}"
                        has_digit = any(ch.isdigit() for ch in raw)
                        has_upper = any(ch.isupper() for ch in raw)
                        # CASE-INDEPENDENT name evidence. Reaching this branch
                        # means the token is OUT-OF-VOCABULARY (the lexicon
                        # matched no phrase/surface for it). An OOV token of
                        # content-word length that is not a typo of a known word
                        # is probably a NAME — whether or not it is capitalised.
                        # This is what lets a fact written in lowercase natural
                        # prose ("…we went with pozidb…") index its entities at
                        # all; capitalisation was an idealised-world assumption.
                        # No entity list: the signal is "the lexicon doesn't know
                        # this word." Function words / filler are < 5 chars or
                        # resolve via typo-repair, so they are excluded.
                        repaired = self._typo_repair(raw.lower())
                        # A common word is NOT a name, even though the noun-only
                        # lexicon proper doesn't carry it. "Common" = in the
                        # sourced external list (well-resourced languages) OR
                        # LEARNED distributionally — recurring across many indexed
                        # documents (low-resource languages with no external list).
                        is_common = (
                            surface_key(raw) in self._common_words
                            or self._bg_df.get(key, 0) >= self._common_df_threshold
                        )
                        oov_name = (
                            len(raw) >= 5 and not repaired and _oov_names_enabled()
                            and not is_common
                        )
                        # A capitalized token that is NOT a common word is a NAME
                        # wherever it sits — only sentence-initial COMMON words ("The",
                        # "What", "My") are excluded, since every sentence opens
                        # capitalized. The old rule dropped ALL sentence-initial
                        # capitals and so lost the SUBJECT entity that opens a
                        # statement ("Zofa is a company…"), which then made the
                        # discourse focus latch onto a mid-sentence value instead. This
                        # keeps gap-honesty (a ghost entity is an uncommon capital ->
                        # still a name -> still gated) while capturing real subjects.
                        cap_name = has_upper and not is_common
                        if mode == "document":
                            name_like = has_digit or cap_name or oov_name
                            if cap_name or oov_name:
                                self._name_evidence.add(key)  # name evidence
                        else:
                            # Query side mirrors the doc side; a corpus-backed name
                            # also counts even if it looks common here.
                            name_like = (
                                has_digit or oov_name or cap_name
                                or (has_upper and key in self._name_evidence)
                            )
                        if name_like:
                            literals.add(key)
                        elif mode == "query" and repaired:
                            concepts.update(self.surfaces[repaired][:3])
                        i += 1
        return concepts, literals

    # ── shadow observation / concept retrieval ──

    def is_ordinary(self, surface: str) -> bool:
        """True when people write this word lowercase mid-sentence (learned from
        corpora): ordinary vocabulary, never a name — whatever the lexicon lacks."""
        s = surface.lower()
        return surface_key(s[2:] if s.startswith("l:") else s) in self._ordinary

    def is_name_evidence(self, surface: str) -> bool:
        """True if the corpus has ever seen `surface` as a NAME (capitalized
        mid-sentence / OOV entity in an indexed document). This is what separates a
        genuine entity anchor from a function word that merely fell out of the noun
        lexicon: 'Lagos' becomes name evidence the instant a fact mentioning it is
        learned; 'where'/'quel'/'do' never do. Real-time learning made concrete —
        the anchor set grows only as real entities are taught."""
        s = surface.lower()
        key = s if s.startswith("l:") else f"l:{s}"
        return key.replace("l:", "L:", 1) in self._name_evidence

    def _gate_literal(self, key: str) -> bool:
        """A query literal participates in the hard gate iff it is genuine
        name evidence: seen capitalized mid-sentence somewhere in the corpus
        (name-memory), or never seen at all (a ghost entity must veto — gap
        honesty is an index property). Frequency is deliberately NOT the
        signal: it conflates function words with popular entities."""
        return key in self._name_evidence or len(self._postings.get(key, ())) == 0

    def index_documents(self, visible_signatures: list) -> None:
        """Per-sentence indexing: a key found in a DECLARATIVE sentence is
        assertive evidence; in an interrogative sentence it is mere mention.
        'Questions don't assert' enforced at the index, symmetric with the
        claim-selection rule in the reasoning bridge."""
        for sig in visible_signatures:
            sig_id = getattr(sig, "id", None)
            if sig_id is None or sig_id in self._sig_concepts:
                continue
            text = str(getattr(sig, "raw_excerpt", "") or "")
            all_keys: set[str] = set()
            for chunk in re.split(r"(?<=[.!?。？！؟])\s+", text):
                if not chunk.strip():
                    continue
                concepts, literals = self.encode(chunk, mode="document")
                keys = concepts | literals
                all_keys |= keys
                if not chunk.rstrip(" .").endswith(("?", "？", "؟")):
                    for key in keys:
                        self._assertive[key].add(sig_id)
            # Coreference links (set at ingest): a fact with no name of its own that
            # the dialogue focus resolved to an entity ("they build pumps" -> Kembo) is
            # posted UNDER that entity as name evidence, so an entity query retrieves it
            # even though the sentence never names the entity.
            about = getattr(sig, "metadata", {}) or {}
            for ent in about.get("about_entities", []) or []:
                ent_key = f"L:{str(ent).lower()}"
                all_keys.add(ent_key)
                self._assertive[ent_key].add(sig_id)
                self._name_evidence.add(ent_key)
            self._sig_concepts[sig_id] = frozenset(all_keys)
            self._sig_scope[sig_id] = (getattr(sig, "workspace_id", None), getattr(sig, "user_id", None))
            scope = getattr(sig, "workspace_id", None) or getattr(sig, "user_id", None) or "global"
            for key in all_keys:
                self._postings[key].add(sig_id)
                if key.startswith("L:"):
                    # learn common vocabulary distributionally: +1 per new scope using it
                    seen_key = f"{scope}{key}"
                    if self._bg_seen.get(seen_key, 0) == 0:
                        self._bg_seen.incr(seen_key)
                        self._bg_df.incr(key)
            self._doc_count += 1
            self._bg_df.flush()   # write-behind the learned df to cloud (cold-start durable)
            self._bg_seen.flush()

    def _visible(self, sig_id: str, workspace_id: str | None, user_id: str | None) -> bool:
        """Same rule as ProductionRuntime._visible_to_scope: a workspace sees its own
        signatures, a user their own personal ones, everyone the unscoped ones."""
        ws, user = self._sig_scope.get(sig_id, (None, None))
        if ws:
            return bool(workspace_id) and ws == workspace_id
        if user:
            return bool(user_id) and user == user_id
        return True

    def _known(self, key: str, workspace_id: str | None, user_id: str | None, scoped: bool) -> bool:
        postings = self._postings.get(key, ())
        if not scoped:
            return len(postings) > 0
        return any(self._visible(sid, workspace_id, user_id) for sid in postings)

    def known_query_literals(self, query: str, workspace_id: str | None = None,
                             user_id: str | None = None) -> int:
        """How many of the query's hard literals the corpus already knows — counted
        only over signatures the asking workspace/user can SEE. Used as ROUTING
        evidence: a query naming known workspace entities is a memory question
        regardless of what its wording resembles. (Unscoped, one tenant's taught
        words re-routed another tenant's messages — measured 2026-10-08.)"""
        if not self.loaded:
            return 0
        _, literals = self.encode(query)
        scoped = workspace_id is not None or user_id is not None
        return sum(1 for lit in literals if self._known(lit, workspace_id, user_id, scoped))

    def known_terms(self, terms: list[str], workspace_id: str | None = None, user_id: str | None = None) -> int:
        """How many of the given terms (already-normalized entity strings,
        e.g. inherited dialogue focus) the corpus knows as indexed literals.
        Case-insensitive; checks postings directly rather than re-encoding —
        an inherited entity arrives lowercased and would not re-tokenize as a
        capitalized literal."""
        if not self.loaded:
            return 0
        return sum(1 for t in terms
                   if t and self._known(f"L:{t.lower()}", workspace_id, user_id, workspace_id is not None or user_id is not None))

    def concept_hits(self, query: str, visible_signatures: list,
                     limit: int = 8) -> list[str]:
        """Ordered concept-index retrieval (used by shadow reports AND on-mode
        candidate injection). The hard-literal gate applies only to RARE query
        literals — a ghost entity (df 0) correctly vetoes everything."""
        if not self.loaded:
            return []
        self.index_documents(visible_signatures)
        q_concepts, q_literals = self.encode(query)
        gate_literals = {l for l in q_literals if self._gate_literal(l)}
        if any(len(self._postings.get(l, ())) == 0 for l in gate_literals):
            # The asked-about entity is unknown to the corpus: the concept
            # index ABSTAINS (returns nothing) rather than matching on
            # co-occurring words — gap honesty as an index property.
            return []
        candidates: dict[str, float] = defaultdict(float)
        assertive_hit: set[str] = set()
        for key in q_concepts | q_literals:
            df = len(self._postings.get(key, ()))
            if not df:
                continue
            idf = math.log(1.0 + self._doc_count / df)
            for sig_id in self._postings[key]:
                if gate_literals and not (gate_literals & self._sig_concepts[sig_id]):
                    continue
                # Assertive occurrences (declarative sentences) outweigh mere
                # mentions in questions — records that STATE things about the
                # asked-about entity rank above records that ASK about it.
                if sig_id in self._assertive.get(key, ()):
                    assertive_hit.add(sig_id)
                    candidates[sig_id] += idf * 2.0
                else:
                    candidates[sig_id] += idf
        # "Questions don't assert" at the index: a record that only MENTIONS the
        # query's concepts inside a question (a stored prompt / prior query, or
        # the current query echoed into memory) states nothing and must never be
        # returned as a fact answer. Keep only records with >=1 assertive match.
        # (If nothing asserts — a corpus of only questions — fall back to all, so
        # the honest gap path still runs rather than a hard crash.)
        answerable = {s: sc for s, sc in candidates.items() if s in assertive_hit}
        ranked = answerable or candidates
        return [sid for sid, _ in sorted(ranked.items(), key=lambda kv: -kv[1])[:limit]]

    def observe(
        self,
        query: str,
        visible_signatures: list,
        actual_result_ids: list[str],
        limit: int = 8,
    ) -> dict:
        """Index visible signatures (cached), run concept retrieval, log the diff."""
        if not self.loaded:
            return {}
        shadow_ids = self.concept_hits(query, visible_signatures, limit=limit)
        q_concepts, q_literals = self.encode(query)

        actual = set(actual_result_ids)
        shadow = set(shadow_ids)
        report = {
            "query": query[:300],
            "query_concepts": len(q_concepts),
            "query_literals": len(q_literals),
            "shadow_hits": shadow_ids,
            "agreement": sorted(actual & shadow),
            "shadow_only": sorted(shadow - actual),
            "actual_only": sorted(actual - shadow),
        }
        # Durable evidence sink (JIMS_CLL_SHADOW_LOG=<path>): append one JSON
        # line per observation so agreement analysis never depends on console
        # logger configuration. Failure here must never affect retrieval.
        sink = os.getenv("JIMS_CLL_SHADOW_LOG", "").strip()
        if sink:
            try:
                with open(sink, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(report, ensure_ascii=False) + "\n")
            except OSError:
                pass
        logger.info(
            "CLL shadow: concepts=%d literals=%d | shadow=%d actual=%d agree=%d shadow_only=%d actual_only=%d",
            len(q_concepts), len(q_literals), len(shadow), len(actual),
            len(actual & shadow), len(shadow - actual), len(actual - shadow),
        )
        return report


_shadow: ConceptShadowIndex | None = None


def shadow_enabled() -> bool:
    return os.getenv("JIMS_CONCEPT_INDEX", "off").strip().lower() == "shadow"


def index_enabled() -> bool:
    """JIMS_CONCEPT_INDEX=on: concept-index hits are MERGED into production
    retrieval (observe() still records the same evidence report)."""
    return os.getenv("JIMS_CONCEPT_INDEX", "off").strip().lower() == "on"


def get_shadow() -> ConceptShadowIndex:
    global _shadow
    if _shadow is None:
        _shadow = ConceptShadowIndex()
    return _shadow
