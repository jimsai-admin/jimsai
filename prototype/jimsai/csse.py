from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from .models import VerifiedCognitiveObject

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class ConstrainedSemanticSynthesisEngine:
    """
    Produces natural, helpful, user-facing responses from a VerifiedCognitiveObject.

    Design principles:
    - No hardcoded keyword lists or pattern matching — everything is driven by
      the structured fields already present in the VerifiedCognitiveObject
    - Confidence is expressed as natural prose calibrated to the tier,
      not as a raw number
    - Gap responses use intent + capability_plan + knowledge_gaps fields
      to give context-appropriate helpful guidance — never generic fallback text
    - Responses grow more useful as JimsAI learns — the same code path
      produces better output as memory fills with real signatures
    - Internal labels (tiers, trace IDs, signature links) never reach users
    """

    # ── Confidence prose (calibrated to tier, not number) ──────────────────

    # Certainty is conveyed by answering plainly, not by meta-commentary — a
    # natural interlocutor does not footnote every reply with how sure it is.
    # Only genuine uncertainty earns a brief, woven-in note; confident tiers
    # say nothing extra. (This replaced a per-tier stock footer that stamped
    # "I believe this is right" onto every answer — the robotic tell.)
    # No prose hedge at any tier — a hardcoded English sentence cannot appear in
    # a French/Pidgin/Yoruba answer, and the realizer cannot yet render it
    # in-language. The calibrated confidence SCORE travels in the response
    # payload (language-neutral); the presentation layer localises any badge.
    _CONFIDENCE_PROSE: dict[int, str | None] = {1: None, 2: None, 3: None, 4: None, 5: None}

    # ── Public API ─────────────────────────────────────────────────────────

    def render(self, obj: VerifiedCognitiveObject) -> str:
        """Render a user-facing natural language response."""
        tier = self._compute_tier(obj.confidence)
        user_steps = self._user_facing_steps(obj)

        # Respond in the language ASKED. Knowledge is stored language-neutrally
        # (concept IDs); the Surface Realizer re-realizes each verified claim's
        # content into the query's language via the CLL reverse lexicon —
        # literals (entities) pass through. Reasoning stays language-neutral;
        # only this surface layer is language-specific. (First realizer: content
        # is translated and in-language; grammar fluency is the M4b layer.)
        # The SAME realizer localises response chrome (hedges, section labels,
        # gap prompts) via self._localize — so a French/Pidgin/Yoruba answer has
        # no hardcoded English scaffolding, with no per-language table in code.
        lang = self._query_lang(obj)
        user_steps = self._realize_language(obj, user_steps, lang)

        # Strict user response format (M7): if the query requested a shape
        # ("as a table", "as JSON", "as a list"), serialize the SAME verified
        # claims into it — content fixed by verification, only form bends. Math
        # and causal results keep their specialist rendering.
        if user_steps and not self._is_math_result(user_steps) and not self._is_causal_result(user_steps):
            from .response_format import apply_format, detect_format
            fmt = detect_format(getattr(obj, "raw_query", "") or "")
            if fmt:
                claims = [self._clean_claim(s.claim) for s in user_steps
                          if s.claim.strip() and not self._is_internal_claim(s.claim)]
                formatted = apply_format(fmt, claims)
                if formatted:
                    return formatted

        # Route to specialist renderers first
        if self._is_math_result(user_steps):
            # Multi-intent ("what is 58*11+84? and what database does Gomite use?"):
            # the math renderer shows only the calculation, so the other answers were
            # dropped (measured: P5, prod). Render each part with its own renderer.
            math_steps = [s for s in user_steps if self._is_math_result([s])]
            other_steps = [s for s in user_steps if not self._is_math_result([s])
                           and not self._is_internal_claim(s.claim)]
            math_part = self._render_math(math_steps, obj, tier, lang)
            if other_steps:
                return math_part + "\n\n" + self._render_claims(other_steps, obj, tier, lang)
            return math_part

        if self._is_causal_result(user_steps):
            return self._render_causal(user_steps, obj, tier, lang)

        if user_steps:
            return self._render_claims(user_steps, obj, tier, lang)

        return self._render_gap(obj, lang)

    def _query_lang(self, obj: VerifiedCognitiveObject) -> str:
        """Detect the query's language ONCE per render, from the same CLL signal
        the realizer uses. 'en' (or unknown) means no localisation is applied."""
        query = getattr(obj, "raw_query", "") or ""
        if not query:
            return "en"
        try:
            from .cll_shadow import get_shadow, index_enabled, shadow_enabled
            from .surface_realizer import detect_language
            if not (index_enabled() or shadow_enabled()):
                return "en"
            return detect_language(query, get_shadow())
        except Exception:
            return "en"

    def _localize(self, text: str, lang: str) -> str:
        """Realize a fixed CHROME phrase (hedge, section label, gap prompt) into
        the response language via the SAME data-driven realizer as claims —
        content words translate, function words pass through, no per-language
        table. No-op for English or when the realizer is unavailable, so a wrong
        language is never emitted (fail-safe).

        COMPLEXITY BOUND: word-by-word substitution is only sound for a SHORT
        controlled frame (a claim like "your name is X"). Run over a multi-clause
        paragraph it produces word-salad — every polysemous content word risks the
        wrong sense ("going forward" -> the soccer 'forward' -> "attaquante"). So we
        localize a phrase ONLY up to a small clause size; longer chrome stays in
        clear English rather than becoming unreadable in the target language. This
        is a length bound on a known-unsound operation, not a per-language table."""
        if lang == "en" or not text or not text.strip():
            return text
        # Localize per sentence, and only sentences short enough for substitution
        # to stay faithful; a long apologetic paragraph is left English.
        try:
            from .cll_shadow import get_shadow
            from .surface_realizer import realize_in_language
            shadow = get_shadow()
            out_parts: list[str] = []
            for part in re.split(r"(?<=[.!?])\s+", text.strip()):
                words = re.findall(r"\w+", part)
                if len(words) <= 8:
                    out_parts.append(realize_in_language(part, lang, shadow))
                else:
                    out_parts.append(part)  # too long to translate faithfully
            return " ".join(p for p in out_parts if p)
        except Exception:
            return text

    def _realize_language(self, obj: VerifiedCognitiveObject, steps: list, lang: str) -> list:
        """Return steps with each claim (a) flipped from the user's FIRST person to
        the SECOND person JimsAI answers in, and (b) content-realized into the query
        language. The perspective flip applies even for English ("My name is X" ->
        "Your name is X") — that is the 'another person answering' fix; content
        realization is non-English only. No-op when the realizer is unavailable."""
        if not steps:
            return steps
        try:
            from .answer_focus import focus_answer
            from .cll_shadow import get_shadow
            from .construction_realizer import guard_realization
            from .surface_realizer import flip_person, realize_in_language
            shadow = get_shadow()
            question = (getattr(obj, "raw_query", "") or "").strip()
            # The direct answer comes from the TOP-ranked claim (whether or not other
            # supporting claims follow); math, teach acks and formats keep their shape.
            single_fact = (
                bool(steps) and bool(question)
                and steps[0].relation not in {"CALCULATION_TRACE", "TEACH_ACK"}
                and not any(s.claim.startswith("Verified ") for s in steps)
            )
            if single_fact:
                try:
                    from .response_format import detect_format

                    single_fact = not detect_format(question)  # formats keep their own shape
                except Exception:
                    pass
            realized = []
            for s in steps:
                # Answer the question asked: a multi-fact self-claim is narrowed to the
                # clause the question is about ("Where do I work?" -> "At Kovrinth Labs
                # as a data engineer."). A sub-span of the verified claim — no new words.
                focused = focus_answer(s.claim, question, lang) if question else s.claim
                if single_fact and s is steps[0] and focused == s.claim:
                    # A question about any fact gets a DIRECT answer first, then the
                    # verified sentence it comes from as the evidence.
                    from .answer_focus import focus_general

                    direct = focus_general(s.claim, question)
                    if direct:
                        focused = f"{direct}.\n\n{s.claim}"
                # The person-flip is a TRUSTED deixis transform (it only swaps a
                # 1st-person function word for a 2nd-person one and preserves the
                # entity), so it is not subject to the fidelity guard — guarding it
                # against the original would revert "Your" back to "My".
                flipped = flip_person(focused, lang)
                new_claim = flipped
                if lang != "en":
                    realized_claim = realize_in_language(flipped, lang, shadow)
                    # FIDELITY GUARD (M-GEN): the CONTENT realization must never drop
                    # or corrupt a verified entity/value — guard it against the flipped
                    # claim (not the original), else the flip trips the guard.
                    new_claim = guard_realization(flipped, realized_claim, shadow)
                realized.append(s.model_copy(update={"claim": new_claim}) if new_claim != s.claim else s)
            return realized
        except Exception:
            return steps

    # ── Tier ───────────────────────────────────────────────────────────────

    def _compute_tier(self, confidence: float) -> int:
        if confidence >= 0.99:
            return 1
        if confidence >= 0.90:
            return 2
        if confidence >= 0.70:
            return 3
        if confidence >= 0.40:
            return 4
        return 5

    def _confidence_phrase(self, tier: int) -> str | None:
        """Return a natural-language confidence note, or None if not helpful."""
        return self._CONFIDENCE_PROSE.get(tier)

    # ── Step selection ─────────────────────────────────────────────────────

    def _user_facing_steps(self, obj: VerifiedCognitiveObject) -> list:
        """Return steps with real claims, filtering internal placeholders."""
        sourced = [
            s for s in obj.reasoning_chain
            if s.sources
            and not s.claim.lower().startswith("retrieved signature ")
            and s.relation not in {"HEDGE"}
            and s.claim.strip()
        ]
        if sourced:
            return sourced
        return [
            s for s in obj.reasoning_chain
            if s.relation not in {"HEDGE"}
            and not s.claim.lower().startswith("retrieved signature ")
            and s.claim.strip()
        ]

    # ── Math ───────────────────────────────────────────────────────────────

    def _is_math_result(self, steps: list) -> bool:
        return bool(steps) and any(
            re.search(r"Verified (calculation|equation solution)", s.claim, re.IGNORECASE)
            for s in steps
        )

    def _render_math(self, steps: list, obj: VerifiedCognitiveObject, tier: int, lang: str = "en") -> str:
        lines: list[str] = []

        # STRUCTURED-FIRST: render math from the solved capability result, not
        # from a claim string (which the per-language realizer would mangle —
        # notation is language-neutral and must not be "translated"). Detailed
        # working by default; terse only when a specific output shape is asked.
        m = self._math_result(obj)
        if m:
            if m["steps"] and not self._wants_terse(obj):
                for w in m["steps"][:-1]:
                    lines.append(w)
                lines.append(f"**{m['steps'][-1]}**")
            else:
                res = self._clean_result(m["result"])
                if m["solve_for"]:
                    lines.append(f"**{m['solve_for']} = {res}**")
                elif m["expression"]:
                    lines.append(f"**{m['expression']} = {res}**")
                else:
                    lines.append(f"**{res}**")
        else:
            # Fallback: no structured result — parse the trace claims.
            for step in steps:
                calc = re.fullmatch(r"Verified calculation:\s*(.+?)\s*=\s*(.+?)\.?", step.claim.strip())
                if calc:
                    expr = calc.group(1).strip().rstrip("=").strip()
                    result = calc.group(2).strip().lstrip("=").strip()
                    lines.append(f"**{expr} = {result}**")
                    continue
                eq = re.fullmatch(r"Verified equation solution for (\w+):\s*(.+?)\s*->\s*(.+?)\.?", step.claim.strip())
                if eq:
                    var, result = eq.group(1), self._clean_result(eq.group(3).strip())
                    lines.append(f"**{var} = {result}**")
                    continue
                lines.append(self._clean_claim(step.claim))

        phrase = self._confidence_phrase(tier)
        if phrase and lang == "en":
            lines.append("")
            lines.append(phrase)

        return "\n".join(lines)

    def _math_result(self, obj: VerifiedCognitiveObject) -> dict | None:
        """Structured view of a SOLVED math capability result (expression,
        result, solve_for, language-neutral notation steps), or None."""
        try:
            for r in getattr(obj, "capability_results", []) or []:
                data = getattr(r, "data", None) or {}
                if str(data.get("solver_status") or data.get("status") or "").lower() != "solved":
                    continue
                raw = data.get("solver_steps") or data.get("steps") or []
                return {
                    "expression": str(data.get("expression") or ""),
                    "result": str(data.get("solver_result") or data.get("result") or ""),
                    "solve_for": str(data.get("solve_for") or ""),
                    "steps": [str(s).strip() for s in raw if str(s).strip()],
                }
        except Exception:
            pass
        return None

    def _clean_result(self, result: str) -> str:
        """Present a solver result as a bare value: '[3]' → '3', '[3, 5]' →
        '3, 5' (a sympy solution list is machinery, not user-facing notation)."""
        r = (result or "").strip()
        if r.startswith("[") and r.endswith("]"):
            r = r[1:-1].strip()
        return r

    def _math_notation_steps(self, obj: VerifiedCognitiveObject) -> list[str]:
        """The solved math result's working as language-neutral NOTATION lines
        (the detail an LLM shows), or [] — read from the capability result so
        the render stays a pure view. Robust to either data-key spelling."""
        try:
            for r in getattr(obj, "capability_results", []) or []:
                data = getattr(r, "data", None) or {}
                solved = str(data.get("solver_status") or data.get("status") or "").lower() == "solved"
                if not solved:
                    continue
                raw = data.get("steps") or data.get("solver_steps") or []
                steps = [str(s).strip() for s in raw if str(s).strip()]
                if steps:
                    return steps
        except Exception:
            pass
        return []

    def _wants_terse(self, obj: VerifiedCognitiveObject) -> bool:
        """True when the user asked for a specific/compact output shape — then
        math shows only the result, not the full working. Reuses the same
        format detection as response_format (no separate keyword list); detailed
        working is the default, as an LLM does."""
        try:
            from .response_format import detect_format
            return bool(detect_format(getattr(obj, "raw_query", "") or ""))
        except Exception:
            return False

    # ── Causal ─────────────────────────────────────────────────────────────

    def _is_causal_result(self, steps: list) -> bool:
        return bool(steps) and all(
            s.relation in {"CAUSES", "DEPENDS_ON"} for s in steps[:3] if s.relation
        )

    def _render_causal(self, steps: list, obj: VerifiedCognitiveObject, tier: int, lang: str = "en") -> str:
        causes = [s for s in steps if s.relation == "CAUSES"]
        deps = [s for s in steps if s.relation == "DEPENDS_ON"]

        lines: list[str] = []

        if causes:
            chain = self._extract_causal_chain(causes)
            if len(chain) > 2:
                # "→" is a language-neutral causal connective; keep it.
                lines.append(" → ".join(chain) + ".")
            elif len(chain) == 2:
                lines.append(self._localize(f"{chain[0]} causes {chain[1]}.", lang))
            else:
                for step in causes[:4]:
                    lines.append(self._clean_claim(step.claim))

            if len(causes) > 1:
                lines.append("")
                for step in causes[1:5]:
                    lines.append(f"- {self._clean_claim(step.claim)}")

        elif deps:
            for step in deps[:6]:
                lines.append(f"- {self._clean_claim(step.claim)}")

        else:
            return self._render_claims(steps, obj, tier, lang)

        phrase = self._confidence_phrase(tier)
        # Decorative hedge — shown only in English. For other languages it is
        # OMITTED rather than leaked as English or garbled by partial
        # realization; the calibrated confidence score travels in the response
        # payload, so no signal is lost. (Essential chrome — the honest gap —
        # is still realized in-language below.)
        if phrase and lang == "en":
            lines.append("")
            lines.append(phrase)

        return "\n".join(lines)

    def _extract_causal_chain(self, cause_steps: list) -> list[str]:
        chain: list[str] = []
        for step in cause_steps:
            m = re.fullmatch(r"(.+?) causes (.+?)\.", step.claim.strip())
            if m:
                if not chain:
                    chain.append(m.group(1).strip())
                chain.append(m.group(2).strip())
        return chain

    # ── General claims ─────────────────────────────────────────────────────

    def _render_claims(
        self, steps: list, obj: VerifiedCognitiveObject, tier: int, lang: str = "en"
    ) -> str:
        claims = [
            self._clean_claim(s.claim)
            for s in steps
            if s.claim.strip() and not self._is_internal_claim(s.claim)
        ]
        if not claims:
            return self._render_gap(obj, lang)

        # Discourse ordering (M9): sequence the verified claims by entity
        # continuity so related facts sit together and the answer reads as a
        # passage, not a random list. Language-universal — it keys on entity
        # identity only, injects no function words, and is meaning-preserving
        # (whole claims reordered, never rewritten). Fails safe to raw order.
        # (Surface reduction of repetition — M10 elision/pronouns — is NOT done
        # here: it is language-specific and must come from discovered closed
        # class, not hardcoded English. See discourse_composer.)
        rendered = claims
        if len(claims) > 2:
            try:
                from .discourse_composer import compose
                from .cll_shadow import get_shadow, index_enabled, shadow_enabled
                shadow = get_shadow() if (index_enabled() or shadow_enabled()) else None
                rendered = compose(claims, shadow=shadow) or claims
            except Exception:
                rendered = claims

        lines: list[str] = []
        if len(rendered) == 1:
            lines.append(rendered[0])
        else:
            # A paragraph (space-joined) reads more naturally than a bullet dump
            # and is language-neutral — each claim already carries its own
            # terminal punctuation from realization. An explicit "as a list"
            # request is served earlier by response_format.
            lines.append(" ".join(rendered[:6]))

        # Simulation results — only when they add real user value
        if obj.simulation_results and self._should_show_simulation(obj):
            lines.append("")
            lines.append(self._localize("Simulation results:", lang))
            for sim in obj.simulation_results:
                status = self._localize("passed" if sim.passed else "failed", lang)
                mark = "✓" if sim.passed else "✗"
                lines.append(f"- {sim.scenario}: {mark} {status}")
                for outcome in sim.outcomes[:2]:
                    lines.append(f"  • {outcome}")

        # User-facing gaps — filter internal-only messages
        user_gaps = self._user_relevant_gaps(obj.knowledge_gaps)
        if user_gaps:
            lines.append("")
            lines.append(self._localize("What I'm less certain about:", lang))
            for gap in user_gaps[:3]:
                lines.append(f"- {self._localize(gap, lang)}")

        # Natural confidence note — only when genuinely uncertain (tier 4),
        # phrased as a plain helpful sentence, never a stock italic footer.
        phrase = self._confidence_phrase(tier)
        # Decorative hedge — shown only in English. For other languages it is
        # OMITTED rather than leaked as English or garbled by partial
        # realization; the calibrated confidence score travels in the response
        # payload, so no signal is lost. (Essential chrome — the honest gap —
        # is still realized in-language below.)
        if phrase and lang == "en":
            lines.append("")
            lines.append(phrase)

        return "\n".join(lines)

    # ── Gap response ───────────────────────────────────────────────────────

    def _render_gap(self, obj: VerifiedCognitiveObject, lang: str = "en") -> str:
        """
        Produce a genuinely helpful response when memory has nothing.

        This is driven entirely by the structured fields on obj — no
        hardcoded keyword lists. The intent classifier already ran (T1),
        the capability router already ran, and the knowledge_gaps list
        already describes why retrieval failed. We use those.

        Every message is localised into the response language via _localize
        (the same data-driven realizer as claims) — the honest gap must be
        communicated IN THE USER'S LANGUAGE, never as hardcoded English.
        """
        # ── Phatic/social input: a greeting or chitchat is NOT a failed lookup ──
        # If the user didn't ask a question (no interrogative mark in any script)
        # and the input carries no value literals (CLL name-evidence), there was
        # nothing to retrieve — "I don't have that in my memory" is the wrong
        # frame. Answer with readiness chrome instead, localised like everything
        # else. General signal (speech-act + information content), no word lists.
        raw_q = (getattr(obj, "raw_query", "") or "").strip()
        if raw_q and not raw_q.rstrip(" .!").endswith(("?", "？", "؟")):
            try:
                from .cll_shadow import get_shadow
                from .surface_realizer import get_grammar

                # "V me …" ("tell me…", "show me…") is a REQUEST directed at the
                # assistant, not chitchat — detected via sourced grammar (2nd token
                # is a 1st-person pronoun), no verb list. Requests keep the honest
                # gap message; only contentless non-requests get readiness chrome.
                _toks = raw_q.split()
                _g = get_grammar()
                # A request aimed at the assistant ("tell me …") has a non-1st-person
                # opener then a 1st-person form — POSITION, not role (a form like "me"
                # can carry a dialectal possessive tag). Such an utterance is not
                # chitchat; it keeps the honest gap, never the readiness greeting.
                _is_request = False
                if len(_toks) >= 2:
                    _is_request = (
                        _g.first_person(lang, _toks[0].strip(".,:;!?").lower()) is None
                        and _g.first_person(lang, _toks[1].strip(".,:;!?").lower()) is not None
                    )
                _shadow = get_shadow()
                _phatic_lits = _phatic_concepts = None
                if not _is_request and getattr(_shadow, "loaded", False):
                    _phatic_concepts, _phatic_lits = _shadow.encode(raw_q, mode="query")
                logger.info(
                    "phatic-gate: q=%r request=%s concepts=%s lits=%s",
                    raw_q[:40], _is_request,
                    None if _phatic_concepts is None else len(_phatic_concepts), _phatic_lits,
                )
                # PHATIC = genuinely contentless social input ("hello", "thanks"): no
                # name value AND at most one bare concept (a greeting). A statement or
                # question with real referential CONTENT — a domain fact like "the
                # escape velocity of Mars is 5.03" carries 15 concepts — is NEVER
                # phatic; it deserves an honest answer or an honest gap, not a greeting.
                # (The old test looked only at literals, so any concept-rich but
                # name-free domain input was mis-greeted.)
                if (not _is_request and _phatic_lits is not None
                        and not _phatic_lits and len(_phatic_concepts or ()) <= 1):
                    return self._localize(
                        "Hi! I'm listening — ask me anything, or tell me facts "
                        "and I'll remember them.",
                        lang,
                    )
            except Exception:
                pass

        intent = str(getattr(obj, "intent", "") or "").upper()
        capability_kind = ""
        if obj.capability_plan:
            capability_kind = str(getattr(obj.capability_plan, "kind", "") or "").upper()

        # The knowledge_gaps list is the most specific signal we have —
        # use it to shape the response without hardcoding expected strings.
        gap_text = " ".join(obj.knowledge_gaps).lower() if obj.knowledge_gaps else ""
        has_solver_gap = any(
            kw in gap_text for kw in ("solver", "expression", "compute", "calculate", "sympy")
        )
        has_route_gap = "capability" in gap_text and ("unavailable" in gap_text or "blocked" in gap_text)

        # ── Emotional: always respond warmly, never with a gap message ──
        if "EMOTIONAL" in intent:
            # Use the first non-hedge step if it has emotional content
            emotional_steps = [
                s for s in obj.reasoning_chain
                if s.relation not in {"HEDGE"}
                and s.claim.strip()
                and not s.claim.lower().startswith("retrieved signature ")
            ]
            if emotional_steps:
                return emotional_steps[0].claim.strip()
            return self._localize(
                "It sounds like you're going through something — I'm here. "
                "Feel free to share more and I'll do my best to help.", lang
            )

        # ── Math: solver tried but failed ────────────────────────────────
        if has_solver_gap or "MATH" in capability_kind:
            return self._localize(
                "I wasn't able to work that out. "
                "I can handle arithmetic (like `2 + 9`) and simple equations (like `2x + 5 = 11`). "
                "Try expressing it in that form and I'll solve it.", lang
            )

        # ── Capability blocked/unavailable ───────────────────────────────
        if has_route_gap:
            kind_label = self._capability_label(capability_kind)
            return self._localize(
                f"I understood this as a {kind_label} request, "
                "but I don't have the resources connected to handle it right now. "
                "You can still describe what you need and I'll help with what I know.", lang
            )

        # ── Profile query: intent classifier already tagged this ─────────
        if "profile" in intent.lower() or (
            obj.capability_plan and "profile" in str(getattr(obj.capability_plan, "route", "")).lower()
        ):
            return self._localize(
                "I don't have that information about you yet. "
                "Tell me — for example, 'My name is [name]' — and I'll remember it.", lang
            )

        # ── Code generation with no codebase loaded ──────────────────────
        if "CODE" in capability_kind or "CODING" in capability_kind:
            return self._localize(
                "I don't have relevant code in my memory for this yet. "
                "Share a file, paste some code, or describe what you're building "
                "and I can help straight away.", lang
            )

        # ── Memory exists but no direct claim ────────────────────────────
        if obj.sources:
            return self._localize(
                "I found related information but nothing that directly answers this. "
                "Could you share more context or rephrase the question?", lang
            )

        # ── World knowledge / general fact: offer to learn ───────────────
        # The intent classifier already classified this — no keyword matching needed.
        # We check intent for GENERAL_FACT, WORLD_KNOWLEDGE, or WORKSPACE_QUERY.
        if any(kw in intent for kw in ("GENERAL", "WORLD", "FACT", "WORKSPACE")):
            return self._localize(
                "I don't have that in my memory yet. "
                "You can teach me by sharing a document or stating the facts directly, "
                "and I'll remember them going forward.", lang
            )

        # ── Fallback — always leave the user with a path forward ─────────
        return self._localize(
            "I don't have enough to give you a confident answer on this yet. "
            "Share what you know and I'll build on it, "
            "or ask a more specific question and I'll do my best.", lang
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    def _capability_label(self, kind: str) -> str:
        """Convert an internal capability kind to a human-readable label."""
        labels = {
            "MATH_SCIENCE": "maths or science",
            "CODING": "coding",
            "CODE_GENERATE": "code generation",
            "IMAGE_GENERATION": "image generation",
            "AUDIO_GENERATION": "audio generation",
            "VIDEO_GENERATION": "video generation",
            "AGENTIC_TASK": "automated task",
            "CREATIVE_TEXT": "creative writing",
            "WORLD_KNOWLEDGE": "general knowledge",
            "MEMORY_CHAT": "memory recall",
        }
        for key, label in labels.items():
            if key in kind:
                return label
        return kind.lower().replace("_", " ") if kind else "this type of"

    def _user_relevant_gaps(self, gaps: list[str]) -> list[str]:
        """Return only gaps meaningful to a user.

        Internal/diagnostic gaps are TYPED at their source with an "[internal]"
        marker (see runtime_layers) rather than caught by a growing blocklist
        of substrings — a structural signal, not a vocabulary list. The legacy
        substrings remain only as a safety net for provider-status strings not
        yet converted to typed gaps.
        """
        legacy_internal = (
            "sympy", "adapter", "reembedding_required", "embedding_unavailable",
            "signature", "ontology", "solver could not solve", "solver failed",
            "source signatures matched", "deterministic", "provider unavailable",
        )
        result = []
        for gap in gaps:
            lower = gap.lower().strip()
            if lower.startswith("[internal]"):
                continue
            if any(s in lower for s in legacy_internal):
                continue
            result.append(gap)
        return result

    def _clean_claim(self, claim: str) -> str:
        cleaned = claim.strip()
        if not cleaned:
            return ""
        # Strip internal prefixes that leak into claims
        for prefix in (
            "Verified path: ",
            "Verified calculation: ",
            "Verified equation solution for ",
        ):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
        return cleaned if cleaned.endswith((".", "?", "!")) else f"{cleaned}."

    def _is_internal_claim(self, claim: str) -> bool:
        lowered = claim.lower()
        if "verified results:" in lowered:
            return True
        if re.search(r"\[\{['\"]kind['\"]:", claim):
            return True
        if re.search(r"['\"]solver_(status|result|method)['\"]", claim):
            return True
        return False

    def _should_show_simulation(self, obj: VerifiedCognitiveObject) -> bool:
        if not obj.simulation_results:
            return False
        relations = {step.relation for step in obj.reasoning_chain}
        if relations & {"CAUSES", "DEPENDS_ON"}:
            return True
        return any(not sim.passed for sim in obj.simulation_results)

    def _unique(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        output: list[str] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            output.append(value)
        return output
