"""fetch_grammar.py — source person-deixis paradigms from Wiktionary.

Why this exists: the CLL concept lexicon is noun-only (QRank). It has no
representation of grammatical PERSON, so the Surface Realizer can translate content
nouns ("name" -> "nom"/"Orúkọ") but cannot flip a recalled SELF-fact from the user's
first person ("my name is X") into the second person JimsAI must answer in ("your
name is X"). That closed-class grammar is documented explicitly on Wiktionary
(CC-BY-SA), including low-resource languages (Yoruba: mi = 1st-person possessive,
rẹ = 2nd-person). We fetch the 1st/2nd-person possessives + personal pronouns per
language and publish grammar.jsonl to R2 — DATA, not a code-baked table. The
realizer's flip mechanism then generalises to any language whose paradigm is present
(bounded by coverage, exactly like the lexicon).

Schema (grammar.jsonl):  {lang, role, person, number, surface, source, license, ...}
  role   = "possessive" | "pronoun" | "determiner"
  person = 1 | 2 (speaker/addressee deixis) | 3 (other personal pronouns) | null (determiners)
  number = "s" | "p" | ""

The person-3 pronouns and determiners complete the CLOSED CLASS that can open a
noun phrase. Speech-act detection needs it: a statement opens with its subject
("they build pumps", "the pumps cost $40"), a request opens with its verb
("explain recursion"), and only the closed class tells the two apart without a
hand-written word list. Readers that only want person deixis filter person in (1, 2).

Usage:  python fetch_grammar.py [lang ...]      # default: en fr yo sw zh es
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

WIK = "https://en.wiktionary.org/w/api.php"
UA = "JimsAI-CLL-research/0.1 (jimstechinnovations@gmail.com)"
LICENSE = "CC-BY-SA-4.0 (Wiktionary)"

# Language code -> the English name Wiktionary uses in category/section headers.
LANG_NAME = {
    "en": "English", "fr": "French", "yo": "Yoruba", "sw": "Swahili",
    "zh": "Chinese", "es": "Spanish", "de": "German", "pt": "Portuguese",
    "pcm": "Nigerian Pidgin",
}
# Wiktionary category suffixes that hold the person-deictic closed-class words,
# SPECIFIC first then BROAD. Well-resourced languages have the tight categories
# ("possessive determiners", ~dozens of members); low-resource ones (yo, sw) only
# populate the broad "determiners"/"pronouns" (hundreds–thousands). We try specific
# categories first and only fall back to a broad one when the specific yield is thin
# — so we never scan ~1000 English "pronouns" members to (re)discover the 20 personal
# ones. person_number() still filters every member to 1st/2nd person, so breadth only
# ever costs time, never correctness.
ROLE_CATS = {
    "possessive": {
        "specific": ["possessive determiners", "possessive adjectives", "possessive pronouns"],
        "broad": ["determiners"],
    },
    "pronoun": {
        "specific": ["personal pronouns"],
        "broad": ["pronouns"],
    },
}
DETERMINER_CATS = ["articles", "determiners"]
INTERROGATIVE_CATS = ["interrogative pronouns", "interrogative adverbs", "interrogative determiners"]
# English interrogatives, harvested from English Wiktionary's own interrogative categories
# at fetch time (never typed here). They are the gloss anchor for languages whose
# Wiktionary has no interrogative category (Nigerian Pidgin "wetin" is glossed "what"),
# exactly as GLOSS_P1/GLOSS_P2 anchor grammatical person.
GLOSS_INTERROGATIVE: set[str] = set()
# If the specific categories yield at least this many members, skip the broad
# fallback — the language is well-resourced enough not to need the expensive scan.
SPECIFIC_ENOUGH = 3


def _get(params: dict) -> dict:
    url = WIK + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=40).read())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def category_members(lang_name: str, cat_suffix: str) -> set[str]:
    members: set[str] = set()
    cont = None
    while True:
        params = {
            "action": "query", "list": "categorymembers",
            "cmtitle": f"Category:{lang_name} {cat_suffix}",
            "cmlimit": "500", "cmtype": "page",
        }
        if cont:
            params["cmcontinue"] = cont
        d = _get(params)
        for m in d.get("query", {}).get("categorymembers", []):
            title = m.get("title", "")
            if ":" not in title:  # skip namespaced entries
                members.add(title)
        cont = d.get("continue", {}).get("cmcontinue")
        if not cont:
            break
    return members


# The English metalanguage of person. en.Wiktionary DEFINES every language's
# closed-class deixis by naming its English equivalent in the gloss ("mon" -> "my",
# "rẹ" -> "your"). Those English person words are the single Rosetta anchor the
# sourcing needs: one grammatical set, applied uniformly to EVERY language — not a
# per-language table, and nothing that lives in the runtime (which stays list-free
# and reads only the harvested grammar.jsonl). Without this, the highest-frequency
# forms — the ones whose own pages carry no "first-person" tag — are silently lost.
GLOSS_P1 = {"i", "me", "my", "mine", "we", "us", "our", "ours", "myself", "ourselves"}
GLOSS_P2 = {"you", "your", "yours", "yourself", "yourselves", "thou", "thee",
            "thy", "thine", "ye"}
_GLOSS_WORD = re.compile(r"[a-z]+")


def _gloss_person(defs: str) -> tuple[bool, bool]:
    """(has1, has2) from the English person words that appear in a gloss. Only the
    leading glosses matter (usage notes further down mention other persons), so we
    read the first few definition lines and test their word set against the anchor."""
    words = set(_GLOSS_WORD.findall(defs))
    return bool(words & GLOSS_P1), bool(words & GLOSS_P2)


def person_number(word: str, lang_name: str) -> tuple[int | None, str, bool, bool]:
    """Return (person, number, is_possessive) for `word` in its `lang_name` section —
    parsed from Wiktionary, never guessed. Uses explicit person tags AND English-gloss
    deixis (the gloss NAMES the English person word: "my"/"the speaker" -> 1st,
    "your"/"belonging to you" -> 2nd), because en.Wiktionary documents person in the
    GLOSS, not always as a tag. Pages are multi-language, so the section MUST be
    isolated first (e.g. "mon" is an English noun and a French possessive). Ambiguous
    (both persons) -> (None, ...)."""
    d = _get({"action": "parse", "page": word, "prop": "wikitext"})
    wt = d.get("parse", {}).get("wikitext", "")
    # Isolate the target language's own == section == (stop at the next L2 header).
    m = re.search(r"^==\s*" + re.escape(lang_name) + r"\s*==\s*$(.*?)(?=^==[^=]|\Z)", wt, re.S | re.M)
    if not m:
        return None, "", False, False
    sec = m.group(1)
    low = sec.lower()
    # Restrict to the CLOSED-CLASS POS subsections (Pronoun / Determiner /
    # Possessive* / Adjective). Function-word pages are deeply polysemous — "I" is
    # also a letter and a Roman numeral, "mon" is also an English noun — and reading
    # def lines across every POS leaks unrelated person cues (this is what made the
    # gloss decode mark "my"/"your" ambiguous). The person of a determiner lives in
    # the determiner sense, so we read only those senses' glosses.
    pos_defs: list[str] = []
    pos_text = ""  # raw body of the closed-class POS subsections (for explicit tags)
    for pm in re.finditer(r"^={3,}\s*([^=]+?)\s*={3,}\s*$(.*?)(?=^={3,}[^=]|\Z)", sec, re.S | re.M):
        header = pm.group(1).lower()
        if any(k in header for k in ("pronoun", "determiner", "possessive", "adjective")):
            pos_text += pm.group(2).lower()
            pos_defs += re.findall(r"^#(?![:*#])\s*(.+)$", pm.group(2), re.M)
    if not pos_defs:  # no closed-class POS found — fall back to the leading defs
        pos_defs = re.findall(r"^#(?![:*#])\s*(.+)$", sec, re.M)[:4]
        pos_text = low
    defs_raw = " ".join(pos_defs[:6]).lower()
    defs = re.sub(r"\{\{[^}]*\}\}", " ", defs_raw)          # drop {{templates}}
    defs = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", defs)  # [[a|b]] -> b
    defs = re.sub(r"[''\"]+", " ", defs)
    # PRECEDENCE: an explicit person tag in the closed-class POS text is authoritative
    # ("me" = "the first-person singular, as the object"); the gloss-word heuristic is
    # only the fallback for entries with no tag (it can misfire on an obsolete/rare
    # sense — "me" also has an archaic indefinite sense glossed "you; they; someone").
    exp1 = "first-person" in pos_text or "first person" in pos_text
    exp2 = "second-person" in pos_text or "second person" in pos_text
    # A THIRD-person tag on the definition lines themselves is just as authoritative:
    # it says the form is NOT speaker/addressee deixis. Without this the gloss fallback
    # below misfires on negated mentions — "they" is glossed "someone, excluding the
    # speaker", and the bare "the speaker" match made it a 1st-person pronoun (so every
    # "they …" sentence read as a self-assertion and was flipped to "you" on recall).
    exp3 = "third-person" in defs_raw or "third person" in defs_raw
    if exp1 or exp2:
        has1, has2 = exp1, exp2
    elif exp3:
        has1 = has2 = False
    else:
        g1, g2 = _gloss_person(defs)
        has1 = g1 or "the speaker" in defs or bool(re.search(r"\b(to|of|belonging to) me\b", defs))
        has2 = g2 or bool(re.search(r"\b(to|of|belonging to) you\b", defs))
    person = 1 if (has1 and not has2) else 2 if (has2 and not has1) else None
    has_s = "singular" in pos_text or "(one owner)" in defs or "one owner" in defs
    has_p = "plural" in pos_text or "more owners" in defs
    number = "s" if (has_s and not has_p) else "p" if (has_p and not has_s) else ""
    is_possessive = "possessive" in pos_text
    # Interrogative: an explicit "interrogative" label on the definition lines, or a
    # gloss that OPENS with an English interrogative (the sourced anchor) — but not a
    # relative ("wey" = "which, that" introducing a clause is not a question word).
    first_gloss = (re.findall(r"[a-z]+", defs) or [""])[0]
    is_interrogative = ("interrogative" in defs_raw) or (
        first_gloss in GLOSS_INTERROGATIVE and "relative" not in defs_raw
    )
    return person, number, is_possessive, is_interrogative


def main(argv: list[str]) -> int:
    langs = argv or ["en", "fr", "yo", "sw", "zh", "es"]
    data = Path(__file__).parent / "data"
    data.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    rows: list[dict] = []
    for cat in INTERROGATIVE_CATS:
        try:
            GLOSS_INTERROGATIVE.update(w.lower() for w in category_members("English", cat) if " " not in w)
        except Exception as exc:
            print(f"  en anchor/{cat}: {exc}")
    print(f"  interrogative gloss anchor: {len(GLOSS_INTERROGATIVE)} English forms")
    seen: set[tuple] = set()
    for lang in langs:
        name = LANG_NAME.get(lang)
        if not name:
            print(f"  {lang}: no Wiktionary language name mapped — skipped")
            continue
        for role, cats in ROLE_CATS.items():
            words: set[str] = set()
            for cat in cats["specific"]:
                try:
                    words |= category_members(name, cat)
                except Exception as exc:
                    print(f"  {lang}/{cat}: {exc}")
            # Broad fallback only when the specific categories came up thin — this
            # is what keeps well-resourced languages from scanning ~1000 members.
            if len(words) < SPECIFIC_ENOUGH:
                for cat in cats["broad"]:
                    try:
                        words |= category_members(name, cat)
                    except Exception as exc:
                        print(f"  {lang}/{cat}: {exc}")
            kept = 0
            for w in sorted(words):
                try:
                    person, number, is_poss, is_q = person_number(w, name)
                except Exception:
                    person, number, is_poss, is_q = None, "", False, False
                time.sleep(0.05)
                # The broad "determiners" category sweeps in non-possessive words
                # ("you" as a determiner); a possessive-role form must actually be
                # DOCUMENTED possessive in its own entry — else "your" loses to "you".
                if role == "possessive" and not is_poss:
                    continue
                if is_q and " " not in w:
                    qkey = (lang, "interrogative", None, "", w)
                    if qkey not in seen:
                        seen.add(qkey)
                        rows.append({
                            "lang": lang, "role": "interrogative", "person": None, "number": "",
                            "surface": w, "source": "wiktionary", "license": LICENSE,
                            "retrieved_at": now,
                        })
                # Other personal pronouns ("they", "he", "il") are kept as person 3:
                # not deixis, but closed-class subjects (see schema note above).
                if role == "pronoun" and person not in (1, 2) and " " not in w:
                    person = 3
                if person in (1, 2, 3):
                    key = (lang, role, person, number, w)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({
                        "lang": lang, "role": role, "person": person, "number": number,
                        "surface": w, "source": "wiktionary", "license": LICENSE,
                        "retrieved_at": now,
                    })
                    kept += 1
            print(f"  {lang}/{role}: {kept} person-marked forms")
        # Determiners/articles: category membership IS the documentation (no per-page
        # person parse needed). Single words only — "a few"/"all the" are phrases.
        kept = 0
        for cat in DETERMINER_CATS:
            try:
                members = category_members(name, cat)
            except Exception as exc:
                print(f"  {lang}/{cat}: {exc}")
                continue
            for w in sorted(members):
                if " " in w:
                    continue
                key = (lang, "determiner", None, "", w)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "lang": lang, "role": "determiner", "person": None, "number": "",
                    "surface": w, "source": "wiktionary", "license": LICENSE,
                    "retrieved_at": now,
                })
                kept += 1
        print(f"  {lang}/determiner: {kept} forms")
        kept = 0
        for cat in INTERROGATIVE_CATS:
            try:
                members = category_members(name, cat)
            except Exception as exc:
                print(f"  {lang}/{cat}: {exc}")
                continue
            for w in sorted(members):
                key = (lang, "interrogative", None, "", w)
                if " " in w or key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "lang": lang, "role": "interrogative", "person": None, "number": "",
                    "surface": w, "source": "wiktionary", "license": LICENSE,
                    "retrieved_at": now,
                })
                kept += 1
        print(f"  {lang}/interrogative (category): {kept} forms")

    out = data / "grammar.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = data / "manifest.json"
    m = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    m.setdefault("grammar", []).append({"retrieved_at": now, "langs": langs, "rows": len(rows), "source": "wiktionary"})
    manifest.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {len(rows)} grammar rows -> {out}")

    # Publish to R2 (single source of truth for local + deploy) — same path as the lexicon.
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from seed_lexicon import publish_artifacts

        publish_artifacts(["grammar.jsonl"])
    except Exception as exc:
        print(f"note: R2 publish skipped ({exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
