"""lexicon_snapshot.py — one compiled, shared view of the CLL lexicon.

The concept index (cll_shadow) and the surface realizer each used to parse the full
`lexicon.jsonl` (82 MB, ~350k rows, provenance and all) on their own: ~80 s of cold
start, longer than the Lambda timeout, so the first query after a cold start could
not finish. Both only need a few lookup tables derived from it, so those tables are
compiled ONCE into a compact snapshot (~20 MB of plain JSON, data-only — no pickle,
so a tampered bucket can never execute code) and shared in-process.

The snapshot is keyed to the exact source it was compiled from (the R2 ETags of
`lexicon.jsonl` + `common_words.jsonl`, or a content hash when offline), and is
itself an R2 artifact — so local development and the deployed runtime load the SAME
bytes, and a re-seeded lexicon automatically gets a new snapshot instead of a stale
one. Lookup order: in-process → local cache → R2 → compile from the jsonl sources.
Compiling publishes the snapshot back to R2 only when JIMS_LEXICON_SNAPSHOT_PUBLISH
is set (the build script / deploy does this), never on a live request path.

Any failure returns None and the callers fall back to their original parsers — the
snapshot is a cache, never a new source of truth.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import threading
import unicodedata
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SNAPSHOT_FORMAT = 3  # 2: + surface forms per single-word key; 3: + learned ordinary_keys

_lock = threading.Lock()
_snapshot: dict[str, Any] | None = None
_attempted = False


def _repo_data() -> Path:
    return Path(__file__).resolve().parents[2] / "experiments" / "concept_model" / "data"


def _prefix() -> str:
    return os.getenv("JIMS_LEXICON_R2_PREFIX", "concept-model")


def _file_digest(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint() -> str | None:
    """Version of the SOURCE pair. R2 ETags when reachable (a HEAD each, no
    download), else a content hash of the local seed files."""
    from .cloud_artifact import remote_etag

    prefix = _prefix()
    lex_tag = remote_etag(f"{prefix}/lexicon.jsonl")
    common_tag = remote_etag(f"{prefix}/common_words.jsonl")
    learned_tag = remote_etag(f"{prefix}/learned_common.jsonl")
    if lex_tag:
        basis = f"r2:{lex_tag}:{common_tag or '-'}:{learned_tag or '-'}"
    else:
        lex = _repo_data() / "lexicon.jsonl"
        if not lex.exists():
            return None
        common = _repo_data() / "common_words.jsonl"
        learned = _repo_data() / "learned_common.jsonl"
        basis = (f"local:{_file_digest(lex)}:{_file_digest(common) if common.exists() else '-'}"
                 f":{_file_digest(learned) if learned.exists() else '-'}")
    return hashlib.blake2b(f"{SNAPSHOT_FORMAT}|{basis}".encode(), digest_size=10).hexdigest()


def _snapshot_key(fp: str) -> str:
    return f"{_prefix()}/compiled/lexicon-snapshot-{fp}.json.gz"


def compile_snapshot(lexicon_path: Path, common_path: Path | None, learned_path: Path | None = None) -> dict[str, Any]:
    """One pass over the sources, producing exactly the tables both consumers
    built before (same key functions, same first-seen ordering)."""
    from .cll_shadow import surface_key
    from .surface_realizer import _surface_key

    surfaces: dict[str, list[str]] = {}
    forms: dict[str, list[list[str]]] = {}  # single-word key -> [[original surface, concept], ...]
    by_concept: dict[str, dict[str, list[str]]] = {}
    langs: dict[str, set[str]] = {}
    with lexicon_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            surface, concept, lang = row["surface"], row["concept"], row["lang"]
            key = surface_key(surface)
            if key:
                concepts = surfaces.setdefault(key, [])
                if concept not in concepts:
                    concepts.append(concept)
                if " " not in key:
                    pair = [unicodedata.normalize("NFC", surface), concept]
                    seen_forms = forms.setdefault(key, [])
                    if pair not in seen_forms:
                        seen_forms.append(pair)
            lang_forms = by_concept.setdefault(concept, {}).setdefault(lang, [])
            if surface not in lang_forms:
                lang_forms.append(surface)
            rkey = _surface_key(surface)
            if rkey and " " not in rkey:
                langs.setdefault(rkey, set()).add(lang)

    common_keys: set[str] = set()
    if common_path is not None and common_path.exists():
        with common_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                try:
                    k = surface_key(row["surface"])
                except Exception:
                    k = ""
                if k:
                    common_keys.add(k)
                lang = row.get("lang")
                rkey = _surface_key(row.get("surface", ""))
                if lang and rkey and " " not in rkey:
                    langs.setdefault(rkey, set()).add(lang)

    # Ordinary vocabulary LEARNED from how words are written (learn_common_from_casing.py):
    # answers "is this word a NAME?" for the entity gate only. Kept separate from
    # common_keys on purpose — rare-but-ordinary words ("trustees", "chairman") still
    # matter as distinctive RANKING signals (measured: folding them into common_keys
    # lost 16 SQuAD answers for 4 gained). It does not vote on language either.
    ordinary_keys: set[str] = set()
    if learned_path is not None and learned_path.exists():
        with learned_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    k = surface_key(json.loads(line)["surface"])
                except Exception:
                    k = ""
                if k:
                    ordinary_keys.add(k)

    return {
        "format": SNAPSHOT_FORMAT,
        "surfaces": surfaces,
        "forms": forms,
        "common_keys": sorted(common_keys),
        "ordinary_keys": sorted(ordinary_keys),
        "by_concept": by_concept,
        "langs_of_surface": {k: sorted(v) for k, v in langs.items()},
    }


def _read(path: Path) -> dict[str, Any] | None:
    try:
        with gzip.open(path, "rb") as fh:
            data = json.loads(fh.read())
        return data if data.get("format") == SNAPSHOT_FORMAT else None
    except Exception as e:
        logger.warning("lexicon_snapshot: unreadable snapshot %s (%s)", path, e)
        return None


def _write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    os.replace(tmp, path)


def build_and_cache(publish: bool | None = None) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    """Compile from the jsonl sources, cache locally, optionally publish to R2.
    Returns (snapshot, local path, R2 key)."""
    from .cloud_artifact import artifact_path, cache_dir, upload_artifact

    fp = _fingerprint()
    if fp is None:
        return None, None, None
    prefix, data_dir = _prefix(), _repo_data()
    lex = artifact_path(f"{prefix}/lexicon.jsonl", local_fallback=data_dir / "lexicon.jsonl")
    if lex is None or not lex.exists():
        return None, None, None
    common = artifact_path(f"{prefix}/common_words.jsonl", local_fallback=data_dir / "common_words.jsonl")
    learned = artifact_path(f"{prefix}/learned_common.jsonl", local_fallback=data_dir / "learned_common.jsonl")
    data = compile_snapshot(lex, common, learned)
    key = _snapshot_key(fp)
    local = cache_dir() / key.replace("/", "__")
    _write(local, data)
    if publish is None:
        publish = os.getenv("JIMS_LEXICON_SNAPSHOT_PUBLISH", "").strip().lower() in {"1", "true", "yes", "on"}
    if publish:
        upload_artifact(key, local)
    return data, local, key


def get_snapshot() -> dict[str, Any] | None:
    """The shared compiled lexicon, or None (callers then parse the sources)."""
    global _snapshot, _attempted
    if _snapshot is not None or _attempted:
        return _snapshot
    with _lock:
        if _snapshot is not None or _attempted:
            return _snapshot
        _attempted = True
        if os.getenv("JIMS_LEXICON_SNAPSHOT", "on").strip().lower() in {"0", "off", "false", "no"}:
            return None
        try:
            from .cloud_artifact import artifact_path, cache_dir

            fp = _fingerprint()
            if fp is None:
                return None
            key = _snapshot_key(fp)
            local = cache_dir() / key.replace("/", "__")
            data = _read(local) if local.exists() else None
            if data is None:
                fetched = artifact_path(key)
                data = _read(fetched) if fetched is not None else None
            if data is None:
                data, _, _ = build_and_cache()
            if data is not None:
                logger.info("lexicon_snapshot: ready (%s, %d surface keys)", key, len(data["surfaces"]))
            _snapshot = data
        except Exception as e:
            logger.warning("lexicon_snapshot: unavailable (%s); consumers parse sources", e)
            _snapshot = None
        return _snapshot


if __name__ == "__main__":
    # Compile from the current R2 sources and publish, so cold starts (local and
    # deployed) fetch the compact snapshot instead of parsing the raw lexicon.
    # Run: python -m prototype.jimsai.lexicon_snapshot   (deploy runs this first)
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    snap, local_path, r2_key = build_and_cache(publish=True)
    if snap is None:
        sys.exit("lexicon_snapshot: could not compile (no lexicon source reachable)")
    print(f"compiled {len(snap['surfaces'])} surface keys -> {local_path} (r2: {r2_key})")
