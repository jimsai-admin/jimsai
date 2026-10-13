"""real_qa.py — question/paragraph test sets, from idealized to real-world messy.

  squad   SQuAD v2 validation: annotators wrote the questions WHILE READING the paragraph
          (high word overlap with the answer text) - the easier, more idealized setting
  nq      Natural Questions (via MRQA): REAL Google search queries ("how many episodes are in
          chicago fire season 4"), written without seeing the passage; Wikipedia evidence
  trivia  TriviaQA-web (via MRQA): trivia questions with evidence from MESSY WEB PAGES

Every set returns the same shape: [(paragraph, {"question": q, "answers": {"text": [...]}})],
one question per distinct paragraph, sampled with a fixed seed. Licences: SQuAD CC-BY-SA-4.0,
Natural Questions CC-BY-SA-3.0, TriviaQA Apache-2.0 (MRQA redistribution).
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SQUAD = ROOT / "benchmarks" / "data" / "squad_v2_validation.parquet"
MRQA = HERE / "data" / "mrqa" / "real_queries.parquet"
SUBSET = {"nq": "NaturalQuestionsShort", "trivia": "TriviaQA-web"}


def clean(text: str) -> str:
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)          # MRQA keeps HTML markers like <P>, <Table>
    text = re.sub(r"\[DOC\]|\[TLE\]|\[PAR\]|\[SEP\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def by_paragraph(data: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    if data == "squad":
        for r in pq.read_table(SQUAD).to_pylist():
            if r["answers"]["text"]:
                groups.setdefault(r["context"], []).append(r)
        return groups
    for r in pq.read_table(MRQA).to_pylist():
        if r["subset"] != SUBSET[data] or not r["answers"]:
            continue
        ctx = clean(r["context"])
        if len(ctx.split()) < 20:
            continue
        groups.setdefault(ctx, []).append({"question": r["question"].strip(), "answers": {"text": list(r["answers"])}})
    return groups


def load(data: str = "squad", n: int = 100, seed: int = 7, exclude: set[str] | None = None) -> list[tuple[str, dict]]:
    """n (paragraph, question) pairs; for squad this reproduces the earlier tests exactly."""
    groups = by_paragraph(data)
    rng = random.Random(seed)
    keys = [k for k in sorted(groups) if not exclude or k not in exclude]
    chosen = rng.sample(keys, min(n, len(keys)))
    return [(c, rng.choice(groups[c])) for c in chosen]


CHUNK = 200                                                  # words per stored memory chunk


def chunks(text: str, size: int = CHUNK) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, len(w), size)] or [text]


def load_chunked(data: str, n: int = 100, seed: int = 7, exclude: set[str] | None = None):
    """Real documents are long: store each as ~200-word chunks (all of them go into memory) and
    use the chunk that contains the answer as the 'true' memory. Returns (items, other_chunks)."""
    groups = by_paragraph(data)
    rng = random.Random(seed)
    keys = [k for k in sorted(groups) if not exclude or k not in exclude]
    rng.shuffle(keys)
    items, others = [], []
    for doc in keys:
        if len(items) == n:
            break
        row = rng.choice(groups[doc])
        parts = chunks(doc)
        if exclude and any(ch in exclude for ch in parts):      # never reuse a test document, even by chunk
            continue
        hit = next((i for i, c in enumerate(parts) for a in row["answers"]["text"] if a.lower() in c.lower()), None)
        if hit is None:
            continue                                         # answer split across a chunk edge: skip, logged by count
        items.append((parts[hit], row))
        others += [c for i, c in enumerate(parts) if i != hit]
    return items, others
