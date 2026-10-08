"""naijarc_eval.py — native Yoruba reading comprehension (NaijaRC), the "no code change" test.

Data: NaijaRC Yoruba (Davlan/NaijaRC, CC-BY-NC-4.0 — research evaluation only): native
Yoruba passages, exam-style questions (often cloze: "[MASK] ni Mọ̀gájì"), four options.

  random    25% (four options)
  lexical   no JimsAI: pick the option most present in the story sentence that shares the
            most words with the question (the classic sliding-window baseline)
  jimsai    ingest the story, ask the question, pick the option best supported by
            JimsAI's direct answer (weight 2) and its evidence (weight 1)

The claim under test: JimsAI improves on a language from DATA alone. Run once with answer
types learned from SQuAD only, then re-learn with the 50 Yoruba training items added
(learn_answer_types.py --extra) and run again — no code change between the two runs.

Run (repo root): .venv/Scripts/python.exe experiments/qa/naijarc_eval.py --label squad_only
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"

for _k in ["SUPABASE_URL", "NEXT_PUBLIC_SUPABASE_URL", "SUPABASE_SERVICE_KEY", "NEO4J_URI", "NEO4J_PASSWORD",
           "REDIS_URL", "REDIS_PUBLIC_ENDPOINT", "REDIS_API", "REDIS_PASSWORD", "CF_R2_ACCESS_KEY", "CF_R2_SECRET_KEY"]:
    os.environ[_k] = ""  # fully local: learned data is read from the repo files, nothing written to prod
os.environ.update({"REDIS_ENABLED": "false", "JIMS_ENABLE_NEO4J": "false", "JIMS_ENABLE_VECTORIZE": "false",
                   "JIMS_STRICT_PROVIDER_STARTUP": "false",
                   "JIMS_ARTIFACT_CACHE": str(Path(tempfile.gettempdir()) / "jims-naijarc-cache")})
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_W = re.compile(r"[\ẁ-ͯ]+")


def _words(text: str) -> list[str]:
    import unicodedata

    return _W.findall(unicodedata.normalize("NFC", text or "").lower())


def _best_option(options: dict[str, str], primary: str, secondary: str) -> str | None:
    p, s = set(_words(primary)), set(_words(secondary))
    scored = {}
    for letter, text in options.items():
        ow = set(_words(text))
        if not ow:
            continue
        scored[letter] = (2 * len(ow & p) + len(ow & s)) / len(ow)
    if not scored:
        return None
    best = max(scored.values())
    winners = [k for k, v in scored.items() if v == best]
    return winners[0] if best > 0 and len(winners) == 1 else None


def lexical_choice(story: str, question: str, options: dict[str, str]) -> str | None:
    sentences = re.split(r"(?<=[.!?])\s+", story)
    qw = set(_words(question))
    best = max(sentences, key=lambda s: len(set(_words(s)) & qw)) if sentences else ""
    return _best_option(options, best, story)


async def run(label: str) -> dict:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    import logging

    logging.disable(logging.WARNING)
    from prototype.jimsai.models import Modality, PipelineRequest, TrainingIngestRequest
    from prototype.jimsai.pipeline import JimsAIPipeline

    rows = list(csv.DictReader((DATA / "yor_test.csv").open(encoding="utf-8")))
    P = JimsAIPipeline()
    spaces: dict[str, tuple[str, str]] = {}
    lex_ok = jim_ok = jim_abstain = 0
    t0 = time.perf_counter()
    for row in rows:
        options = {k: row[f"options_{k}"] for k in "ABCD"}
        gold = row["Answer"].strip()
        question = row["question"].replace("[MASK]", " ").strip()
        if not question.rstrip().endswith("?"):
            question = question.rstrip(" .") + "?"
        lex_ok += lexical_choice(row["story"], question, options) == gold
        sid = row["story_id"] + "|" + row["year"]
        if sid not in spaces:
            spaces[sid] = ("rc-" + uuid.uuid4().hex[:6], "rcws-" + uuid.uuid4().hex[:6])
            await P.ingest_training(TrainingIngestRequest(
                user_id=spaces[sid][0], workspace_id=spaces[sid][1], content=row["story"],
                modality=Modality.TEXT, source_trust=0.9, domain_hint="naijarc_eval"))
        user, ws = spaces[sid]
        r = await P.run(PipelineRequest(query=question, user_id=user, workspace_id=ws, thread_id=uuid.uuid4().hex[:6]))
        reply = r.response or ""
        direct = reply.split("\n")[0]
        choice = _best_option(options, direct, reply)
        jim_abstain += choice is None
        jim_ok += choice == gold
    n = len(rows)
    res = {"label": label, "n": n, "random_pct": 25.0,
           "lexical_pct": round(100 * lex_ok / n, 1), "jimsai_pct": round(100 * jim_ok / n, 1),
           "jimsai_abstain_pct": round(100 * jim_abstain / n, 1), "secs": round(time.perf_counter() - t0)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"naijarc_{label}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    print(asyncio.run(run(ap.parse_args().label)))
