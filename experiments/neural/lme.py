"""lme.py — LongMemEval (Wu et al. 2024, MIT): a user tells a chat assistant about their own life
over many sessions, then asks about it later in their own words ("What was the first issue I had
with my new car after its first service?"). The second-brain regime LoCoMo lacks: first-person
memories, questions about oneself, and questions whose fact was never told (abstention, "_abs").

  memories   every turn of the user's history, "user: ..." / "assistant: ..."; long turns become
             ~200-word chunks (real_qa.chunks); a chunk is evidence if its turn has has_answer
  split      train / test by a stable hash of the question id - nothing is tuned on test questions
  files      longmemeval_s_cleaned.json (~50 sessions, ~115k tokens of history per question; the
             realistic test) and longmemeval_oracle.json (only the sessions holding the answer)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import real_qa
from conv_pointer import fetch

HERE = Path(__file__).parent
URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/{}"
FILES = {"s": "longmemeval_s_cleaned.json", "oracle": "longmemeval_oracle.json"}


def split_of(question_id: str) -> str:
    return "train" if int(hashlib.sha1(question_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def load(which: str = "s") -> list[dict]:
    """[{id, split, type, abstention, question, answers, memories, evidence (indices), dates (one per memory,
    "2023/05/20"), question_date}]"""
    path = fetch(URL.format(FILES[which]), HERE / "data" / "longmemeval" / FILES[which])
    out = []
    for x in json.loads(path.read_text(encoding="utf-8")):
        mems, ev, dates = [], [], []
        for si, session in enumerate(x["haystack_sessions"]):
            day = str((x.get("haystack_dates") or [""] * len(x["haystack_sessions"]))[si]).split(" ")[0]
            for turn in session:
                for part in real_qa.chunks(turn["content"]):
                    if turn.get("has_answer"):
                        ev.append(len(mems))
                    mems.append(f"{turn['role']}: {part}")
                    dates.append(day)
        out.append({"id": x["question_id"], "split": split_of(x["question_id"]), "type": x["question_type"],
                    "abstention": x["question_id"].endswith("_abs"), "question": x["question"],
                    "answers": [str(x["answer"])], "memories": mems, "evidence": ev,
                    "dates": dates, "question_date": str(x.get("question_date", "")).split(" ")[0]})
    return out


def dated(question: str, mems: list[str], dates: list[str], today: str) -> tuple[str, list[str]]:
    """The product's dated form: every memory carries the day it was told, the question carries today's date,
    so "which is newer" can be read off the evidence (mlm/brain.py shows memories the same way)."""
    return (f"(today {today}) {question}" if today else question), [f"({d}) {m}" if d else m for m, d in zip(mems, dates)]


def user_statements(which: str = "oracle") -> list[tuple[str, str, str]]:
    """[(split, kind, text)]: what users TOLD the assistant (user turns holding a fact the questions later
    ask about: has_answer) and what they ASKED later (the questions), split like load()."""
    path = fetch(URL.format(FILES[which]), HERE / "data" / "longmemeval" / FILES[which])
    out = []
    for x in json.loads(path.read_text(encoding="utf-8")):
        sp = split_of(x["question_id"])
        out.append((sp, "ask", x["question"]))
        for session in x["haystack_sessions"]:
            for turn in session:
                if turn["role"] == "user" and turn.get("has_answer"):
                    out.append((sp, "tell", turn["content"]))
    return out
