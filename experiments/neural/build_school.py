"""build_school.py — the "school" corpus: learning to answer questions from examples.

From SQuAD v2 TRAIN (Wikipedia, CC-BY-SA-4.0; the tests use VALIDATION paragraphs, never seen):
  answerable    "<paragraph> question : <q> answer : <first human answer> ."
  unanswerable  "<paragraph> question : <q> answer : unknown ."   (learn to say "I don't know")
  30% of questions get the same generic noise as the real-world test (lowercase, one typo,
  filler opener) with a DIFFERENT seed, so robustness is learned from examples.
Mixed with BabyLM-100M text so QA is ~30% of the words (interleaving protects general knowledge).
Validation/test files are BabyLM's, so the usual checkpoint metrics stay comparable.
Output: data/squad_school/{train,validation,test}.parquet
"""
import random
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from written_answers import messy  # noqa: E402  (same generic noise, different seed)

rows = pq.read_table(HERE.parents[1] / "experiments" / "concept_model" / "data" / "squad_v2_train.parquet").to_pylist()
rng, noise = random.Random(21), random.Random(99)
qa = []
for r in rows:
    q = messy(r["question"], noise) if rng.random() < 0.3 else r["question"]
    a = r["answers"]["text"][0] if r["answers"]["text"] else "unknown"
    qa.append(f"{r['context']} question : {q} answer : {a} .")
# Mix by AMOUNT OF TEXT, not by line count: a QA example is a whole paragraph (~150 words), a
# general line ~10 words. Measured: a 1:1 line mix was ~95% QA text and overwrote general skill.
QA_SHARE = 0.30
general_all = [t for t in pq.read_table(HERE / "data" / "babylm100M" / "train.parquet").column("text").to_pylist() if t.strip()]
qa_words = sum(len(x.split()) for x in qa)
need = qa_words * (1 - QA_SHARE) / QA_SHARE
rng.shuffle(general_all)
general, got = [], 0
for t in general_all:
    if got >= need:
        break
    general.append(t)
    got += len(t.split())
mixed = qa + general
rng.shuffle(mixed)
out = HERE / "data" / "squad_school"
out.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.table({"text": mixed}), out / "train.parquet")
for f in ("validation.parquet", "test.parquet"):
    shutil.copy(HERE / "data" / "babylm10M" / f, out / f)
n_unk = sum(1 for r in rows if not r["answers"]["text"])
print(f"school: {len(qa):,} QA lines ({n_unk:,} unanswerable, {qa_words:,} words) + {len(general):,} general lines ({got:,} words); QA share of text {qa_words / (qa_words + got):.0%}")
