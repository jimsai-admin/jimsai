"""kaggle_lab.py — run MLM - JimsAI experiments on Kaggle's free GPUs (~30 GPU-hours/week).

Same job as modal_lab.py, on the free tier: one BabyLM training run (babylm_train.py, the
laptop code unchanged) plus the LAMBADA and EWoK evaluations of the checkpoint it produced.

  setup                         create two PRIVATE Kaggle datasets: the data (BabyLM, the official
                                tests, LAMBADA, EWoK - kept private per EWoK's terms) and the code
  code                          upload a new version of the code dataset after code changes
  run --label L --args "..."    push a GPU script kernel, wait for it, download its results into
                                results/kaggle_<L>/ (and the GPU minutes into results/kaggle_usage.json)

Auth: KAGGLE_API_TOKEN from the repo's .env (account "jimsai").
Run from experiments/neural:  python kaggle_lab.py run --label d6_s256 --args "--layers 6 --seq 256 --pos alibi --batch 64"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
ACCOUNTS = {"1": ("jimsai", "KAGGLE_API_TOKEN"), "2": ("jimstechinnovations", "KAGGLE_API_TOKEN_2"),   # 2 = brother's account, used with permission
            "3": ("gabrielikogor7", "KAGGLE_API_TOKEN_3")}                                                # 3 = added by the owner 2026-10-15
ACCOUNT = os.getenv("JIMS_KAGGLE_ACCOUNT", "1")
USER, TOKEN_VAR = ACCOUNTS[ACCOUNT]
DATA_SLUG, CODE_SLUG, KERNEL_SLUG, CKPT_SLUG = "jimsai-lab-data", "jimsai-lab-code", "jimsai-lab-run", "jimsai-lab-ckpt"
EXTRA_SLUG = "jimsai-lab-extra"     # concept-layer (CLL) lexicon cache, SQuAD validation, fixed filler sentences
CLL_FILES = ["concept-model__lexicon.jsonl", "concept-model__common_words.jsonl", "concept-model__learned_common.jsonl",
             "concept-model__grammar.jsonl", "concept-model__senses.jsonl", "concept-model__answer_types.json"]
USAGE = HERE / "results" / ("kaggle_usage.json" if os.getenv("JIMS_KAGGLE_ACCOUNT", "1") == "1" else "kaggle_usage_account2.json")
KAGGLE = str(Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle"))


def link_or_copy(src: Path, dst: Path) -> None:
    """Stage a file for upload without using disk space: a hard link (same drive), else a copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def link_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, copy_function=lambda a, b: link_or_copy(Path(a), Path(b)))


def env() -> dict:
    e = dict(os.environ, PYTHONIOENCODING="utf-8")
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(TOKEN_VAR + "="):
            e["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    return e


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env())
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def stage_data(dst: Path) -> None:
    # JIMS_DATA_MIN=1: only what the language-model jobs need (a new account need not carry the 1.3 GB library)
    names = ("babylm10M",) if os.getenv("JIMS_DATA_MIN") else ("babylm10M", "babylm100M", "wiki80M", "filter-data", "lambada", "ewok")
    for d in names:
        if (HERE / "data" / d).exists():
            link_tree(HERE / "data" / d, dst / d)
    link_or_copy(HERE / "checkpoints" / "vocab.json", dst / "vocab.json")


def stage_code(dst: Path) -> None:
    (dst / "neural").mkdir(parents=True)
    (dst / "dbmodel").mkdir()
    shutil.copytree(ROOT / "prototype" / "jimsai", dst / "prototype" / "jimsai",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))     # the concept layer (CLL) and friends
    (dst / "prototype" / "__init__.py").write_text("", encoding="utf-8")
    for f in HERE.glob("*.py"):
        shutil.copy(f, dst / "neural" / f.name)
    for f in ("run_mdb.py", "realize.py", "store.py"):
        shutil.copy(HERE.parent / "dbmodel" / f, dst / "dbmodel" / f)
    (dst / "mlm").mkdir()                                     # the core's evaluation scripts run on Kaggle too
    for f in list((ROOT / "mlm").glob("*.py")) + list((ROOT / "mlm").glob("picks*.json")):
        if f.exists():
            shutil.copy(f, dst / "mlm" / f.name)
    (dst / "neural_ckpt_json").mkdir()                        # small model files ("I don't know" models, picks)
    for f in (HERE / "checkpoints").glob("*.json"):
        shutil.copy(f, dst / "neural_ckpt_json" / f.name)
    for f in (HERE / "checkpoints").glob("*.pt"):             # small heads (hearing, splitter) travel with the code
        if f.stat().st_size < 2_000_000:
            shutil.copy(f, dst / "neural_ckpt_json" / f.name)


def stage_extra(dst: Path) -> None:
    cache = Path(os.getenv("JIMS_ARTIFACT_CACHE") or Path(tempfile.gettempdir()) / "jims-artifacts")
    (dst / "jims-artifacts").mkdir()
    for f in CLL_FILES:
        if not (cache / f).exists():                 # the CLL layer is out of the answer path; skip it when absent
            continue
        link_or_copy(cache / f, dst / "jims-artifacts" / f)
        if (cache / (f + ".etag")).exists():
            link_or_copy(cache / (f + ".etag"), dst / "jims-artifacts" / (f + ".etag"))
    link_or_copy(ROOT / "benchmarks" / "data" / "squad_v2_validation.parquet", dst / "squad_v2_validation.parquet")
    link_or_copy(ROOT / "experiments" / "concept_model" / "data" / "squad_v2_train.parquet", dst / "squad_v2_train.parquet")
    link_or_copy(HERE / "data" / "filler_5000.json", dst / "filler_5000.json")
    if (HERE / "data" / "word_df_babylm10M.json").exists():                       # word rarity, so jobs need not recount it
        link_or_copy(HERE / "data" / "word_df_babylm10M.json", dst / "word_df_babylm10M.json")
    if (HERE / "data" / "mrqa" / "real_queries.parquet").exists():               # real-world questions (NQ, TriviaQA-web)
        link_or_copy(HERE / "data" / "mrqa" / "real_queries.parquet", dst / "real_queries.parquet")


def stage_ckpts(names):
    def stage(dst: Path) -> None:
        for n in names:
            link_or_copy(HERE / "checkpoints" / f"{n}.pt", dst / f"{n}.pt")
        if (HERE / "data" / "squad_school").exists():               # small extra corpora travel with the models
            link_tree(HERE / "data" / "squad_school", dst / "squad_school")
    return stage


def dataset(slug: str, title: str, stage, new_version: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        stage(d)
        (d / "dataset-metadata.json").write_text(json.dumps(
            {"title": title, "id": f"{USER}/{slug}", "licenses": [{"name": "other"}]}), encoding="utf-8")
        if new_version:
            print(kaggle("datasets", "version", "-p", str(d), "-m", time.strftime("%Y-%m-%d %H:%M"), "--dir-mode", "zip"))
        else:
            print(kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip"))   # private by default


KERNEL = r'''
import glob, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
LABEL, ARGS = __LABEL__, __ARGS__
IN = Path("/kaggle/input")
def find(name):
    hits = [Path(p) for p in glob.glob(str(IN / "**" / name), recursive=True)]
    return hits[0] if hits else None
for z in glob.glob(str(IN / "**" / "*.zip"), recursive=True):          # in case archives were not extracted
    zipfile.ZipFile(z).extractall("/kaggle/working/unzipped/" + Path(z).stem)
IN2 = [IN, Path("/kaggle/working/unzipped")]
def find_any(name):
    for base in IN2:
        hits = glob.glob(str(base / "**" / name), recursive=True)
        if hits:
            return Path(hits[0])
code = find_any("babylm_train.py").parent
work = Path("/kaggle/working/jims/experiments")
shutil.copytree(code, work / "neural")
shutil.copytree(find_any("store.py").parent, work / "dbmodel")
neural = work / "neural"
data = neural / "data"; data.mkdir()
for d in ("babylm10M", "babylm100M", "wiki80M", "squad_school", "filter-data", "lambada", "ewok"):
    marker = {"babylm10M": "train.parquet", "babylm100M": "train.parquet", "wiki80M": "train.txt", "squad_school": "train.parquet", "filter-data": "blimp_filtered", "lambada": "validation.parquet", "ewok": "test.parquet"}[d]
    hit = [p for base in IN2 for p in glob.glob(str(base / "**" / marker), recursive=True) if ("/" + d + "/") in p.replace(chr(92), "/")]
    if not hit:
        continue
    src = Path(hit[0]).parent if marker != "blimp_filtered" else Path(hit[0]).parent
    os.symlink(src, data / d)
(neural / "checkpoints").mkdir(); shutil.copy(find_any("vocab.json"), neural / "checkpoints" / "vocab.json")
for pt in glob.glob(str(IN / "**" / "*.pt"), recursive=True):          # saved models to continue from
    shutil.copy(pt, neural / "checkpoints" / Path(pt).name)
(neural / "results").mkdir()
os.chdir(neural)
import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)
t0 = time.time()
def step(name, cmd):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    Path(f"/kaggle/working/{LABEL}_{name}.log").write_text(r.stdout + r.stderr)
    print(name, "rc", r.returncode, (r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode
rc = step("train", ["babylm_train.py", "--label", LABEL] + ARGS.split())
if rc == 0:
    step("lambada", ["lambada_eval.py", LABEL])
    step("ewok", ["ewok_eval.py", LABEL])
for f in glob.glob(str(neural / "results" / "*.json")):
    shutil.copy(f, "/kaggle/working/")
ck = neural / "checkpoints" / f"{LABEL}.pt"
if ck.exists():
    shutil.copy(ck, "/kaggle/working/")
Path("/kaggle/working/run_info.json").write_text(json.dumps({"label": LABEL, "args": ARGS, "train_rc": rc, "seconds": round(time.time() - t0)}))
shutil.rmtree("/kaggle/working/jims", ignore_errors=True); shutil.rmtree("/kaggle/working/unzipped", ignore_errors=True)
'''


EXEC_KERNEL = r'''
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
LABEL, CMD = __LABEL__, __CMD__
IN = Path("/kaggle/input")
def find(name):
    hits = glob.glob(str(IN / "**" / name), recursive=True)
    return Path(hits[0]) if hits else None
root = Path("/kaggle/working/jims")
shutil.copytree(find("babylm_train.py").parent, root / "experiments" / "neural")
shutil.copytree(find("store.py").parent, root / "experiments" / "dbmodel")
shutil.copytree(find("cll_shadow.py").parent, root / "prototype" / "jimsai")
(root / "prototype" / "__init__.py").write_text("")
neural = root / "experiments" / "neural"
data = neural / "data"; data.mkdir()
for d in ("babylm10M", "babylm100M", "wiki80M", "filter-data", "lambada", "ewok"):
    marker = {"babylm10M": "train.parquet", "babylm100M": "train.parquet", "wiki80M": "train.txt", "filter-data": "blimp_filtered", "lambada": "validation.parquet", "ewok": "test.parquet"}[d]
    hit = [p for p in glob.glob(str(IN / "**" / marker), recursive=True) if ("/" + d + "/") in p]
    if hit:
        os.symlink(Path(hit[0]).parent, data / d)
if find("filler_5000.json"):
    shutil.copy(find("filler_5000.json"), data / "filler_5000.json")
if find("word_df_babylm10M.json"):
    shutil.copy(find("word_df_babylm10M.json"), data / "word_df_babylm10M.json")
if find("real_queries.parquet"):
    (data / "mrqa").mkdir(exist_ok=True)
    shutil.copy(find("real_queries.parquet"), data / "mrqa" / "real_queries.parquet")
(root / "benchmarks" / "data").mkdir(parents=True)
if find("squad_v2_validation.parquet"):
    shutil.copy(find("squad_v2_validation.parquet"), root / "benchmarks" / "data" / "squad_v2_validation.parquet")
if find("squad_v2_train.parquet"):
    shutil.copy(find("squad_v2_train.parquet"), root / "benchmarks" / "data" / "squad_v2_train.parquet")
(neural / "checkpoints").mkdir(); (neural / "results").mkdir()
shutil.copy(find("vocab.json"), neural / "checkpoints" / "vocab.json")
for pt in glob.glob(str(IN / "**" / "*.pt"), recursive=True):
    shutil.copy(pt, neural / "checkpoints" / Path(pt).name)
for js in glob.glob(str(IN / "**" / "neural_ckpt_json" / "*"), recursive=True):
    shutil.copy(js, neural / "checkpoints" / Path(js).name)
if find("conv_refusal.py"):
    shutil.copytree(find("conv_refusal.py").parent, root / "mlm")
cache = Path("/kaggle/working/jims-artifacts")
src = find("concept-model__lexicon.jsonl")
if src:
    shutil.copytree(src.parent, cache)
    os.environ["JIMS_ARTIFACT_CACHE"] = str(cache)
os.chdir(neural)
import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)
t0 = time.time()
import shlex
r = subprocess.run([sys.executable] + shlex.split(CMD), capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
Path(f"/kaggle/working/{LABEL}.log").write_text(r.stdout + r.stderr)
print("rc", r.returncode, (r.stdout + r.stderr)[-3000:], flush=True)
for f in glob.glob(str(neural / "results" / "*.json")):
    shutil.copy(f, "/kaggle/working/")
Path("/kaggle/working/ckpt_json").mkdir(exist_ok=True)
for f in glob.glob(str(neural / "checkpoints" / "*.json")):
    shutil.copy(f, "/kaggle/working/ckpt_json/")
for f in glob.glob(str(neural / "checkpoints" / "*.pt")):
    if not glob.glob(str(IN / "**" / Path(f).name), recursive=True):
        shutil.copy(f, "/kaggle/working/")
Path("/kaggle/working/run_info.json").write_text(json.dumps({"label": LABEL, "cmd": CMD, "rc": r.returncode, "seconds": round(time.time() - t0)}))
shutil.rmtree(root, ignore_errors=True); shutil.rmtree(cache, ignore_errors=True)
'''


def exec_run(label: str, cmd: str, timeout_h: float, accelerator: str, with_ckpt: bool, kernel_src: str = "", internet: bool = False) -> None:
    """Run any experiment script on Kaggle (CPU when accelerator == "none"), then download its results."""
    kernel = f"jimsai-lab-{label}".lower().replace("_", "-")[:50]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "run.py").write_text(EXEC_KERNEL.replace("__LABEL__", repr(label)).replace("__CMD__", repr(cmd)), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{kernel}", "title": kernel, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": accelerator != "none", "enable_internet": internet,
            **({"machine_shape": accelerator} if accelerator != "none" else {}),
            "dataset_sources": [f"{USER}/{DATA_SLUG}", f"{USER}/{CODE_SLUG}", f"{USER}/{EXTRA_SLUG}"] + ([f"{USER}/{CKPT_SLUG}"] if with_ckpt else []),
            "competition_sources": [],
            "kernel_sources": [f"{USER}/jimsai-lab-{k.lower().replace('_', '-')[:39]}" for k in kernel_src.split(",") if k]}), encoding="utf-8")
        pushed = kaggle("kernels", "push", "-p", str(d), check=False)
        print(pushed)
        if "error" in pushed.lower():
            raise SystemExit(f"Kaggle refused the job: {pushed[-300:]}")
    fetch(label, timeout_h, accelerator, cmd)


def run(label: str, args: str, timeout_h: float, accelerator: str, with_ckpt: bool = False, kernel_src: str = "") -> None:
    kernel = f"jimsai-lab-{label}".lower().replace("_", "-")[:50]       # one kernel per experiment
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "run.py").write_text(KERNEL.replace("__LABEL__", repr(label)).replace("__ARGS__", repr(args)), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{kernel}", "title": kernel, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": accelerator != "none", "enable_internet": False,
            **({"machine_shape": accelerator} if accelerator != "none" else {}),
            "dataset_sources": [f"{USER}/{DATA_SLUG}", f"{USER}/{CODE_SLUG}"] + ([f"{USER}/{CKPT_SLUG}"] if with_ckpt else []),
            "competition_sources": [],
            "kernel_sources": [f"{USER}/jimsai-lab-{k.lower().replace('_', '-')[:39]}" for k in kernel_src.split(",") if k]}),
            encoding="utf-8")
        pushed = kaggle("kernels", "push", "-p", str(d), check=False)
        print(pushed)
        if "error" in pushed.lower():
            raise SystemExit(f"Kaggle refused the job: {pushed[-300:]}")
    t0 = time.time()
    status = ""
    while time.time() - t0 < timeout_h * 3600:
        time.sleep(60)
        status = kaggle("kernels", "status", f"{USER}/{kernel}", check=False)
        print(time.strftime("%H:%M"), status.splitlines()[-1] if status else "", flush=True)
        if "push error" in pushed.lower():
            break
        if any(f"kernelworkerstatus.{s}" in status.lower() for s in ("complete", "error", "cancel")):
            break                                     # only the kernel's own final states end the wait
    out = HERE / "results" / f"kaggle_{label}"
    out.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", f"{USER}/{kernel}", "-p", str(out), check=False)[-800:])
    rows = json.loads(USAGE.read_text(encoding="utf-8")) if USAGE.exists() else []
    rows.append({"label": label, "args": args, "accelerator": accelerator, "wall_minutes": round((time.time() - t0) / 60, 1), "status": status[-200:],
                 "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    USAGE.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Time used this run ~{rows[-1]['wall_minutes']} min on {accelerator} (free GPU quota 6 h/week on this account). Results: {out}")


def fetch(label: str, timeout_h: float, accelerator: str = "unknown", args: str = "") -> None:
    """Wait for an already-pushed experiment to finish, download its results, and log its time
    (every job counts toward the weekly GPU quota, so every job is logged)."""
    kernel = f"jimsai-lab-{label}".lower().replace("_", "-")[:50]
    t0 = time.time()
    while time.time() - t0 < timeout_h * 3600:
        status = kaggle("kernels", "status", f"{USER}/{kernel}", check=False)
        if any(f"kernelworkerstatus.{s}" in status.lower() for s in ("complete", "error", "cancel")):
            break
        time.sleep(120)
    print(status)
    out = HERE / "results" / f"kaggle_{label}"
    out.mkdir(parents=True, exist_ok=True)
    # results, logs and small files only: a trained model (3.4 GB) stays on Kaggle and is mounted by later runs
    # (the laptop disk had 3.3 GB free when a v3 download filled it, 2026-10-16)
    print(kaggle("kernels", "output", f"{USER}/{kernel}", "-p", str(out), "--file-pattern",
                 os.getenv("JIMS_FETCH_PATTERN", r".*\.(json|log|txt|csv)$"), check=False)[-500:])
    rows = json.loads(USAGE.read_text(encoding="utf-8")) if USAGE.exists() else []
    rows.append({"label": label, "args": args, "accelerator": accelerator, "wall_minutes": round((time.time() - t0) / 60, 1),
                 "status": status[-200:], "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    USAGE.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "code", "data", "ckpt", "extra", "run", "exec", "fetch"])
    ap.add_argument("--internet", action="store_true", help="exec: allow the job to download public data")
    ap.add_argument("--kernel-src", default="", help="labels of earlier runs whose output models to mount (no download)")
    ap.add_argument("--script", default="", help="exec: the experiment command, e.g. 'written_answers.py school2 --qa'")
    ap.add_argument("--names", default="", help="ckpt: comma-separated checkpoint names to upload")
    ap.add_argument("--with-ckpt", action="store_true", help="run: mount the uploaded checkpoints")
    ap.add_argument("--new", action="store_true", help="ckpt: create the dataset instead of a new version")
    ap.add_argument("--label", default="")
    ap.add_argument("--args", default="")
    ap.add_argument("--timeout-h", type=float, default=9.0)
    ap.add_argument("--accelerator", default="NvidiaTeslaT4", help="NvidiaTeslaT4 | NvidiaTeslaP100 | none (free CPU session)")
    a = ap.parse_args()
    if a.cmd == "setup":
        dataset(DATA_SLUG, "JimsAI lab data (private)", stage_data, False)
        dataset(CODE_SLUG, "JimsAI lab code (private)", stage_code, False)
    elif a.cmd == "code":
        dataset(CODE_SLUG, "JimsAI lab code (private)", stage_code, True)
    elif a.cmd == "data":
        dataset(DATA_SLUG, "JimsAI lab data (private)", stage_data, True)
    elif a.cmd == "ckpt":
        dataset(CKPT_SLUG, "JimsAI lab checkpoints (private)", stage_ckpts(a.names.split(",")), not a.new)
    elif a.cmd == "fetch":
        fetch(a.label, a.timeout_h)
    elif a.cmd == "extra":
        dataset(EXTRA_SLUG, "JimsAI lab extra (private)", stage_extra, not a.new)
    elif a.cmd == "exec":
        exec_run(a.label, a.script, a.timeout_h, a.accelerator, a.with_ckpt, a.kernel_src, a.internet)
    else:
        run(a.label, a.args, a.timeout_h, a.accelerator, a.with_ckpt, a.kernel_src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
