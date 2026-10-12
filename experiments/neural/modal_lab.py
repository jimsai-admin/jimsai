"""modal_lab.py — run MLM - JimsAI experiments on a rented GPU (Modal), within a spending cap.

One call = one BabyLM training run (babylm_train.py, same code as on the laptop) followed by
the LAMBADA and EWoK evaluations of the checkpoint it produced. Data, checkpoints and results
live on a private Modal volume ("jimsai-lab"); results are pulled back with `modal volume get`.

Spend: every run's wall time is logged to results/modal_spend.json and priced at the A10 rate
plus a margin for the container's CPU and memory; a run refuses to start when the logged total
would pass the cap (set by the user: $25).

Run from experiments/neural (the repo root has its own modal/ folder that shadows the library):
  python -m modal run modal_lab.py --label d6_seq256_1pass --args "--layers 6 --seq 256 --pos alibi --batch 64"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

CAP_USD = 25.0
A10_USD_PER_S = 0.000306          # modal.com/pricing (A10), checked 2026-10-12
MARGIN = 1.25                     # container CPU + memory, conservatively
HERE = Path(__file__).parent
SPEND = HERE / "results" / "modal_spend.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "pyarrow", "numpy")
    .add_local_dir(HERE, "/root/jims/experiments/neural",
                   ignore=["data", "data/**", "checkpoints", "checkpoints/**", "results", "results/**", "*.log", "__pycache__", "**/__pycache__"])
    .add_local_file(HERE.parent / "dbmodel" / "run_mdb.py", "/root/jims/experiments/dbmodel/run_mdb.py")
    .add_local_file(HERE.parent / "dbmodel" / "realize.py", "/root/jims/experiments/dbmodel/realize.py")
    .add_local_file(HERE.parent / "dbmodel" / "store.py", "/root/jims/experiments/dbmodel/store.py")
)
vol = modal.Volume.from_name("jimsai-lab", create_if_missing=True)
app = modal.App("jimsai-lab", image=image)


@app.function(gpu="A10G", volumes={"/vol": vol}, timeout=6 * 3600)
def run(label: str, train_args: str, evals: bool = True) -> dict:
    import os
    import subprocess
    import sys

    neural = Path("/root/jims/experiments/neural")
    for sub in ("data", "checkpoints", "results"):
        Path(f"/vol/{sub}").mkdir(parents=True, exist_ok=True)
        link = neural / sub
        if not link.exists():
            link.symlink_to(f"/vol/{sub}")
    os.chdir(neural)
    t0 = time.time()
    logs = {}

    def step(name, cmd):
        r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
        logs[name] = (r.stdout[-4000:] + ("\n[stderr]\n" + r.stderr[-3000:] if r.returncode else ""))
        (Path("/vol/results") / f"{label}_{name}.log").write_text(r.stdout + r.stderr)
        vol.commit()
        return r.returncode

    rc = step("train", ["babylm_train.py", "--label", label] + train_args.split())
    if rc == 0 and evals:
        step("lambada", ["lambada_eval.py", label])
        step("ewok", ["ewok_eval.py", label])
    out = {"label": label, "args": train_args, "seconds": round(time.time() - t0), "train_rc": rc, "logs": logs}
    for f in (f"{label}.json", "lambada.json", "ewok.json"):
        p = Path("/vol/results") / f
        if p.exists():
            out[f] = json.loads(p.read_text())
    vol.commit()
    return out


def _spent() -> float:
    if not SPEND.exists():
        return 0.0
    return sum(r["usd"] for r in json.loads(SPEND.read_text(encoding="utf-8")))


@app.local_entrypoint()
def main(label: str, args: str = "", evals: bool = True, max_minutes: int = 120):
    worst = max_minutes * 60 * A10_USD_PER_S * MARGIN
    spent = _spent()
    if spent + worst > CAP_USD:
        raise SystemExit(f"Refusing: spent ${spent:.2f}; this run could cost up to ${worst:.2f}; cap ${CAP_USD:.2f}.")
    print(f"Spent so far ${spent:.2f} of ${CAP_USD:.2f}. Starting {label} (at most ~${worst:.2f}).")
    t0 = time.time()
    try:
        res = run.remote(label, args, evals)
    finally:
        secs = time.time() - t0
        rows = json.loads(SPEND.read_text(encoding="utf-8")) if SPEND.exists() else []
        rows.append({"label": label, "args": args, "seconds": round(secs), "usd": round(secs * A10_USD_PER_S * MARGIN, 3),
                     "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        SPEND.parent.mkdir(exist_ok=True)
        SPEND.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Run took {secs / 60:.1f} min, about ${rows[-1]['usd']:.2f}; total ${_spent():.2f} of ${CAP_USD:.2f}.")
    (HERE / "results" / f"modal_{label}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    tail = res.get(f"{label}.json", {}).get("results", [])
    print(json.dumps({"label": label, "train_rc": res["train_rc"], "final": tail[-1] if tail else None,
                      "lambada": res.get("lambada.json", {}).get(label), "ewok": res.get("ewok.json", {}).get(label)}, indent=1)[:3000])
