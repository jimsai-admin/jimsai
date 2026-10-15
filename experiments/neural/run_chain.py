"""run_chain.py — run several experiment commands one after another in one Kaggle session.
Each argument is one command line (script + its arguments); stops at the first failure.
Run (Kaggle): run_chain.py "../../mlm/conv_refusal.py --words-only --only-fused" "../../mlm/e2e_eval.py --words-only --conv --only-new"
"""
import shlex
import subprocess
import sys

for cmd in sys.argv[1:]:
    print(f"=== {cmd}", flush=True)
    rc = subprocess.run([sys.executable] + shlex.split(cmd)).returncode
    if rc:
        print(f"=== failed with code {rc}", flush=True)
        raise SystemExit(rc)
