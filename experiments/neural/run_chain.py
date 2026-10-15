"""run_chain.py — run several experiment commands one after another in one Kaggle session.
Each argument is one command line (script + its arguments); stops at the first failure.
Run (Kaggle): run_chain.py "../../mlm/conv_refusal.py --words-only --only-fused" "../../mlm/e2e_eval.py --words-only --conv --only-new"
"""
import shlex
import subprocess
import sys

import os

for cmd in sys.argv[1:]:
    print(f"=== {cmd}", flush=True)
    if cmd.startswith("ENV "):                 # "ENV KEY=VALUE" sets a variable for the commands after it
        k, _, v = cmd[4:].partition("=")
        os.environ[k.strip()] = v.strip()
        continue
    rc = subprocess.run([sys.executable] + shlex.split(cmd)).returncode
    if rc:
        print(f"=== failed with code {rc}", flush=True)
        raise SystemExit(rc)
