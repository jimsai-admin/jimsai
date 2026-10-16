"""run_chain.py — run several experiment commands one after another in one Kaggle session.
Each argument is one command line (script + its arguments); stops at the first failure, except a command
written "TRY <command>", whose failure is reported and the chain goes on (checks that should all report).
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
    keep_going = cmd.startswith("TRY ")
    rc = subprocess.run([sys.executable] + shlex.split(cmd[4:] if keep_going else cmd)).returncode
    if rc and keep_going:
        print(f"=== failed with code {rc} (continuing)", flush=True)
    elif rc:
        print(f"=== failed with code {rc}", flush=True)
        raise SystemExit(rc)
