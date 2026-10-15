"""check_core.py — the core does what it says: tell, ask, learn, forget exactly.
Run: .venv/Scripts/python.exe -m mlm.check_core"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # runnable as a script (Kaggle)

import tempfile
import time
from pathlib import Path

import torch

from mlm.brain import Brain


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        t0 = time.time()
        b = Brain("check", Path(d))
        print(f"loaded in {time.time() - t0:.1f}s")
        lines = ["my name is aji, i am an engineer and 23 years old", "my sister tolu is a nurse at uch ibadan",
                 "i really love jollof rice"]
        for x in lines:
            t = time.time()
            r = b.handle(x)
            print(f"tell? {r.kind:4s} ids {r.memory_ids} ({1000 * (time.time() - t):.0f} ms)")
        probe = "my sister tolu is a nurse at uch ibadan"
        fam = b.familiarity(probe)
        print(f"familiarity with a told memory {fam:+.3f} nats/word; with an untold sentence "
              f"{b.familiarity('the train to kano leaves at noon on fridays'):+.3f}")
        for q in ["how old am i", "what food do i love", "who is the president of france"]:
            r = b.handle(q)
            print(f"{q!r}: kind {r.kind}, {'answer ' + repr(r.text) if r.known else 'I do not know'}, why {r.why}")
        sister = next(m["id"] for m in b.memories() if "tolu" in m["text"])
        t = time.time()
        b.forget(sister)
        ms = 1000 * (time.time() - t)
        exact = torch.equal(b.personal, b.rebuilt_personal())
        print(f"forget: {ms:.0f} ms; personal rows bit-identical to a brain that never learned it: {exact}; "
              f"familiarity now {b.familiarity(probe):+.3f}")
        reloaded = Brain("check", Path(d))
        print("reload from disk gives the same personal rows:", torch.equal(reloaded.personal, b.personal))
        b.db.close()
        reloaded.db.close()
        return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
