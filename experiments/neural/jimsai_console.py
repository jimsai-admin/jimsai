"""jimsai_console.py — talk to MLM - JimsAI: tell it things, ask in your own words, make it forget.

Everything here is a part already measured in this project:
  memory    your memories are rows in a small database file (brain.sqlite), like the cross-device brain
  find      the CLL concept layer picks the memory by meaning (any wording, any language it knows)
  answer    the schooled 10-layer brain + its answer pointer writes the answer ONLY from that memory
  refuse    below the calibrated confidence threshold it says "I don't know" and shows what it considered
  forget    deleting a memory removes it from the brain exactly

Commands
  tell <text>          remember something (long text is stored as ~200-word chunks)
  read <file path>     remember a whole text file
  ask <question>       ask anything, in your own words
  memories             list what it remembers
  forget <number>      forget one memory
  demo                 load three real Wikipedia paragraphs to try it quickly
  quit

Run: .venv/Scripts/python.exe experiments/neural/jimsai_console.py
"""
from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import Pointer, encode, predict  # noqa: E402
from memlm import load_checkpoint  # noqa: E402

torch.set_num_threads(4)
BRAIN = HERE / "data" / "brain.sqlite"
POINTER = "pointer_school2_tune2"
_thr_file = L.CKPT / f"{POINTER}.threshold.json"   # set by calibrate_refusal.py on held-out questions
THRESHOLD = __import__("json").loads(_thr_file.read_text(encoding="utf-8"))["threshold"] if _thr_file.exists() else -4.262
_ref_file = L.CKPT / f"{POINTER}.refusal.json"     # learned "I don't know" decision (learned_refusal.py)
REFUSAL = __import__("json").loads(_ref_file.read_text(encoding="utf-8"))["model"] if _ref_file.exists() else None


class Brain:
    def __init__(self):
        BRAIN.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(BRAIN)
        self.db.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, text TEXT, source TEXT, created REAL)")
        self.db.commit()
        print("Loading the concept layer (CLL)...", flush=True)
        self.shadow = PL.cll()
        print(f"Loading the brain (schooled 10 layers + answer pointer; 'I don't know' below {THRESHOLD:+.2f})...", flush=True)
        ck = torch.load(L.CKPT / f"{POINTER}.pt", map_location="cpu")
        self.model, self.vocab, _ = load_checkpoint(L.CKPT / f"{ck['base']}.pt")
        if ck.get("tuned_brain"):
            self.model.load_state_dict(ck["tuned_brain"])
        self.model.eval()
        self.ptr = Pointer(self.model.embed.weight.shape[1])
        self.ptr.load_state_dict(ck["pointer"])
        self.ptr.eval()
        self.reindex()

    def reindex(self) -> None:
        self.rows = self.db.execute("SELECT id, text, source FROM memories ORDER BY id").fetchall()
        self.index = PL.ConceptIndex(self.shadow)
        for _, text, _ in self.rows:
            self.index.add(text)

    def tell(self, text: str, source: str = "you") -> int:
        parts = real_qa.chunks(text)
        for p in parts:
            self.db.execute("INSERT INTO memories (text, source, created) VALUES (?, ?, ?)", (p, source, time.time()))
        self.db.commit()
        self.reindex()
        return len(parts)

    def forget(self, mem_id: int) -> bool:
        n = self.db.execute("DELETE FROM memories WHERE id = ?", (mem_id,)).rowcount
        self.db.commit()
        self.reindex()
        return n > 0

    def ask(self, q: str) -> None:
        if not self.rows:
            print("  I don't know anything yet. Tell me something first (tell ... / read ... / demo).")
            return
        t0 = time.time()
        if len(self.rows) >= 2:
            from learned_refusal import cll_rank
            j, coverage, lead = cll_rank(self.index, q, exclude=None)
        else:
            j, coverage, lead = 0, 1.0, 1.0
        mem_id, text, source = self.rows[j]
        ids, null, start, pt = encode(q, text, self.vocab)
        best, nul, ans = predict(self.model, self.ptr, ids, null, start, pt)
        margin = best - nul
        took = time.time() - t0
        if REFUSAL:                                   # learned decision over three signals
            z = [(a - m) / sd for a, m, sd in zip([coverage, lead, margin], REFUSAL["mean"], REFUSAL["sd"])]
            knows = REFUSAL["weights"][0] + sum(w * x for w, x in zip(REFUSAL["weights"][1:], z)) > 0
        else:
            knows = margin > THRESHOLD
        if not knows or not ans:
            print(f"  I don't know.  (meaning covered {coverage:.0%}, answer confidence {margin:+.2f})")
            print(f"  Closest memory #{mem_id}: {text[:160]}...")
        else:
            print(f"  {ans}")
            print(f"  (from memory #{mem_id}, told by {source}; meaning covered {coverage:.0%}; confidence {margin:+.2f}; {took:.1f}s)")
            print(f"  memory: {text[:160]}...")

    def list(self) -> None:
        if not self.rows:
            print("  (no memories)")
        for mem_id, text, source in self.rows:
            print(f"  #{mem_id} [{source}] {text[:90]}{'...' if len(text) > 90 else ''}")


DEMO = [
    ("wikipedia", "The Amazon rainforest covers much of the Amazon basin of South America. The basin covers seven million "
     "square kilometres, of which five and a half million square kilometres are covered by the rainforest. The majority "
     "of the forest is contained within Brazil, with 60% of the rainforest, followed by Peru with 13%."),
    ("wikipedia", "Nikola Tesla was a Serbian-American inventor and electrical engineer. He is best known for his "
     "contributions to the design of the modern alternating current electricity supply system. Tesla emigrated to the "
     "United States in 1884 and worked for a short time at the Edison Machine Works in New York City."),
    ("wikipedia", "Lagos is the most populous city in Nigeria. Lagos was the national capital of Nigeria until December "
     "1991, when Abuja became the capital. The city is a major financial centre for all of Africa and its port is one "
     "of the busiest on the continent."),
]


def main() -> int:
    brain = Brain()
    print("\nMLM - JimsAI is ready. Type 'tell ...', 'ask ...', 'memories', 'forget N', 'demo' or 'quit'.\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        if cmd in ("quit", "exit"):
            break
        elif cmd == "tell" and rest:
            print(f"  Remembered ({brain.tell(rest)} memory chunk(s)).")
        elif cmd == "read" and rest:
            p = Path(rest.strip('"'))
            if p.exists():
                print(f"  Read {p.name}: {brain.tell(p.read_text(encoding='utf-8', errors='replace'), source=p.name)} chunk(s).")
            else:
                print(f"  I can't find {p}.")
        elif cmd == "ask" and rest:
            brain.ask(rest)
        elif cmd == "memories":
            brain.list()
        elif cmd == "forget" and rest.strip().lstrip("#").isdigit():
            print("  Forgotten." if brain.forget(int(rest.strip().lstrip("#"))) else "  No memory with that number.")
        elif cmd == "demo":
            for src, text in DEMO:
                brain.tell(text, source=src)
            print("  Loaded 3 Wikipedia paragraphs (Amazon rainforest, Nikola Tesla, Lagos). Try: ask which country has most of the amazon")
        else:
            print("  Commands: tell <text> | read <file> | ask <question> | memories | forget <number> | demo | quit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
