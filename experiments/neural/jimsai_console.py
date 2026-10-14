"""jimsai_console.py — talk to MLM - JimsAI: tell it things, ask in your own words, make it forget.

Everything here is a part already measured in this project:
  memory    your memories are rows in a small database file (brain.sqlite), like the cross-device brain
  find      the CLL concept layer picks the memory by meaning (any wording, any language it knows)
  answer    the schooled 10-layer brain + its answer pointer writes the answer ONLY from that memory
  refuse    below the calibrated confidence threshold it says "I don't know" and shows what it considered
  forget    deleting a memory removes it from the brain exactly

Just talk. The brain itself hears whether you are telling it something (it remembers), asking
(it answers) or asking it to do something - a head learned from conversation data and real
assistant requests (intent_head.py), not a word list.
Commands (a single word, or a word plus a number/path):
  why                  how it got its last answer (memory, meaning covered, confidence)
  undo                 take back the last thing it remembered (e.g. it mistook a question)
  read <file path>     remember a whole text file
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
BRAIN = Path(__import__("os").environ.get("JIMS_BRAIN", HERE / "data" / "brain.sqlite"))
POINTER = "pointer_school2_tune2"
_thr_file = L.CKPT / f"{POINTER}.threshold.json"   # set by calibrate_refusal.py on held-out questions
THRESHOLD = __import__("json").loads(_thr_file.read_text(encoding="utf-8"))["threshold"] if _thr_file.exists() else -4.262
_ref_file = L.CKPT / f"{POINTER}.refusal.json"     # learned "I don't know" decision (learned_refusal.py)
REFUSAL = __import__("json").loads(_ref_file.read_text(encoding="utf-8"))["model"] if _ref_file.exists() else None
_intent_file = L.CKPT / "intent_school2.pt"            # learned tell-vs-ask (intent_head.py)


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
        self.intent = torch.load(_intent_file, map_location="cpu") if _intent_file.exists() else None
        if self.intent:
            from intent_head import features
            self._features = features
            self.hearing, _, _ = load_checkpoint(L.CKPT / f"{self.intent['brain']}.pt")   # the head was learned on the untuned brain
            self.hearing.eval()
            self._head = torch.nn.Linear(self.intent["mean"].shape[0], len(self.intent.get("classes", [0])))
            self._head.load_state_dict(self.intent["head"])
        self.last_why = "Nothing asked yet."
        self.last_told: list[int] = []
        self.reindex()

    def hear(self, text: str) -> str:
        """tell / ask / do, from the learned head (intent_head.py)."""
        if not self.intent:
            return "ask" if text.rstrip().endswith("?") else "tell"
        x = (self._features(self.hearing, self.vocab, [text]) - self.intent["mean"]) / self.intent["sd"]
        with torch.no_grad():
            z = self._head(x)[0]
        return self.intent.get("classes", ["tell", "ask"])[int(z.argmax())] if z.numel() > 1 else ("ask" if z[0] > 0 else "tell")

    def reindex(self) -> None:
        self.rows = self.db.execute("SELECT id, text, source FROM memories ORDER BY id").fetchall()
        self.index = PL.ConceptIndex(self.shadow)
        for _, text, _ in self.rows:
            self.index.add(text)

    def tell(self, text: str, source: str = "you") -> int:
        parts = real_qa.chunks(text)
        self.last_told = []
        for p in parts:
            cur = self.db.execute("INSERT INTO memories (text, source, created) VALUES (?, ?, ?)", (p, source, time.time()))
            self.last_told.append(cur.lastrowid)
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
        self.last_why = (f"{'Refused' if not knows or not ans else 'Answered'}: closest memory #{mem_id} (told by {source}), "
                         f"meaning covered {coverage:.0%}, lead {lead:.2f}, answer confidence {margin:+.2f}, {took:.1f}s\n"
                         f"  memory: {text[:200]}{'...' if len(text) > 200 else ''}")
        print(f"  {ans}" if knows and ans else "  I don't know.")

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
    print("\nMLM - JimsAI is ready. Just talk: tell it things, ask it things. ('why', 'undo', 'memories', 'forget N', 'demo', 'quit')\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower().strip(",.:;!?")              # "ask, how old am i" works too
        rest = rest.strip()
        if cmd in ("quit", "exit"):
            break
        elif cmd == "why" and not rest:
            print(f"  {brain.last_why}")
        elif cmd == "undo" and not rest:
            gone = [m for m in brain.last_told if brain.forget(m)]
            brain.last_told = []
            print("  Taken back." if gone else "  Nothing to take back.")
        elif cmd == "read" and rest:
            p = Path(rest.strip('"'))
            if p.exists():
                print(f"  Read {p.name}: {brain.tell(p.read_text(encoding='utf-8', errors='replace'), source=p.name)} chunk(s).")
            else:
                print(f"  I can't find {p}.")
        elif cmd == "memories":
            brain.list()
        elif cmd == "forget" and rest.strip().lstrip("#").isdigit():
            print("  Forgotten." if brain.forget(int(rest.strip().lstrip("#"))) else "  No memory with that number.")
        elif cmd == "demo":
            for src, text in DEMO:
                brain.tell(text, source=src)
            print("  Loaded 3 Wikipedia paragraphs (Amazon rainforest, Nikola Tesla, Lagos). Try: ask which country has most of the amazon")
        elif (heard := brain.hear(line)) == "ask":
            brain.ask(line)
        elif heard == "do":
            print("  That sounds like something to do. I can't control devices or apps yet.")
        else:
            brain.tell(line)
            print("  Got it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
