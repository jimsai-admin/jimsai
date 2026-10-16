"""brain.py — MLM - JimsAI: one brain per person, behind tell / ask / forget / do.

Every part here was measured on its own first (experiments/neural); this file joins them:
  hear      tell / ask / do, a head learned from conversation + real assistant requests
            (intent_head.py; real queries vs web 91.6%, MASSIVE test 88.5%)
  remember  each memory is a row in the person's database (brain.sqlite) ...
  learn     ... AND is taught into the person's own personal rows of the neural brain, live, on
            CPU: a per-memory row delta (doc_rows_test.py: 3 steps, lr 0.3, summed in memory order)
  find      one vote per word through CLL meanings or the word itself (memory_index.py;
            LoCoMo 36.8% top-1, NQ 75%)
  answer    the schooled brain's answer pointer reads ONLY the memory it found
  refuse    a decision learned over meaning covered, lead and answer confidence, across memory
            stores of 1-300 (learned_refusal.py; balanced accuracy 0.921)
  forget    deletes the memory and rebuilds exactly the personal rows it touched from the
            remaining deltas: the brain is bit-identical to one that never learned it
Shared, read-only parts (brains, heads, the concept layer) load once per process; each person
has their own database and personal rows.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ROOT / "experiments" / "neural"
import sys  # noqa: E402

sys.path.insert(0, str(NEURAL))
import live_train as L  # noqa: E402
import paragraph_linked as PL  # noqa: E402
import real_qa  # noqa: E402
from answer_pointer import Pointer, encode, predict  # noqa: E402
from intent_head import features  # noqa: E402
from memlm import load_checkpoint  # noqa: E402
from memory_index import FusedIndex, MemoryIndex, background_df  # noqa: E402

CKPT = Path(os.environ.get("JIMS_MLM_CKPT", L.CKPT))
DATA = Path(os.environ.get("JIMS_MLM_DATA", ROOT / "data" / "mlm_users"))
# What runs is chosen by measurement (mlm/pick.py -> mlm/picks.json), never by date.
def _int8(model):
    """8-bit weights for the decoder's linear layers, one layer at a time so memory stays near the loaded size;
    embeddings and norms in float32 (a CPU without bfloat16 support emulates it slowly: 114-292 s per reply)."""
    # one scale per output channel: one scale per whole matrix let a few very large weights ruin the rest
    # (per-tensor int8 answered "I am I am I am ..." on Kaggle CPU, 2026-10-16)
    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic
    model.model.embed_tokens.float()
    model.model.norm.float()
    model.lm_head.float()
    for i in range(len(model.model.layers)):
        model.model.layers[i] = quantize_dynamic(model.model.layers[i].float(), {torch.nn.Linear: per_channel_dynamic_qconfig})
    return model


_PICKS_FILE = Path(os.environ.get("JIMS_MLM_PICKS") or Path(__file__).with_name("picks.json"))
PICKS = json.loads(_PICKS_FILE.read_text(encoding="utf-8")) if _PICKS_FILE.exists() else {}
POINTER = os.environ.get("JIMS_MLM_POINTER", PICKS.get("pointer", "pointer_school2_tune2"))
SPLITTER = PICKS.get("splitter")
FINDER = PICKS.get("finder", {"kind": "word_vote"})          # word_vote | fused (rule + learned finder)
_FUSED = FINDER.get("kind") in ("fused", "learned")
_EMBED = FINDER.get("kind") == "embed"                      # words + an open embedding model (finder_bench.py)
# The CLL concept layer is out of the answer path unless a pick asks for it: words-only finding
# scored the same (finder_ablation.py) and better end to end (e2e_locomo_words*.json)
_CONCEPTS = bool(FINDER.get("concept_layer", False))
REFUSAL_FILE = PICKS.get("refusal")                 # the "I don't know" model chosen end to end
VERIFIER = PICKS.get("verifier")                    # learned "will this be right?" (verify_head.py), if picked
CITE_MARGIN = float(PICKS.get("citation_margin", 0.0))   # measured by citation_margin.py; 0 until measured
CITE_MARGIN_ALL = float(PICKS.get("citation_margin_all", 0.0))   # same, for "did the memories in view shape this reply"
LLM = PICKS.get("llm")                              # pretrained reader trained to answer from memories (llm_ground_train.py)
WRITER = PICKS.get("writer")
# Live-learning strength, chosen on 30 turns of one LoCoMo conversation (dev only), measured in
# nats/word gained:      told    same person's other turns   general text
#   lr 0.3, 3 steps     +0.001   +0.001                      0.000   (the 2-layer brain's setting: does nothing here)
#   lr 100, 3 steps     +0.263   +0.176                      -0.024  (chosen)
#   lr 100, 10 steps    +0.514   +0.220                      -0.383  (damages general language)
LEARN_LR, LEARN_STEPS, LEARN_TOKENS = 100.0, 3, 128


@dataclass
class Reply:
    kind: str                       # "tell" | "ask" | "do" | "multi"
    text: str                       # what JimsAI says ("" when it refuses)
    known: bool = True              # False = "I don't know"
    memory_ids: list[int] = field(default_factory=list)   # memories used or created
    evidence: str = ""              # the memory it answered from
    why: dict = field(default_factory=dict)               # coverage, lead, confidence, ms
    confidence: float = 0.0         # 0-1: for an answer, how sure it is that it knows; else how sure it heard you
    trace: list = field(default_factory=list)             # every step it took: [{stage, detail..., ms}]
    parts: list = field(default_factory=list)             # kind "multi": one reply per request in the message

    def to_dict(self) -> dict:
        return asdict(self)


class Shared:
    """Read-only parts, loaded once per process and shared by every person's brain."""
    _inst: "Shared | None" = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "Shared":
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def __init__(self):
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.shadow = PL.cll() if _CONCEPTS else None
        self.bg = background_df()
        ck = torch.load(CKPT / f"{POINTER}.pt", map_location="cpu")
        # answering brain: the base brain with the pointer's tuned top layers
        self.answer, self.vocab, _ = load_checkpoint(CKPT / f"{ck['base']}.pt")
        if ck.get("tuned_brain"):
            self.answer.load_state_dict(ck["tuned_brain"])
        self.answer.cpu().eval()
        self.ptr = Pointer(self.answer.embed.weight.shape[1])
        self.ptr.load_state_dict(ck["pointer"])
        self.ptr.eval()
        # the untuned base brain: hearing (the head was learned on it) and personal rows
        # hearing is its own part (learned on the base brain it runs on), whatever brain answers
        intent = torch.load(CKPT / f"{PICKS.get('hearing', 'intent_school2')}.pt", map_location="cpu")
        import intent_head as _ih
        _ih.WINDOW = int(intent.get("window", 40))         # read as many words as this head was trained on
        self.base, _, _ = load_checkpoint(CKPT / f"{intent['brain']}.pt")
        self.base.cpu().eval()
        for brain in (self.answer, self.base):
            for p in brain.parameters():
                p.requires_grad_(False)                  # shared brains never change; only personal rows learn
        self.intent_classes = intent.get("classes", ["tell", "ask"])
        self.intent_mean, self.intent_sd = intent["mean"], intent["sd"]
        self.intent_head = torch.nn.Linear(intent["mean"].shape[0], len(self.intent_classes))
        self.intent_head.load_state_dict(intent["head"])
        default_ref = f"{POINTER}.{('fused' if _FUSED else 'word_vote') if _CONCEPTS else ('fusedwords' if _FUSED else 'words')}.refusal.json"
        ref = json.loads((CKPT / (REFUSAL_FILE or default_ref)).read_text(encoding="utf-8"))
        self.finder = None
        if _FUSED:
            from dense_finder import load_finder
            self.finder = load_finder(FINDER["checkpoint"])
            self.finder_weight = float(FINDER.get("fusion_weight", 0.5))
            self.vec_cache: dict = {}
        elif _EMBED:
            from memory_index import EmbedFinder
            self.finder = EmbedFinder(FINDER["model"], FINDER.get("query_prefix", ""), FINDER.get("memory_prefix", ""))
            self.finder_weight = float(FINDER.get("fusion_weight", 0.5))
            self.vec_cache = {}
            self.about = torch.load(CKPT / FINDER["about_head"], map_location="cpu") if FINDER.get("about_head") else None
        self.refusal = ref["model"]
        self.writer = None
        if WRITER and (CKPT / f"{WRITER}.pt").exists():
            wk = torch.load(CKPT / f"{WRITER}.pt", map_location="cpu")
            wm, _, _ = load_checkpoint(CKPT / f"{wk['base']}.pt")
            wm.load_state_dict(wk["tuned_brain"])
            wm.cpu().eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            inv = {i: w for w, i in self.vocab.items()}
            common = {i for w, i in self.vocab.items() if i < wk["common"] + 3 and w != L.UNK}
            self.writer = (wm, inv, common)
        self.llm = None
        if LLM:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = Path(os.environ.get("JIMS_MLM_LLM", "")) if os.environ.get("JIMS_MLM_LLM") else CKPT / LLM["path"]
            if not path.exists():                          # on Kaggle the model arrives as an earlier run's output
                import glob as _glob
                hits = (_glob.glob(f"/kaggle/working/{LLM['path']}/config.json")
                        or _glob.glob(f"/kaggle/input/**/{LLM['path']}/config.json", recursive=True))
                path = Path(hits[0]).parent if hits else path
            self.llm_tok = AutoTokenizer.from_pretrained(path)
            if self.llm_tok.pad_token is None:
                self.llm_tok.pad_token = self.llm_tok.eos_token
            # bigger readers sit in bfloat16 on a CPU (half the memory: a 1.7B model needs ~3.4 GB instead of ~7 GB)
            dtype = getattr(torch, os.environ.get("JIMS_MLM_LLM_DTYPE", "bfloat16" if "1b7" in str(path) else "float32"))
            self.llm = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).eval()
            if os.environ.get("JIMS_MLM_LLM_QUANT", LLM.get("quant", "")) == "int8":
                self.llm = _int8(self.llm)
            import grow_rows                                  # rows grown onto a frozen base (after any int8 step)
            self.llm_rows = len(grow_rows.maybe_attach(self.llm, str(path)))
            self.llm_dated = bool(LLM.get("dated", False))  # trained with memory dates: show them the same way
            self.llm_k = int(LLM.get("k", 5))
        self.verifier = None
        if VERIFIER and (CKPT / f"{VERIFIER}.pt").exists():
            from verify_head import Verifier
            vk = torch.load(CKPT / f"{VERIFIER}.pt", map_location="cpu")
            vb, _, _ = load_checkpoint(CKPT / f"{vk['base']}.pt")
            vb.load_state_dict(vk["tuned_brain"])
            v = Verifier(vb.cpu())
            v.head.load_state_dict(vk["head"])
            for p in v.parameters():
                p.requires_grad_(False)
            self.verifier = v.eval()
        self.splitter = None
        if SPLITTER and (CKPT / f"{SPLITTER}.pt").exists():
            sp = torch.load(CKPT / f"{SPLITTER}.pt", map_location="cpu")
            head = torch.nn.Linear(sp["mean"].shape[0], 1)
            head.load_state_dict(sp["head"])
            self.splitter = (head, sp["mean"], sp["sd"])
        self.lock = threading.Lock()            # the brains are shared: one forward pass at a time

    def hear(self, text: str) -> tuple[str, dict[str, float]]:
        """(tell | ask | do, probability of each)."""
        with self.lock, torch.no_grad():
            x = (features(self.base, self.vocab, [text]) - self.intent_mean) / self.intent_sd
            p = torch.softmax(self.intent_head(x)[0], 0)
        probs = {c: round(float(v), 3) for c, v in zip(self.intent_classes, p)}
        return max(probs, key=probs.get), probs

    def write(self, question: str, answer: str, memory: str) -> tuple[str, bool]:
        """(sentence, fell_back): the answer said in a sentence, words only from the question, the
        memory, the answer and grammar words (reply_writer.py)."""
        if not self.writer:
            return answer, True
        from reply_writer import write
        wm, inv, common = self.writer
        with self.lock:
            sent, fell = write(wm, self.vocab, inv, question, answer, memory, common)
        if fell:
            return answer, True
        sent = sent.strip()
        return (sent[:1].upper() + sent[1:]).replace(" .", ".").replace(" ,", ",").replace(" ?", "?"), False

    def split(self, text: str) -> list[str]:
        """A message cut into the separate requests in it (multi_intent.py); one part if no splitter."""
        if not self.splitter:
            return [text]
        head, mu, sd = self.splitter
        words = L.tokenize(text)
        if len(words) < 4:
            return [text]
        with self.lock, torch.no_grad():
            ids = torch.tensor([[self.vocab[L.BOS]] + [self.vocab.get(w, self.vocab[L.UNK]) for w in words]])
            p = torch.sigmoid(head((self.base.hidden(ids)[0, 1:].float() - mu) / sd)[:, 0]).tolist()
        cuts = [i for i in range(1, len(words)) if p[i] > 0.5]
        if not cuts:
            return [text]
        # cut the ORIGINAL text at the matching word positions, keeping its case and punctuation
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        tok_at, k = [], 0
        for a, b in spans:
            for _ in L.tokenize(text[a:b]):
                tok_at.append(a)
                k += 1
        if len(tok_at) != len(words):
            return [text]
        bounds = [0] + [tok_at[c] for c in cuts] + [len(text)]
        parts = [text[bounds[i]:bounds[i + 1]].strip(" ,;") for i in range(len(bounds) - 1)]
        return [x for x in parts if x] or [text]

    def p_know(self, coverage: float, lead: float, margin: float) -> float:
        """Probability that the found memory really answers the question (learned refusal)."""
        r = self.refusal
        z = [(a - m) / s for a, m, s in zip([coverage, lead, margin], r["mean"], r["sd"])]
        logit = r["weights"][0] + sum(w * x for w, x in zip(r["weights"][1:], z))
        return 1 / (1 + math.exp(-max(min(logit, 30), -30)))


def original_span(answer_tokens: str, memory: str) -> str:
    """The answer as written in the memory (case, punctuation), not the brain's lowercase tokens."""
    toks = answer_tokens.split()
    if not toks:
        return ""
    m = re.search(r"\W*".join(re.escape(t) for t in toks), memory, flags=re.IGNORECASE)
    return m.group(0) if m else answer_tokens


def _tensor_blob(t: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    torch.save(t, buf)
    return buf.getvalue()


def _blob_tensor(b: bytes) -> torch.Tensor:
    return torch.load(io.BytesIO(b), map_location="cpu")


class Brain:
    """One person's brain: their memories (rows in brain.sqlite) + their personal neural rows."""

    def __init__(self, user: str = "me", data_dir: Path | None = None):
        self.s = Shared.get()
        self.user = re.sub(r"[^A-Za-z0-9_.-]", "_", user)
        self.dir = (data_dir or DATA) / self.user
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.dir / "brain.sqlite", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, text TEXT NOT NULL, source TEXT,
                device TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS deltas (memory_id INTEGER PRIMARY KEY, rows BLOB, vals BLOB);
            CREATE TABLE IF NOT EXISTS threads (id INTEGER PRIMARY KEY, title TEXT, created REAL, updated REAL);
            CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, thread_id INTEGER, role TEXT, text TEXT,
                meta TEXT, created REAL);
        """)
        self.db.commit()
        self.lock = threading.RLock()
        n_rows, d = self.s.base.memory.n_rows, self.s.base.embed.weight.shape[1]
        self.personal = torch.zeros(n_rows, d)              # this person's rows (sum of deltas)
        for mid, rows, vals in self.db.execute("SELECT memory_id, rows, vals FROM deltas ORDER BY memory_id"):
            self.personal.index_add_(0, _blob_tensor(rows), _blob_tensor(vals).float())
        self._reindex()

    # ── memories ────────────────────────────────────────────────────────────────────────────
    def _reindex(self) -> None:
        self.rows = self.db.execute("SELECT id, text, source, device, created FROM memories ORDER BY id").fetchall()
        if self.s.finder is not None:
            self.index = FusedIndex(self.s.shadow, self.s.finder, self.s.vocab, self.s.finder_weight,
                                    self.s.bg, self.s.vec_cache)
        else:
            self.index = MemoryIndex(self.s.shadow, self.s.bg)
        for r in self.rows:
            self.index.add(r[1])

    def memories(self) -> list[dict]:
        return [{"id": i, "text": t, "source": s, "device": d, "created": c} for i, t, s, d, c in self.rows]

    def tell(self, text: str, source: str = "you", device: str = "") -> list[int]:
        """Remember (database row) and learn (personal rows), one memory per ~200-word chunk."""
        ids = []
        with self.lock:
            for part in real_qa.chunks(text.strip()):
                cur = self.db.execute("INSERT INTO memories (text, source, device, created) VALUES (?, ?, ?, ?)",
                                      (part, source, device, time.time()))
                mid = cur.lastrowid
                rows, delta = self._learn(part)
                self.db.execute("INSERT INTO deltas (memory_id, rows, vals) VALUES (?, ?, ?)",
                                (mid, _tensor_blob(rows), _tensor_blob(delta.half())))
                self.personal.index_add_(0, rows, delta.half().float())
                ids.append(mid)
            self.db.commit()
            self._reindex()
        return ids

    def _learn(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """A row delta trained on this memory alone, from zero, against the frozen base brain.
        Which rows fire never depends on personal values, so the delta is fixed per memory."""
        m = self.s.base.memory
        with self.s.lock:
            m.add_personal()
            W = m.personal.weight
            ids = torch.tensor(L.encode(text, self.s.vocab)[:LEARN_TOKENS])[None]
            try:
                # Only the memory rows learn and the memory block is the last block, so everything
                # before its rows is the same on every step: compute it once (memlm.before_memory),
                # then each step runs only rows -> norm -> output. Same deltas, much less work.
                resid, mm = self.s.base.before_memory(ids)
                with torch.no_grad():
                    m(mm)
                rows = m.last_rows.reshape(-1).unique()
                resid, mm, targets = resid[:, :-1], mm[:, :-1], ids[:, 1:]
                for _ in range(LEARN_STEPS):
                    loss = self.s.base.loss_after_memory(resid, mm, targets)
                    loss.backward()
                    g = W.grad.coalesce()
                    with torch.no_grad():
                        W.index_add_(0, g.indices()[0], -LEARN_LR * g.values())
                    W.grad = None
                delta = W.detach()[rows].clone()
            finally:
                m.drop_personal()
        return rows, delta

    def forget(self, memory_id: int) -> bool:
        """Delete the memory and exactly undo its learning: the rows it touched are rebuilt from
        the remaining deltas in memory order (the same order the table was built in)."""
        with self.lock:
            got = self.db.execute("SELECT rows FROM deltas WHERE memory_id = ?", (memory_id,)).fetchone()
            n = self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,)).rowcount
            self.db.execute("DELETE FROM deltas WHERE memory_id = ?", (memory_id,))
            self.db.commit()
            if got:
                touched = _blob_tensor(got[0])
                sel = torch.zeros(self.personal.shape[0], dtype=torch.bool)
                sel[touched] = True
                acc = torch.zeros_like(self.personal)
                for rows, vals in self.db.execute("SELECT rows, vals FROM deltas ORDER BY memory_id"):
                    r, v = _blob_tensor(rows), _blob_tensor(vals).float()
                    keep = sel[r]
                    if keep.any():
                        acc.index_add_(0, r[keep], v[keep])
                self.personal[touched] = acc[touched]
            self._reindex()
        return n > 0

    def rebuilt_personal(self) -> torch.Tensor:
        """The personal rows built from scratch from the current deltas (for the exactness check)."""
        P = torch.zeros_like(self.personal)
        for rows, vals in self.db.execute("SELECT rows, vals FROM deltas ORDER BY memory_id"):
            P.index_add_(0, _blob_tensor(rows), _blob_tensor(vals).float())
        return P

    def familiarity(self, text: str) -> float:
        """How much better the brain predicts `text` with this person's rows than without
        (nats per word): learned familiarity, independent of the text lookup."""
        m = self.s.base.memory
        ids = torch.tensor(L.encode(text, self.s.vocab)[:LEARN_TOKENS])[None]
        with self.s.lock, torch.no_grad():
            plain = float(self.s.base.loss(ids))
            m.add_personal()
            m.personal.weight.data.copy_(self.personal)
            try:
                mine = float(self.s.base.loss(ids))
            finally:
                m.drop_personal()
        return plain - mine

    # ── asking ──────────────────────────────────────────────────────────────────────────────
    def _share(self, score: float, k: int) -> float:
        """Share of the question's meaning found in memory k (the rule's vote; for the fused finder
        the ranking score is a z-score, so the share is read from the rule's part)."""
        wv = getattr(self.index, "_wv", None)
        return float(wv[k]) / self.index.total if wv is not None else score / self.index.total

    def ask(self, question: str, trace: list | None = None) -> Reply:
        trace = trace if trace is not None else []
        t0 = time.time()
        if not self.rows:
            trace.append({"stage": "find", "detail": "no memories yet", "ms": 0})
            return Reply("ask", "", known=False, why={"reason": "no memories yet"}, trace=trace)
        ranked = self.index.rank(question)
        j, coverage, lead = self.index.best(question)
        trace.append({"stage": "find", "ms": round(1000 * (time.time() - t0)),
                      "candidates": [{"memory": self.rows[k][0], "text": self.rows[k][1][:120],
                                      "matched": round(self._share(sc, k), 3)} for sc, k in ranked[:3]],
                      "coverage": round(coverage, 3), "lead": round(lead, 3)})
        mem_id, text = self.rows[j][0], self.rows[j][1]
        t1 = time.time()
        ids, null, start, pt = encode(question, text, self.s.vocab)
        with self.s.lock:
            best, nul, ans = predict(self.s.answer, self.s.ptr, ids, null, start, pt)
        margin = best - nul
        trace.append({"stage": "read", "ms": round(1000 * (time.time() - t1)), "memory": mem_id,
                      "span": original_span(ans, text), "pointer_margin": round(margin, 2)})
        t2 = time.time()
        if self.s.verifier is not None and ans:
            # the brain reads the question, the memory it chose and its own answer, and judges it
            with self.s.lock, torch.no_grad():
                p = float(torch.sigmoid(self.s.verifier([{"q": question, "memory": text, "answer": ans}], self.s.vocab))[0])
            how = "the brain judged its own answer (question + memory + answer)"
        else:
            p = self.s.p_know(coverage, lead, margin)
            how = "learned from meaning covered, lead and answer confidence"
        known = bool(ans) and p > 0.5
        trace.append({"stage": "decide", "ms": round(1000 * (time.time() - t2)), "p_know": round(p, 3), "answered": known,
                      "rule": f"answer when the probability it is right is above 0.5 ({how})"})
        why = {"coverage": round(coverage, 3), "lead": round(lead, 3), "confidence": round(margin, 2),
               "closest_memory": mem_id, "ms": round(1000 * (time.time() - t0))}
        said = original_span(ans, text) if known else ""
        if known and self.s.writer:
            t2 = time.time()
            sent, fell = self.s.write(question, said, text)
            trace.append({"stage": "write", "ms": round(1000 * (time.time() - t2)),
                          "detail": "kept the plain answer" if fell else "said it in a sentence of its own"})
            said = sent
        reply = Reply("ask", said, known=known, memory_ids=[mem_id],
                      evidence=text, why=why, confidence=round(p, 3), trace=trace)
        return reply

    def ask_llm(self, question: str, trace: list, on_token=None) -> Reply:
        """Find the top memories, let the pretrained reader answer from them (citing [n]) or say
        "I don't know"; tokens stream to on_token as they are written."""
        import threading as _th
        from llm_reader import SYSTEM
        t0 = time.time()
        ranked = self.index.rank(question)[: self.s.llm_k] if self.rows else []
        # relevance gate (gate_bench.py): a memory is shown only if it is close enough to the question; a
        # general question shows none ("What is 2 + 7?" read a stranger's memory with numbers and said 19)
        # does the question ask about the person at all? (about_head.py, learned) - a general question is
        # answered with no memories in view, as a person adds 2 + 7 without searching their memories
        about = getattr(self.s, "about", None)
        if about is not None and ranked and getattr(self.index, "_q", None) is not None:
            n, ws = int(about.get("window", 0)), question.split()
            parts = [" ".join(ws[j:j + n]) for j in range(0, max(1, len(ws) - n + 1), max(1, n // 2))] if n and len(ws) > n else []
            vecs = torch.cat([self.index._q.float()[None]] + ([self.s.finder.encode(parts, None, "question").float()] if parts else []))
            p_about = float(torch.sigmoid(vecs @ about["w"] + about["b"]).max())     # the most personal part counts
            trace.append({"stage": "about", "ms": 0, "about_you_probability": round(p_about, 3),
                          "detail": "memories are shown only to questions about you (learned from data)"})
            if p_about < 0.5:
                ranked = []
        if FINDER.get("gate") is not None and getattr(self.index, "_dn", None) is not None:
            ranked = [(sc, k) for sc, k in ranked if float(self.index._dn[k]) >= float(FINDER["gate"])]
        top = [k for _, k in ranked]
        trace.append({"stage": "find", "ms": round(1000 * (time.time() - t0)),
                      "candidates": [{"memory": self.rows[k][0], "text": self.rows[k][1][:120],
                                      "matched": round(self._share(sc, k), 3)} for sc, k in ranked]})
        asked, shown = question, [self.rows[k][1][:500] for k in top]
        if self.s.llm_dated:
            from lme import dated
            day = lambda t: time.strftime("%Y/%m/%d", time.localtime(t)) if t else ""
            asked, shown = dated(question, shown, [day(self.rows[k][4]) for k in top], day(time.time()))
        listed = "\n".join(f"[{i + 1}] {m}" for i, m in enumerate(shown)) or "(no memories)"
        tok = self.s.llm_tok
        prompt = tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": f"Memories:\n{listed}\n\nQuestion: {asked}"}],
                                         tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt")
        t1 = time.time()
        kw = dict(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id,
                  output_scores=True, return_dict_in_generate=True)
        if on_token is None:
            with self.s.lock, torch.no_grad():
                out = self.s.llm.generate(**kw)
        else:
            from transformers import TextIteratorStreamer
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            box = {}
            def run():
                with self.s.lock, torch.no_grad():
                    box["out"] = self.s.llm.generate(**kw, streamer=streamer)
            th = _th.Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                if piece:
                    on_token(piece)
            th.join()
            out = box["out"]
        new = out.sequences[0][enc["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True).strip()
        probs = [float(torch.softmax(sc[0].float(), -1)[t]) for sc, t in zip(out.scores, new)]
        conf = sum(probs) / max(len(probs), 1)
        refused = text.lower().startswith(("i don't know", "i dont know"))
        cited = [top[int(n) - 1] for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(top)]
        cited = list(dict.fromkeys(cited))
        answer = re.sub(r"\s*\[\d+\]", "", text).strip()
        # the model checks its own citations: a memory it cannot back as holding the answer is dropped
        # (the reader sometimes attached a memory to a general answer like "2 + 7 = 9")
        # every answer is checked, cited or not: a reply that drew on memories without citing them (a story
        # about "a young boy named Ajibewa Irekanmi, 23" labelled general knowledge, owner's app 2026-10-16) is
        # labelled with the memories that made it more likely; the margin is measured (citation_margin.py)
        dropped, used_uncited = [], []
        if not refused and top:
            from llm_reader import answer_gain, citation_gain
            tc = time.time()
            with self.s.lock, torch.no_grad():
                g_all = None if cited else answer_gain(self.s.llm, tok, asked, answer, listed)
                check = cited if cited else (top if g_all > CITE_MARGIN_ALL else [])
                gain = {k: citation_gain(self.s.llm, tok, asked, answer, shown[top.index(k)]) for k in check}
            dropped = [k for k in cited if gain[k] <= CITE_MARGIN]
            if cited:
                cited = [k for k in cited if gain[k] > CITE_MARGIN]
            else:
                used_uncited = cited = [k for k in check if gain[k] > CITE_MARGIN]
            trace.append({"stage": "check", "ms": round(1000 * (time.time() - tc)),
                          "detail": "a memory counts as evidence only if it makes the answer more likely than no "
                                    f"memory by more than {CITE_MARGIN} (measured margin)",
                          "all_memories_gain": None if g_all is None else round(g_all, 3),
                          "evidence_gain": {str(self.rows[k][0]): round(v, 3) for k, v in gain.items()},
                          "dropped_memories": [self.rows[k][0] for k in dropped],
                          "used_without_citing": [self.rows[k][0] for k in used_uncited]})
        source = "memory" if cited else ("none" if refused else "general")
        trace.append({"stage": "write", "ms": round(1000 * (time.time() - t1)), "detail": text[:300],
                      "tokens": len(new), "mean_token_probability": round(conf, 3)})
        trace.append({"stage": "decide", "ms": 0, "answered": not refused, "source": source,
                      "cited_memories": [self.rows[k][0] for k in cited],
                      "rule": "the reader was trained to answer from memories with a citation, answer general tasks "
                              "without one, or say I don't know"})
        evidence = "\n\n".join(self.rows[k][1] for k in cited)
        r = Reply("ask", "" if refused else answer, known=not refused,
                  memory_ids=[self.rows[k][0] for k in cited], evidence=evidence, confidence=round(conf, 3), trace=trace,
                  why={"source": source})
        return r

    def handle(self, message: str, device: str = "", on_token=None) -> Reply:
        """Split the message into its requests (if it holds several), then hear and do each one."""
        t0 = time.time()
        parts = self.s.split(message)
        if len(parts) == 1:
            return self.handle_one(message, device, on_token)
        replies = [self.handle_one(x, device) for x in parts]
        return Reply("multi", "", known=all(r.known for r in replies),
                     memory_ids=[m for r in replies for m in r.memory_ids],
                     confidence=min(r.confidence for r in replies),
                     trace=[{"stage": "split", "ms": round(1000 * (time.time() - t0)), "parts": parts}],
                     why={"ms_total": round(1000 * (time.time() - t0))},
                     parts=[{"said": x, **r.to_dict()} for x, r in zip(parts, replies)])

    def handle_one(self, message: str, device: str = "", on_token=None) -> Reply:
        """Hear what the person means and do it; every step goes into the reply's trace."""
        t0 = time.time()
        kind, probs = self.s.hear(message)
        trace = [{"stage": "hear", "ms": round(1000 * (time.time() - t0)), "heard": kind, "probabilities": probs}]
        if kind == "ask":
            with self.lock:                                   # never read the index while a tell rebuilds it
                reply = self.ask_llm(message, trace, on_token) if self.s.llm is not None else self.ask(message, trace)
        elif kind == "do":
            trace.append({"stage": "do", "ms": 0, "detail": "device and app control is not built yet"})
            reply = Reply("do", "", known=False, why={"reason": "device and app control is not built yet"},
                          confidence=probs[kind], trace=trace)
        else:
            t1 = time.time()
            ids = self.tell(message, device=device)
            trace.append({"stage": "remember", "ms": round(1000 * (time.time() - t1)), "memories": ids,
                          "detail": f"stored and learned into personal rows (lr {LEARN_LR:g}, {LEARN_STEPS} steps)"})
            reply = Reply("tell", "", memory_ids=ids, confidence=probs[kind], trace=trace)
        reply.why["ms_total"] = round(1000 * (time.time() - t0))
        return reply

    # ── conversations ───────────────────────────────────────────────────────────────────────
    def threads(self) -> list[dict]:
        with self.lock:
            return [{"id": i, "title": t, "created": c, "updated": u}
                    for i, t, c, u in self.db.execute("SELECT id, title, created, updated FROM threads ORDER BY updated DESC")]

    def new_thread(self, title: str = "New chat") -> int:
        with self.lock:
            now = time.time()
            cur = self.db.execute("INSERT INTO threads (title, created, updated) VALUES (?, ?, ?)", (title, now, now))
            self.db.commit()
            return cur.lastrowid

    def delete_thread(self, thread_id: int) -> None:
        with self.lock:
            self.db.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            self.db.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            self.db.commit()

    def rename_thread(self, thread_id: int, title: str) -> None:
        with self.lock:
            self.db.execute("UPDATE threads SET title = ? WHERE id = ?", (title, thread_id))
            self.db.commit()

    def messages(self, thread_id: int) -> list[dict]:
        with self.lock:
            return [{"id": i, "role": r, "text": t, "meta": json.loads(m or "{}"), "created": c}
                    for i, r, t, m, c in self.db.execute(
                        "SELECT id, role, text, meta, created FROM messages WHERE thread_id = ? ORDER BY id", (thread_id,))]

    def add_message(self, thread_id: int, role: str, text: str, meta: dict | None = None) -> int:
        with self.lock:
            now = time.time()
            cur = self.db.execute("INSERT INTO messages (thread_id, role, text, meta, created) VALUES (?, ?, ?, ?, ?)",
                                  (thread_id, role, text, json.dumps(meta or {}), now))
            self.db.execute("UPDATE threads SET updated = ? WHERE id = ?", (now, thread_id))
            self.db.commit()
            return cur.lastrowid

