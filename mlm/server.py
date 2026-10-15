"""server.py — the JimsAI backend: one HTTP doorway to each person's MLM brain.

Accounts (mlm/auth.py): sign up / sign in returns a token; every other call sends
`Authorization: Bearer <token>`. What a person may call depends on their role's permissions.

  POST   /api/auth/signup  {email, name, password}      first account becomes the owner
  POST   /api/auth/signin  {email, password}
  GET    /api/auth/me                                     account, role, permissions
  POST   /api/auth/signout-everywhere
  GET    /api/threads | POST /api/threads | PATCH, DELETE /api/threads/{id}      (chat)
  GET    /api/threads/{id}/messages                                              (chat)
  POST   /api/chat {text, thread_id?, device?}  -> server-sent events            (chat)
         thread / user / reply / done; each reply carries confidence + trace (trace.view),
         raw scores only with trace.full
  GET    /api/memories | POST /api/memories | DELETE /api/memories/{id}          (memory)
  GET    /api/base                      the shared base model and its measurements (base.read)
  GET    /api/admin/users | PATCH /api/admin/users/{id} {role?, disabled?}       (users.manage)
  GET    /api/health

Run: .venv/Scripts/python.exe -m uvicorn mlm.server:app --port 8000
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from mlm.auth import PERMISSIONS, ROLES, Auth, AuthError, public
from mlm.brain import CKPT, DATA, POINTER, Brain, Shared

app = FastAPI(title="JimsAI", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("JIMS_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"], allow_headers=["*"],
)
auth = Auth(DATA)
_brains: dict[int, Brain] = {}
_lock = threading.Lock()


@app.exception_handler(AuthError)
def _auth_error(_: Request, e: AuthError):
    return JSONResponse({"detail": e.message}, status_code=e.status)


def current_user(authorization: str | None = Header(None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError(401, "sign in first")
    return auth.verify(authorization.split(" ", 1)[1].strip())


def need(permission: str):
    def check(user: dict = Depends(current_user)) -> dict:
        if permission not in user["permissions"]:
            raise AuthError(403, f"your role ({user['role']}) does not allow: {PERMISSIONS[permission]}")
        return user
    return check


def brain(user: dict) -> Brain:
    with _lock:
        if user["id"] not in _brains:
            _brains[user["id"]] = Brain(f"u{user['id']}")
        return _brains[user["id"]]


# ── accounts ─────────────────────────────────────────────────────────────────────────────────
class SignUp(BaseModel):
    email: str
    name: str = ""
    password: str


class SignIn(BaseModel):
    email: str
    password: str


@app.post("/api/auth/signup")
def signup(body: SignUp) -> dict:
    user = auth.signup(body.email, body.name, body.password)
    return {"token": auth.token(user), "user": public(user)}


@app.post("/api/auth/signin")
def signin(body: SignIn) -> dict:
    user = auth.signin(body.email, body.password)
    return {"token": auth.token(user), "user": public(user)}


@app.get("/api/auth/me")
def me(user: dict = Depends(current_user)) -> dict:
    return {"user": public(user), "roles": ROLES, "permissions": PERMISSIONS}


@app.post("/api/auth/signout-everywhere")
def signout_everywhere(user: dict = Depends(current_user)) -> dict:
    auth.signout_everywhere(user["id"])
    return {"ok": True}


# ── conversations ────────────────────────────────────────────────────────────────────────────
class ChatIn(BaseModel):
    text: str
    thread_id: int | None = None
    device: str = ""


class TitleIn(BaseModel):
    title: str = "New chat"


RAW_KEYS = {"pointer_margin", "lead", "probabilities", "candidates", "rule", "p_know", "mean_token_probability", "tokens", "evidence_gain"}


def visible(meta: dict, user: dict) -> dict:
    """What of a reply's inner workings this person may see."""
    meta = dict(meta)
    if "trace.view" not in user["permissions"]:
        meta.pop("trace", None)
        meta.pop("confidence", None)
        meta["why"] = {}
    elif "trace.full" not in user["permissions"]:
        meta["trace"] = [{k: v for k, v in step.items() if k not in RAW_KEYS} for step in meta.get("trace", [])]
        meta["why"] = {k: v for k, v in meta.get("why", {}).items() if k in ("coverage", "ms_total")}
    if meta.get("parts"):
        meta["parts"] = [visible(x, user) for x in meta["parts"]]
    return meta


@app.on_event("startup")
def warm() -> None:
    threading.Thread(target=Shared.get, daemon=True).start()   # load the shared brains in the background


@app.get("/api/health")
def health() -> dict:
    # a preview build has not passed every product check yet; the interface says so
    return {"ok": True, "ready": Shared._inst is not None, "preview": os.environ.get("JIMS_MLM_PREVIEW", "") or None}


@app.get("/api/threads")
def threads(user: dict = Depends(need("chat"))) -> list[dict]:
    return brain(user).threads()


@app.post("/api/threads")
def new_thread(body: TitleIn, user: dict = Depends(need("chat"))) -> dict:
    b = brain(user)
    tid = b.new_thread(body.title)
    return next(t for t in b.threads() if t["id"] == tid)


@app.patch("/api/threads/{thread_id}")
def rename_thread(thread_id: int, body: TitleIn, user: dict = Depends(need("chat"))) -> dict:
    brain(user).rename_thread(thread_id, body.title.strip()[:120] or "New chat")
    return {"ok": True}


@app.delete("/api/threads/{thread_id}")
def delete_thread(thread_id: int, user: dict = Depends(need("chat"))) -> dict:
    brain(user).delete_thread(thread_id)
    return {"ok": True}


@app.get("/api/threads/{thread_id}/messages")
def messages(thread_id: int, user: dict = Depends(need("chat"))) -> list[dict]:
    out = brain(user).messages(thread_id)
    for m in out:
        if m["role"] == "assistant":
            m["meta"] = visible(m["meta"], user)
    return out


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/chat")
def chat(body: ChatIn, user: dict = Depends(need("chat"))):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "empty message")
    if len(text) > 20000:
        raise HTTPException(413, "message too long")
    b = brain(user)

    def run():
        tid = body.thread_id
        if tid is None or not any(t["id"] == tid for t in b.threads()):
            tid = b.new_thread(text[:60] + ("…" if len(text) > 60 else ""))
        title = next((t["title"] for t in b.threads() if t["id"] == tid), "New chat")
        yield _sse("thread", {"id": tid, "title": title})
        uid = b.add_message(tid, "user", text)
        yield _sse("user", {"id": uid, "role": "user", "text": text})
        # the reader writes its answer token by token; each token is sent the moment it exists
        import queue
        q: queue.Queue = queue.Queue()
        box: dict = {}

        def work():
            try:
                box["reply"] = b.handle(text, device=body.device, on_token=lambda t: q.put(("token", t)))
            except Exception as e:                   # surface the failure instead of hanging the stream
                box["error"] = repr(e)
            q.put(("end", None))

        threading.Thread(target=work, daemon=True).start()
        while True:
            kind, val = q.get()
            if kind == "end":
                break
            yield _sse("token", {"text": val})
        if "error" in box:
            yield _sse("error", {"detail": box["error"]})
            return
        reply = box["reply"].to_dict()
        mid = b.add_message(tid, "assistant", reply["text"], reply)
        yield _sse("reply", {"id": mid, "role": "assistant", "text": reply["text"], "meta": visible(reply, user)})
        yield _sse("done", {})

    return StreamingResponse(run(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ── memories ─────────────────────────────────────────────────────────────────────────────────
class MemoryIn(BaseModel):
    text: str


@app.get("/api/memories")
def memories(user: dict = Depends(need("memory"))) -> list[dict]:
    return brain(user).memories()


@app.post("/api/memories")
def remember(body: MemoryIn, user: dict = Depends(need("memory"))) -> dict:
    if not body.text.strip():
        raise HTTPException(400, "empty memory")
    return {"ids": brain(user).tell(body.text, device="web")}


@app.delete("/api/memories/{memory_id}")
def forget(memory_id: int, user: dict = Depends(need("memory"))) -> dict:
    if not brain(user).forget(memory_id):
        raise HTTPException(404, "no such memory")
    return {"ok": True}


# ── the shared base model ────────────────────────────────────────────────────────────────────
@app.get("/api/base")
def base(user: dict = Depends(need("base.read"))) -> dict:
    ck = torch.load(CKPT / f"{POINTER}.pt", map_location="cpu")
    base_ck = torch.load(CKPT / f"{ck['base']}.pt", map_location="cpu")
    cfg = base_ck.get("config", {})
    s = Shared.get()
    params = sum(p.numel() for p in s.base.parameters())
    files = {
        "hearing": "intent_head.json",
        "memory_finding": "locomo_recall.json",
    }
    results = {}
    for key, name in files.items():
        f = Path(__file__).resolve().parents[1] / "experiments" / "neural" / "results" / name
        if f.exists():
            results[key] = json.loads(f.read_text(encoding="utf-8"))
    from mlm.brain import PICKS
    if PICKS.get("evidence", {}).get("end_to_end_pick"):
        results["end_to_end"] = PICKS["evidence"]["end_to_end_pick"]       # LoCoMo find -> read -> decide
    ref_name = PICKS.get("refusal") or f"{POINTER}.word_vote.refusal.json"
    if (CKPT / ref_name).exists():
        refusal = json.loads((CKPT / ref_name).read_text(encoding="utf-8"))
        results["refusal"] = {k: v for k, v in refusal.items() if k != "model"}
    return {
        "name": ck["base"], "pointer": POINTER, "parameters": params, "config": cfg,
        "lifetime_words": base_ck.get("lifetime_words"), "grown_from": base_ck.get("grown_from"),
        "vocabulary": len(s.vocab), "measurements": results,
        "can_train": "base.train" in user["permissions"],
    }


# ── administration ───────────────────────────────────────────────────────────────────────────
class UserPatch(BaseModel):
    role: str | None = None
    disabled: bool | None = None


@app.get("/api/admin/users")
def admin_users(user: dict = Depends(need("users.manage"))) -> dict:
    return {"users": [public(u) for u in auth.users()], "roles": ROLES, "permissions": PERMISSIONS}


@app.patch("/api/admin/users/{uid}")
def admin_update(uid: int, body: UserPatch, user: dict = Depends(need("users.manage"))) -> dict:
    return public(auth.update(user, uid, role=body.role, disabled=body.disabled))
