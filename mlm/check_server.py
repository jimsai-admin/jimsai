"""check_server.py — the HTTP doorway end to end: accounts, roles, chat with trace, memories, admin.
Run: .venv/Scripts/python.exe -m mlm.check_server"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # runnable as a script (Kaggle)

import json
import os
import tempfile
from pathlib import Path

tmp = tempfile.mkdtemp()
os.environ["JIMS_MLM_DATA"] = tmp
from fastapi.testclient import TestClient  # noqa: E402

from mlm.server import app  # noqa: E402


def events(r) -> dict:
    out = {}
    for block in r.text.strip().split("\n\n"):
        ev = block.split("\n")[0][7:]
        out[ev] = json.loads(block.split("\n")[1][6:])
    return out


def main() -> int:
    c = TestClient(app)
    ok = True
    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name)
    check("no token -> 401", c.get("/api/threads").status_code == 401)
    owner = c.post("/api/auth/signup", json={"email": "aji@example.com", "name": "Aji", "password": "correct horse"}).json()
    check("first account is the owner", owner["user"]["role"] == "owner")
    check("weak password refused", c.post("/api/auth/signup", json={"email": "x@example.com", "password": "short"}).status_code == 400)
    tolu = c.post("/api/auth/signup", json={"email": "tolu@example.com", "name": "Tolu", "password": "another pass"}).json()
    check("second account is a member", tolu["user"]["role"] == "member")
    check("wrong password refused", c.post("/api/auth/signin", json={"email": "aji@example.com", "password": "nope nope"}).status_code == 401)
    H = {"Authorization": f"Bearer {owner['token']}"}
    T = {"Authorization": f"Bearer {tolu['token']}"}
    e = events(c.post("/api/chat", json={"text": "my sister tolu is a nurse at uch ibadan"}, headers=H))
    check("owner tells -> remembered", e["reply"]["meta"]["kind"] == "tell" and e["reply"]["meta"]["memory_ids"])
    tid = e["thread"]["id"]
    e = events(c.post("/api/chat", json={"text": "who is the president of france", "thread_id": tid}, headers=H))
    m = e["reply"]["meta"]
    # the invariant: an off-memory question is never answered FROM or WITH an unrelated personal memory
    # (it may say "I don't know", or give a general answer labelled as not from memory); owners see raw scores
    check("owner asks off-memory -> no unrelated memory used, with confidence + full trace",
          m["kind"] == "ask" and not m["memory_ids"] and "confidence" in m
          and any(("p_know" in s) or ("mean_token_probability" in s) for s in m["trace"]))
    e = events(c.post("/api/chat", json={"text": "what does my sister do"}, headers=T))
    check("another person's brain is separate (member knows nothing of the owner's sister)",
          e["reply"]["meta"]["kind"] != "ask" or not e["reply"]["meta"]["known"])
    check("member sees the trace without raw scores",
          "trace" in e["reply"]["meta"] and not any("p_know" in s for s in e["reply"]["meta"]["trace"]))
    check("member cannot read the base model", c.get("/api/base", headers=T).status_code == 403)
    check("member cannot manage users", c.get("/api/admin/users", headers=T).status_code == 403)
    check("owner reads the base model", c.get("/api/base", headers=H).status_code == 200)
    r = c.patch(f"/api/admin/users/{tolu['user']['id']}", json={"role": "engineer"}, headers=H)
    check("owner promotes member to engineer", r.status_code == 200 and r.json()["role"] == "engineer")
    check("engineer can now read the base model", c.get("/api/base", headers=T).status_code == 200)
    check("engineer still cannot manage users", c.get("/api/admin/users", headers=T).status_code == 403)
    mems = c.get("/api/memories", headers=H).json()
    check("forget works", c.delete(f"/api/memories/{mems[0]['id']}", headers=H).status_code == 200 and not c.get("/api/memories", headers=H).json())
    c.patch(f"/api/admin/users/{tolu['user']['id']}", json={"disabled": True}, headers=H)
    check("disabling ends the session", c.get("/api/threads", headers=T).status_code == 401)
    check("owner cannot demote themself", c.patch(f"/api/admin/users/{owner['user']['id']}", json={"role": "member"}, headers=H).status_code == 400)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
