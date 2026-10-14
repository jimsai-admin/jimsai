"""auth.py — accounts, roles and permissions for JimsAI.

Every person has their own brain; what they may see and do comes from their role:

  member    chat with their own brain, manage their own memories, see confidence + trace of
            their own replies
  engineer  + the full trace (raw scores), read the shared base model, train / evaluate it
  admin     + manage users and assign roles (not owner)
  owner     everything; the first account created becomes the owner

Passwords: scrypt (stdlib hashlib) with a per-user salt. Sessions: HMAC-SHA256 signed tokens
with an expiry; the secret comes from JIMS_AUTH_SECRET or is generated once into the data
directory. Roles and permissions are data (ROLES below), so a new role is one line.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

PERMISSIONS = {
    "chat": "talk to your own brain",
    "memory": "see, add and forget your own memories",
    "trace.view": "see confidence and the steps behind each reply",
    "trace.full": "see raw scores inside the trace",
    "base.read": "see the shared base model and its measurements",
    "base.train": "train and evaluate the shared base model",
    "users.manage": "manage accounts and assign roles",
}
ROLES = {
    "member": ["chat", "memory", "trace.view"],
    "engineer": ["chat", "memory", "trace.view", "trace.full", "base.read", "base.train"],
    "admin": ["chat", "memory", "trace.view", "trace.full", "base.read", "base.train", "users.manage"],
    "owner": list(PERMISSIONS),
}
TOKEN_TTL = 30 * 24 * 3600
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class Auth:
    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(data_dir / "_auth.sqlite", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT,
                pw TEXT NOT NULL, role TEXT NOT NULL, disabled INTEGER DEFAULT 0, created REAL, token_version INTEGER DEFAULT 0);
        """)
        self.db.commit()
        self.lock = threading.RLock()                      # one connection, many request threads
        secret = os.environ.get("JIMS_AUTH_SECRET")
        if not secret:
            f = data_dir / "_auth_secret"
            if not f.exists():
                f.write_text(secrets.token_urlsafe(48), encoding="utf-8")
                try:
                    os.chmod(f, 0o600)
                except OSError:
                    pass
            secret = f.read_text(encoding="utf-8").strip()
        self.secret = secret.encode()

    # ── passwords ──
    @staticmethod
    def _hash(password: str, salt: bytes | None = None) -> str:
        salt = salt or secrets.token_bytes(16)
        h = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
        return f"scrypt${_b64(salt)}${_b64(h)}"

    def _check(self, password: str, stored: str) -> bool:
        _, salt, _h = stored.split("$")
        return hmac.compare_digest(self._hash(password, _unb64(salt)), stored)

    # ── tokens ──
    def token(self, user: dict) -> str:
        body = _b64(json.dumps({"uid": user["id"], "v": user["token_version"], "exp": int(time.time()) + TOKEN_TTL}).encode())
        sig = _b64(hmac.new(self.secret, body.encode(), hashlib.sha256).digest())
        return f"{body}.{sig}"

    def verify(self, token: str) -> dict:
        try:
            body, sig = token.split(".")
            good = _b64(hmac.new(self.secret, body.encode(), hashlib.sha256).digest())
            if not hmac.compare_digest(sig, good):
                raise ValueError
            claims = json.loads(_unb64(body))
        except Exception:
            raise AuthError(401, "invalid session")
        if claims["exp"] < time.time():
            raise AuthError(401, "session expired")
        user = self.get(claims["uid"])
        if not user or user["disabled"] or user["token_version"] != claims["v"]:
            raise AuthError(401, "session no longer valid")
        return user

    # ── users ──
    def _row(self, r) -> dict | None:
        if not r:
            return None
        uid, email, name, role, disabled, created, tv = r
        return {"id": uid, "email": email, "name": name, "role": role, "disabled": bool(disabled), "created": created,
                "token_version": tv, "permissions": ROLES.get(role, [])}

    def get(self, uid: int) -> dict | None:
        with self.lock:
            return self._row(self.db.execute(
                "SELECT id, email, name, role, disabled, created, token_version FROM users WHERE id = ?", (uid,)).fetchone())

    def users(self) -> list[dict]:
        with self.lock:
            return [self._row(r) for r in self.db.execute(
                "SELECT id, email, name, role, disabled, created, token_version FROM users ORDER BY id")]

    def signup(self, email: str, name: str, password: str) -> dict:
        email = email.strip().lower()
        if not _EMAIL.match(email):
            raise AuthError(400, "enter a valid email address")
        if len(password) < 8:
            raise AuthError(400, "password must be at least 8 characters")
        with self.lock:
            first = self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
            try:
                cur = self.db.execute("INSERT INTO users (email, name, pw, role, created) VALUES (?, ?, ?, ?, ?)",
                                      (email, name.strip()[:80] or email.split("@")[0], self._hash(password),
                                       "owner" if first else "member", time.time()))
            except sqlite3.IntegrityError:
                raise AuthError(409, "an account with this email already exists")
            self.db.commit()
        return self.get(cur.lastrowid)

    def signin(self, email: str, password: str) -> dict:
        with self.lock:
            r = self.db.execute("SELECT id, pw, disabled FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        # the slow password check runs outside the lock so other requests are not held up
        if not r or not self._check(password, r[1]):
            time.sleep(0.3)                                      # slow down guessing
            raise AuthError(401, "wrong email or password")
        if r[2]:
            raise AuthError(403, "this account is disabled")
        return self.get(r[0])

    def update(self, actor: dict, uid: int, role: str | None = None, disabled: bool | None = None) -> dict:
        with self.lock:
            target = self.get(uid)
            if not target:
                raise AuthError(404, "no such user")
            if role is not None:
                if role not in ROLES:
                    raise AuthError(400, f"unknown role {role}")
                if (role == "owner" or target["role"] == "owner") and actor["role"] != "owner":
                    raise AuthError(403, "only the owner can grant or remove ownership")
                if target["id"] == actor["id"] and role != actor["role"]:
                    raise AuthError(400, "you cannot change your own role")
                self.db.execute("UPDATE users SET role = ? WHERE id = ?", (role, uid))
            if disabled is not None:
                if target["id"] == actor["id"]:
                    raise AuthError(400, "you cannot disable yourself")
                if target["role"] == "owner" and actor["role"] != "owner":
                    raise AuthError(403, "only the owner can disable the owner")
                # disabling also ends every session of that user
                self.db.execute("UPDATE users SET disabled = ?, token_version = token_version + 1 WHERE id = ?",
                                (int(disabled), uid))
            self.db.commit()
            return self.get(uid)

    def signout_everywhere(self, uid: int) -> None:
        with self.lock:
            self.db.execute("UPDATE users SET token_version = token_version + 1 WHERE id = ?", (uid,))
            self.db.commit()



def public(user: dict) -> dict:
    return {k: user[k] for k in ("id", "email", "name", "role", "disabled", "created", "permissions")}
