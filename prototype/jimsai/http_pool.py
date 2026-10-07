"""http_pool.py — shared, connection-pooled HTTP clients.

A bare ``httpx.post(...)`` / ``async with httpx.AsyncClient()`` builds a fresh SSL
context (loading the CA store) and a fresh TLS connection on EVERY call. Measured
end to end that was ~1 s per call on a dev box and the dominant per-query latency
(3+ embedding calls a query, plus Vectorize/Supabase round trips). One process-wide
client keeps connections alive and pays the TLS setup once.

Per-call timeouts are passed on each request (``timeout=...``), exactly as before.
The async client is bound to the event loop that created it — Lambda adapters and
test runners may start a new loop per invocation — so one is kept per live loop.
"""

from __future__ import annotations

import asyncio
import threading
import weakref

import httpx

_LIMITS = httpx.Limits(max_connections=64, max_keepalive_connections=16, keepalive_expiry=60.0)
_lock = threading.Lock()
_sync: httpx.Client | None = None
_async: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()


def client() -> httpx.Client:
    """Process-wide synchronous client (thread-safe; httpx.Client is)."""
    global _sync
    if _sync is None:
        with _lock:
            if _sync is None:
                _sync = httpx.Client(limits=_LIMITS, timeout=httpx.Timeout(30.0))
    return _sync


def async_client() -> httpx.AsyncClient:
    """Async client for the CURRENT event loop (must be called inside one)."""
    loop = asyncio.get_running_loop()
    c = _async.get(loop)
    if c is None or c.is_closed:
        c = httpx.AsyncClient(limits=_LIMITS, timeout=httpx.Timeout(30.0))
        _async[loop] = c
    return c
