"""Listing 8.1 -- Edge rate limiter and session router (Python twin).

The chapter listing is Go (see ``edge_limiter.go`` alongside this file,
same token-bucket and affinity semantics); this module is the runnable
Python implementation the tests exercise.

Design points from the chapter text:

* per-identity and per-IP token buckets at the edge, before expensive
  model calls begin;
* session affinity: one session stays on one backend while it is healthy,
  so cached prompt prefixes and conversation state stay warm;
* distributed counters: in production the bucket state lives in Redis so
  every edge node enforces one shared limit.  Here
  :class:`SqliteCounterStore` implements the same atomic
  refill-and-consume interface against SQLite -- a documented
  substitution; swap the store, keep the limiter.
* an injectable clock makes refill behaviour deterministically testable.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class LimitResult:
    allowed: bool
    remaining: float
    retry_after: float = 0.0     # seconds until one token is available


class CounterStore(Protocol):
    """Atomic bucket store: the interface a Redis implementation fills."""

    def try_consume(self, key: str, capacity: float, refill_per_sec: float,
                    now: float, cost: float = 1.0) -> LimitResult: ...


class InMemoryCounterStore:
    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def try_consume(self, key: str, capacity: float, refill_per_sec: float,
                    now: float, cost: float = 1.0) -> LimitResult:
        with self._lock:
            tokens, updated = self._buckets.get(key, (capacity, now))
            tokens = min(capacity, tokens + max(0.0, now - updated)
                         * refill_per_sec)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, now)
                return LimitResult(True, tokens)
            self._buckets[key] = (tokens, now)
            deficit = cost - tokens
            retry = deficit / refill_per_sec if refill_per_sec > 0 else float("inf")
            return LimitResult(False, tokens, retry)


class SqliteCounterStore:
    """Shared-counter store backed by SQLite (Redis substitution).

    ``BEGIN IMMEDIATE`` serialises writers, so concurrent edge processes
    sharing one database file enforce a single bucket per key, exactly
    the property a Redis Lua script gives in production.
    """

    def __init__(self, db_path: str) -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False,
                                     isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS rate_buckets ("
                "key TEXT PRIMARY KEY, tokens REAL NOT NULL,"
                " updated_at REAL NOT NULL)")

    def try_consume(self, key: str, capacity: float, refill_per_sec: float,
                    now: float, cost: float = 1.0) -> LimitResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT tokens, updated_at FROM rate_buckets WHERE key=?",
                    (key,)).fetchone()
                tokens, updated = row if row else (capacity, now)
                tokens = min(capacity, tokens + max(0.0, now - updated)
                             * refill_per_sec)
                if tokens >= cost:
                    tokens -= cost
                    result = LimitResult(True, tokens)
                else:
                    deficit = cost - tokens
                    retry = (deficit / refill_per_sec
                             if refill_per_sec > 0 else float("inf"))
                    result = LimitResult(False, tokens, retry)
                self._conn.execute(
                    "INSERT INTO rate_buckets(key,tokens,updated_at)"
                    " VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET"
                    " tokens=excluded.tokens, updated_at=excluded.updated_at",
                    (key, tokens, now))
                self._conn.execute("COMMIT")
                return result
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        self._conn.close()


class TokenBucketLimiter:
    """Per-key token bucket with an injectable clock."""

    def __init__(self, capacity: float, refill_per_sec: float,
                 store: CounterStore | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0 or refill_per_sec < 0:
            raise ValueError("capacity must be positive, refill non-negative")
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.store = store or InMemoryCounterStore()
        self.clock = clock

    def allow(self, key: str, cost: float = 1.0) -> LimitResult:
        return self.store.try_consume(key, self.capacity,
                                      self.refill_per_sec, self.clock(), cost)


@dataclass
class Backend:
    name: str
    url: str
    healthy: bool = True
    weight: int = 1
    active_sessions: int = 0


class SessionRouter:
    """Sticky session routing over a health-flagged backend pool."""

    def __init__(self, backends: list[Backend]) -> None:
        if not backends:
            raise ValueError("at least one backend is required")
        self._backends = {b.name: b for b in backends}
        self._affinity: dict[str, str] = {}
        self._lock = threading.Lock()

    def route(self, session_id: str) -> Backend | None:
        """Return the session's backend, reassigning when it turns unhealthy."""
        with self._lock:
            current = self._affinity.get(session_id)
            if current and self._backends[current].healthy:
                return self._backends[current]
            healthy = [b for b in self._backends.values() if b.healthy]
            if not healthy:
                self._affinity.pop(session_id, None)
                return None
            # Weighted consistent choice: same session -> same backend
            # while the healthy set is unchanged.
            total = sum(b.weight for b in healthy)
            slot = int(hashlib.sha256(session_id.encode()).hexdigest(), 16) % total
            chosen = healthy[-1]
            for backend in healthy:
                if slot < backend.weight:
                    chosen = backend
                    break
                slot -= backend.weight
            if current and current != chosen.name:
                self._backends[current].active_sessions = max(
                    0, self._backends[current].active_sessions - 1)
            if current != chosen.name:
                chosen.active_sessions += 1
            self._affinity[session_id] = chosen.name
            return chosen

    def set_health(self, name: str, healthy: bool) -> None:
        with self._lock:
            self._backends[name].healthy = healthy

    def release(self, session_id: str) -> None:
        with self._lock:
            name = self._affinity.pop(session_id, None)
            if name:
                backend = self._backends[name]
                backend.active_sessions = max(0, backend.active_sessions - 1)

    def stats(self) -> dict[str, dict]:
        with self._lock:
            return {name: {"healthy": b.healthy,
                           "active_sessions": b.active_sessions}
                    for name, b in self._backends.items()}


@dataclass
class EdgeDecision:
    allowed: bool
    backend: str | None = None
    retry_after: float = 0.0
    reason: str = ""
    remaining: float = 0.0


class EdgeGateway:
    """Rate-limit first (identity AND IP), then route with affinity."""

    def __init__(self, identity_limiter: TokenBucketLimiter,
                 ip_limiter: TokenBucketLimiter, router: SessionRouter) -> None:
        self.identity_limiter = identity_limiter
        self.ip_limiter = ip_limiter
        self.router = router

    def handle(self, identity: str, ip: str, session_id: str,
               cost: float = 1.0) -> EdgeDecision:
        by_ip = self.ip_limiter.allow(f"ip:{ip}", cost)
        if not by_ip.allowed:
            return EdgeDecision(False, retry_after=by_ip.retry_after,
                                reason="ip rate limit exceeded",
                                remaining=by_ip.remaining)
        by_identity = self.identity_limiter.allow(f"id:{identity}", cost)
        if not by_identity.allowed:
            return EdgeDecision(False, retry_after=by_identity.retry_after,
                                reason="identity rate limit exceeded",
                                remaining=by_identity.remaining)
        backend = self.router.route(session_id)
        if backend is None:
            return EdgeDecision(False, reason="no healthy backend available",
                                remaining=by_identity.remaining)
        return EdgeDecision(True, backend=backend.name, reason="routed",
                            remaining=by_identity.remaining)
