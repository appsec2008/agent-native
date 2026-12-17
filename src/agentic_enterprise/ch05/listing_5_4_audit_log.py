"""Listing 5.4 -- Append-only audit log with SHA-256 hash chaining.

Chapter context (section 5.9): auditors record each event with the hash of
the previous event, so recomputing the chain finds the first altered record.
Engineers store hashes of prompts and outputs in the central log when
privacy rules require erasure of raw content, while authorised investigators
keep raw records in a separate controlled store. The chapter's compact code
chains an in-memory list::

    def append_event(log, event):
        previous = log[-1]["hash"] if log else "GENESIS"
        payload = json.dumps(event, sort_keys=True).encode()
        digest = hashlib.sha256(previous.encode() + payload).hexdigest()
        ...

This module expands that structure into a durable SQLite log. Each record
carries a sequence number, timestamp, actor, event type, canonical-JSON
payload, the previous record's hash, and its own hash over all of those
fields. ``verify`` recomputes the chain and returns the sequence number of
the first record that fails -- the first record an auditor should distrust,
because every later record chains from it. With ``hash_payloads=True`` the
``prompt`` and ``output`` fields are replaced by their SHA-256 digests
before storage, so raw content never lands in the central log. Appends are
serialised with ``BEGIN IMMEDIATE`` plus a busy timeout, so concurrent
writers on separate connections produce one unbroken chain with no lost or
duplicated sequence numbers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

GENESIS = "GENESIS"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    previous_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL
);
"""


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def _record_hash(previous_hash: str, recorded_at: str, actor: str,
                 event_type: str, payload: dict) -> str:
    body = {
        "recorded_at": recorded_at,
        "actor": actor,
        "event_type": event_type,
        "payload": payload,
        "previous": previous_hash,
    }
    return hashlib.sha256(previous_hash.encode() + _canonical(body)).hexdigest()


def hash_content(content: str) -> str:
    """SHA-256 digest stored in place of raw prompt/output text."""
    return hashlib.sha256(content.encode()).hexdigest()


class AuditLog:
    """Append-only, hash-chained audit log persisted in SQLite."""

    def __init__(self, db_path: Union[str, Path] = ":memory:",
                 hash_payloads: bool = False) -> None:
        self.db_path = str(db_path)
        self.hash_payloads = hash_payloads
        self._lock = threading.Lock()
        self._shared: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._shared = self._connect()
            self._shared.executescript(_SCHEMA)
            self._shared.commit()
        else:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _prepare_payload(self, payload: dict) -> dict:
        if not self.hash_payloads:
            return dict(payload)
        prepared = dict(payload)
        for field_name in ("prompt", "output"):
            if field_name in prepared:
                raw = prepared.pop(field_name)
                prepared[f"{field_name}_sha256"] = hash_content(
                    raw if isinstance(raw, str) else json.dumps(raw, sort_keys=True))
        return prepared

    def append(self, actor: str, event_type: str, payload: dict) -> dict:
        """Append one event; returns the stored record including its hash.

        The read of the previous hash and the insert happen inside one
        ``BEGIN IMMEDIATE`` transaction, which takes the database write lock
        up front: concurrent appenders queue instead of both chaining from
        the same predecessor and forking the chain.
        """
        prepared = self._prepare_payload(payload)
        recorded_at = datetime.now(timezone.utc).isoformat()
        if self._shared is not None:
            with self._lock:
                return self._append_on(self._shared, actor, event_type,
                                       prepared, recorded_at)
        conn = self._connect()
        try:
            return self._append_on(conn, actor, event_type, prepared, recorded_at)
        finally:
            conn.close()

    @staticmethod
    def _append_on(conn: sqlite3.Connection, actor: str, event_type: str,
                   payload: dict, recorded_at: str) -> dict:
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT record_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            previous = row[0] if row else GENESIS
            digest = _record_hash(previous, recorded_at, actor, event_type, payload)
            cur = conn.execute(
                "INSERT INTO audit_events"
                " (recorded_at, actor, event_type, payload_json,"
                "  previous_hash, record_hash)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (recorded_at, actor, event_type,
                 json.dumps(payload, sort_keys=True), previous, digest),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return {
            "seq": cur.lastrowid,
            "recorded_at": recorded_at,
            "actor": actor,
            "event_type": event_type,
            "payload": payload,
            "previous_hash": previous,
            "record_hash": digest,
        }

    def events(self) -> list[dict]:
        conn = self._shared or self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY seq").fetchall()
        finally:
            if self._shared is None:
                conn.close()
        return [
            {
                "seq": row["seq"],
                "recorded_at": row["recorded_at"],
                "actor": row["actor"],
                "event_type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "previous_hash": row["previous_hash"],
                "record_hash": row["record_hash"],
            }
            for row in rows
        ]

    def verify(self) -> int:
        """Sequence number of the first altered record, or -1 if intact.

        Recomputes every hash and checks every link, in order, so the first
        failure is exactly the first record an auditor should distrust:
        records before it still verify, and records after it chain from a
        hash that no longer matches its contents.
        """
        previous = GENESIS
        expected_seq = None
        for record in self.events():
            if expected_seq is not None and record["seq"] != expected_seq:
                return record["seq"]  # a record was deleted from the middle
            expected_seq = record["seq"] + 1
            expected_hash = _record_hash(
                record["previous_hash"], record["recorded_at"],
                record["actor"], record["event_type"], record["payload"])
            if record["previous_hash"] != previous or not hmac.compare_digest(
                    record["record_hash"], expected_hash):
                return record["seq"]
            previous = record["record_hash"]
        return -1

    def checkpoint(self) -> dict:
        """Head of chain for external signing/copying (section 5.9 practice):
        sign this digest with a key held outside the harness and copy it to
        storage harness administrators cannot alter."""
        records = self.events()
        if not records:
            return {"records": 0, "head_hash": GENESIS, "last_seq": 0}
        last = records[-1]
        return {"records": len(records), "head_hash": last["record_hash"],
                "last_seq": last["seq"]}
