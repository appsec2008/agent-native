"""Listing 1.6 (Chapter 1): authenticated webhook receiver.

Chapter intent: agents invoke authenticated enterprise webhooks to
execute transactions. Developers verify the exact bytes the sender
signed, validate a typed payload, reject replayed timestamps, and commit
the authorised change in one transaction. (No claim of compatibility
with any vendor's private wire protocol.)

Protocol: ``POST /webhook`` with headers ``X-Timestamp`` (unix seconds),
``X-Idempotency-Key``, and ``X-Signature: sha256=<hex HMAC-SHA256>`` over
``<timestamp>.<exact body bytes>``. The state change (an account balance
adjustment) and the idempotency record commit in one SQLite transaction,
so a redelivered webhook returns the original result without re-applying.
"""
from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

REPLAY_WINDOW_SECONDS = 300
MAX_BODY_BYTES = 64 * 1024
EVENT_TYPES = frozenset({"balance.credit", "balance.debit"})


def sign_payload(secret: bytes, timestamp: int, body: bytes) -> str:
    """HMAC-SHA256 over ``<timestamp>.<body>`` -- the exact signed bytes."""
    mac = hmac.new(secret, f"{timestamp}.".encode() + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


@dataclass(frozen=True)
class WebhookEvent:
    event_type: str
    account_id: str
    amount_cents: int


def parse_event(payload: Any) -> WebhookEvent:
    """Typed payload validation; raises ValueError with a precise reason."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    unknown = set(payload) - {"event_type", "account_id", "amount_cents"}
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    event_type = payload.get("event_type")
    if event_type not in EVENT_TYPES:
        raise ValueError(f"event_type must be one of {sorted(EVENT_TYPES)}")
    account_id = payload.get("account_id")
    if not isinstance(account_id, str) or not account_id:
        raise ValueError("account_id must be a non-empty string")
    amount = payload.get("amount_cents")
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise ValueError("amount_cents must be a positive integer")
    return WebhookEvent(event_type, account_id, amount)


class WebhookStore:
    """Accounts + processed-webhook records; one transaction per delivery."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS webhook_accounts(
                    account_id TEXT PRIMARY KEY,
                    balance_cents INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS processed_webhooks(
                    idempotency_key TEXT PRIMARY KEY,
                    event_json TEXT NOT NULL,
                    balance_after_cents INTEGER NOT NULL);
                """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def create_account(self, account_id: str, balance_cents: int = 0) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO webhook_accounts VALUES (?,?)",
                         (account_id, balance_cents))

    def balance(self, account_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT balance_cents FROM webhook_accounts WHERE account_id=?",
                (account_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown account {account_id!r}")
        return int(row[0])

    def apply(self, idempotency_key: str, event: WebhookEvent) -> dict[str, Any]:
        """Apply the state change idempotently in a single transaction."""
        event_json = json.dumps(
            {"event_type": event.event_type, "account_id": event.account_id,
             "amount_cents": event.amount_cents}, sort_keys=True)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            prior = conn.execute(
                "SELECT * FROM processed_webhooks WHERE idempotency_key=?",
                (idempotency_key,)).fetchone()
            if prior is not None:
                if prior["event_json"] != event_json:
                    raise ValueError(
                        "idempotency key reused with a different payload")
                conn.execute("COMMIT")
                return {"status": "duplicate",
                        "balance_after_cents": int(prior["balance_after_cents"])}
            row = conn.execute(
                "SELECT balance_cents FROM webhook_accounts WHERE account_id=?",
                (event.account_id,)).fetchone()
            if row is None:
                raise KeyError(f"unknown account {event.account_id!r}")
            delta = (event.amount_cents if event.event_type == "balance.credit"
                     else -event.amount_cents)
            after = int(row[0]) + delta
            if after < 0:
                raise ValueError("debit exceeds account balance")
            conn.execute("UPDATE webhook_accounts SET balance_cents=?"
                         " WHERE account_id=?", (after, event.account_id))
            conn.execute("INSERT INTO processed_webhooks VALUES (?,?,?)",
                         (idempotency_key, event_json, after))
            conn.execute("COMMIT")
            return {"status": "applied", "balance_after_cents": after}
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


def make_handler(secret: bytes, store: WebhookStore,
                 replay_window: int = REPLAY_WINDOW_SECONDS,
                 clock=time.time) -> type[BaseHTTPRequestHandler]:
    class WebhookHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # keep tests quiet
            pass

        def _reply(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if urlparse(self.path).path != "/webhook":
                return self._reply(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                return self._reply(413, {"error": "body size out of bounds"})
            body = self.rfile.read(length)  # exact bytes, never re-serialised
            timestamp_raw = self.headers.get("X-Timestamp", "")
            signature = self.headers.get("X-Signature", "")
            idempotency_key = self.headers.get("X-Idempotency-Key", "")
            if not idempotency_key:
                return self._reply(400, {"error": "missing X-Idempotency-Key"})
            try:
                timestamp = int(timestamp_raw)
            except ValueError:
                return self._reply(400, {"error": "X-Timestamp must be unix seconds"})
            if abs(clock() - timestamp) > replay_window:
                return self._reply(401, {"error": "timestamp outside replay window"})
            expected = sign_payload(secret, timestamp, body)
            if not hmac.compare_digest(expected, signature):
                return self._reply(401, {"error": "signature verification failed"})
            try:
                event = parse_event(json.loads(body.decode("utf-8")))
            except (ValueError, UnicodeDecodeError) as exc:
                return self._reply(400, {"error": str(exc)})
            try:
                result = store.apply(idempotency_key, event)
            except KeyError as exc:
                return self._reply(404, {"error": str(exc)})
            except ValueError as exc:
                return self._reply(409, {"error": str(exc)})
            return self._reply(200, result)

    return WebhookHandler


class WebhookServer:
    """Threaded receiver; bind port 0 for an ephemeral test port."""

    def __init__(self, secret: bytes, store: WebhookStore,
                 host: str = "127.0.0.1", port: int = 0) -> None:
        self._server = ThreadingHTTPServer((host, port), make_handler(secret, store))
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/webhook"

    def start(self) -> "WebhookServer":
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self) -> "WebhookServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def send_webhook(url: str, secret: bytes, payload: dict[str, Any],
                 idempotency_key: str,
                 timestamp: int | None = None) -> tuple[int, dict[str, Any]]:
    """Client helper: sign the exact JSON bytes and POST them."""
    body = json.dumps(payload, sort_keys=True).encode()
    ts = int(time.time()) if timestamp is None else timestamp
    parsed = urlparse(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    try:
        conn.request("POST", parsed.path, body=body, headers={
            "Content-Type": "application/json",
            "X-Timestamp": str(ts),
            "X-Idempotency-Key": idempotency_key,
            "X-Signature": sign_payload(secret, ts, body),
        })
        response = conn.getresponse()
        return response.status, json.loads(response.read().decode())
    finally:
        conn.close()
