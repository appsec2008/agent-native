"""Listing 6.2 -- A webhook receiver that verifies a signature and queues work.

The receiver acknowledges immediately (HTTP 202) after HMAC verification and
writes the event into a durable SQLite job queue.  A separate worker drains
the queue, extracts keywords/entities from the payload, and (optionally)
publishes the result as a typed knowledge block (Listing 6.1).  Duplicate
deliveries are deduplicated on the sender's delivery id, so a retrying
sender cannot create duplicate analysis work.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .blocks import Block, BlockStore


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_signature(secret: bytes, body: bytes, signature: str) -> bool:
    """Constant-time check of a GitHub-style ``sha256=<hex>`` signature."""
    if not signature:
        return False
    expected = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def sign(secret: bytes, body: bytes) -> str:
    return "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------
# Durable job queue
# --------------------------------------------------------------------------
class JobQueue:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL,
                    payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                    result TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                    received_at TEXT NOT NULL, processed_at TEXT)""")

    def enqueue(self, event_id: str, event_type: str, payload: dict) -> bool:
        """Insert a job; return False when this delivery was already seen."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO jobs(event_id,event_type,payload,received_at)"
                " VALUES (?,?,?,?)",
                (event_id, event_type, json.dumps(payload), _now()))
            return cur.rowcount == 1

    def claim_next(self) -> dict | None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE status='pending'"
                " ORDER BY received_at, event_id LIMIT 1").fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1"
                " WHERE event_id=?", (row["event_id"],))
            job = dict(row)
            job["payload"] = json.loads(job["payload"])
            job["status"] = "running"
            return job

    def complete(self, event_id: str, result: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET status='done', result=?, processed_at=?"
                " WHERE event_id=?", (json.dumps(result), _now(), event_id))

    def fail(self, event_id: str, error: str, max_attempts: int = 3) -> str:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT attempts FROM jobs WHERE event_id=?",
                (event_id,)).fetchone()
            status = "pending" if row and row["attempts"] < max_attempts else "failed"
            self._conn.execute(
                "UPDATE jobs SET status=?, result=? WHERE event_id=?",
                (status, json.dumps({"error": error}), event_id))
            return status

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) c FROM jobs GROUP BY status").fetchall()
        return {r["status"]: r["c"] for r in rows}

    def get(self, event_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            return None
        job = dict(row)
        job["payload"] = json.loads(job["payload"])
        job["result"] = json.loads(job["result"]) if job["result"] else None
        return job

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------
# Analysis worker: keyword / entity extraction into blocks
# --------------------------------------------------------------------------
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "for", "on", "with", "as", "by", "at", "from", "this", "that",
    "it", "be", "has", "have", "had", "will", "would", "can", "could",
    "should", "not", "no", "yes", "if", "then", "than", "into", "over",
}
_TICKET = re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_URL = re.compile(r"https?://[^\s\"'<>]+")
_NAME = re.compile(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+\b")


def payload_text(payload: dict) -> str:
    """Flatten the human-readable string fields of an event payload."""
    parts: list[str] = []

    def walk(value) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for key in ("title", "body", "message", "name", "description",
                        "summary", "text", "action", "ref"):
                if key in value:
                    walk(value[key])
            for key, item in value.items():
                if key not in ("title", "body", "message", "name",
                               "description", "summary", "text", "action",
                               "ref", "url", "html_url", "id", "node_id"):
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(payload)
    return "\n".join(parts)


def extract_keywords(text: str, limit: int = 10) -> list[str]:
    words = [w for w in re.findall(r"[a-z][a-z0-9_-]{2,}", text.lower())
             if w not in STOPWORDS]
    return [w for w, _ in Counter(words).most_common(limit)]


def extract_entities(text: str) -> dict[str, list[str]]:
    return {
        "tickets": sorted(set(_TICKET.findall(text))),
        "emails": sorted(set(_EMAIL.findall(text))),
        "urls": sorted(set(_URL.findall(text))),
        "names": sorted(set(_NAME.findall(text))),
    }


def analyse_payload(payload: dict) -> dict:
    text = payload_text(payload)
    return {"keywords": extract_keywords(text),
            "entities": extract_entities(text),
            "word_count": len(text.split())}


def process_jobs(queue: JobQueue, block_store: BlockStore | None = None,
                 limit: int = 100, owner: str = "knowledge-mesh") -> list[dict]:
    """Drain up to ``limit`` queued jobs, publishing one block per event."""
    results = []
    for _ in range(limit):
        job = queue.claim_next()
        if job is None:
            break
        try:
            analysis = analyse_payload(job["payload"])
            block_id = None
            if block_store is not None:
                block_id = "webhook-" + re.sub(
                    r"[^A-Za-z0-9_-]", "-", job["event_id"])
                body = (f"Event {job['event_type']} ({job['event_id']}): "
                        f"keywords={', '.join(analysis['keywords']) or 'none'}; "
                        f"tickets={', '.join(analysis['entities']['tickets']) or 'none'}; "
                        f"words={analysis['word_count']}")
                try:
                    block_store.create(Block(
                        block_id=block_id, block_type="paragraph", body=body,
                        owner=owner, source_ref=f"webhook:{job['event_id']}",
                        author="webhook-worker", writers=[owner]), actor=owner)
                except ValueError:
                    block_store.update(block_id, body, actor=owner)
            result = {**analysis, "block_id": block_id}
            queue.complete(job["event_id"], result)
            results.append({"event_id": job["event_id"], **result})
        except Exception as exc:  # keep the worker alive; job is retried/failed
            queue.fail(job["event_id"], repr(exc))
            results.append({"event_id": job["event_id"], "error": repr(exc)})
    return results


# --------------------------------------------------------------------------
# HTTP receiver
# --------------------------------------------------------------------------
def make_handler(secret: bytes, queue: JobQueue):
    class WebhookHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test/demo output clean
            pass

        def _reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if self.path != "/webhook":
                return self._reply(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            signature = self.headers.get("X-Hub-Signature-256", "")
            if not verify_signature(secret, body, signature):
                return self._reply(401, {"error": "invalid signature"})
            try:
                payload = json.loads(body or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
            except (ValueError, json.JSONDecodeError):
                return self._reply(400, {"error": "invalid JSON"})
            event_type = self.headers.get("X-GitHub-Event", "unknown")
            event_id = (self.headers.get("X-GitHub-Delivery")
                        or hashlib.sha256(body).hexdigest())
            queued = queue.enqueue(event_id, event_type, payload)
            # Acknowledge now; analysis happens in the worker.
            self._reply(202, {"status": "queued" if queued else "duplicate",
                              "event_id": event_id})

    return WebhookHandler


def start_server(secret: bytes, queue: JobQueue, host: str = "127.0.0.1",
                 port: int = 0) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start the receiver on a background thread; returns (server, thread, url)."""
    server = ThreadingHTTPServer((host, port), make_handler(secret, queue))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{server.server_address[1]}/webhook"
