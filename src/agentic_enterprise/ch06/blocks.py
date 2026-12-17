"""Listing 6.1 -- A typed knowledge block with provenance and permissions.

Expands the chapter's minimal ``Block`` dataclass into a working store:
blocks live in SQLite, every version is retained, content is hashed, and
retrieval enforces the reader/writer ACLs carried on the block itself.

ACL semantics
-------------
* ``readers`` empty  -> readable by any authenticated role in the org.
* ``readers`` set    -> only those roles (plus the owner) may read.
* ``writers`` empty  -> only the owner may write.
* ``writers`` set    -> those roles (plus the owner) may write.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

BLOCK_TYPES = {"paragraph", "code", "parameter", "policy", "step", "table_row"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def content_hash(block_type: str, body: str, owner: str, source_ref: str,
                 version: int) -> str:
    canonical = json.dumps(
        {"block_type": block_type, "body": body, "owner": owner,
         "source_ref": source_ref, "version": version},
        sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


@dataclass
class Block:
    block_id: str
    block_type: str            # paragraph, code, parameter, policy, step...
    body: str
    owner: str                 # accountable team, not an individual inbox
    source_ref: str            # commit, ticket, schema, or telemetry query
    checked_at: str = ""       # ISO timestamp of the last successful check
    readers: list[str] = field(default_factory=list)   # roles allowed to read
    writers: list[str] = field(default_factory=list)   # roles allowed to write
    supersedes: str | None = None
    author: str = ""           # person or agent that wrote this version
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    hash: str = ""

    def __post_init__(self) -> None:
        if self.block_type not in BLOCK_TYPES:
            raise ValueError(f"unknown block_type {self.block_type!r}; "
                             f"expected one of {sorted(BLOCK_TYPES)}")
        if not self.block_id or not self.body.strip() or not self.owner:
            raise ValueError("block_id, non-empty body and owner are required")
        if not self.source_ref:
            raise ValueError("source_ref is required: a block must name its proof")
        now = _now()
        self.created_at = self.created_at or now
        self.updated_at = self.updated_at or now
        self.checked_at = self.checked_at or now
        self.author = self.author or self.owner
        self.hash = self.hash or content_hash(
            self.block_type, self.body, self.owner, self.source_ref, self.version)

    def can_read(self, roles: set[str]) -> bool:
        return (not self.readers or self.owner in roles
                or bool(set(self.readers) & roles))

    def can_write(self, actor: str, roles: set[str] | None = None) -> bool:
        roles = roles or {actor}
        return actor == self.owner or self.owner in roles or bool(
            set(self.writers) & roles)

    def verify_hash(self) -> bool:
        return self.hash == content_hash(self.block_type, self.body, self.owner,
                                         self.source_ref, self.version)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    block_id TEXT PRIMARY KEY, block_type TEXT NOT NULL, body TEXT NOT NULL,
    owner TEXT NOT NULL, source_ref TEXT NOT NULL, checked_at TEXT NOT NULL,
    readers TEXT NOT NULL, writers TEXT NOT NULL, supersedes TEXT,
    author TEXT NOT NULL, version INTEGER NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS block_versions (
    block_id TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
    author TEXT NOT NULL, source_ref TEXT NOT NULL, supersedes TEXT,
    hash TEXT NOT NULL, written_at TEXT NOT NULL,
    PRIMARY KEY (block_id, version));
"""


class BlockStore:
    """SQLite-backed block store with version history and ACL checks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # -- writes ---------------------------------------------------------
    def create(self, block: Block, actor: str | None = None,
               roles: set[str] | None = None) -> Block:
        actor = actor or block.author
        if not block.can_write(actor, roles):
            raise PermissionError(f"{actor!r} may not write block {block.block_id!r}")
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM blocks WHERE block_id=?", (block.block_id,)).fetchone()
            if exists:
                raise ValueError(f"block {block.block_id!r} already exists; use update()")
            self._insert_current(block)
            self._insert_version(block)
        return block

    def update(self, block_id: str, new_body: str, actor: str,
               roles: set[str] | None = None,
               source_ref: str | None = None) -> Block:
        """Write a new version; the old version stays in the history table."""
        current = self._fetch(block_id)
        if current is None:
            raise KeyError(block_id)
        if not current.can_write(actor, roles):
            raise PermissionError(f"{actor!r} may not write block {block_id!r}")
        if not new_body.strip():
            raise ValueError("new_body must not be empty")
        updated = replace(
            current, body=new_body, author=actor, version=current.version + 1,
            supersedes=f"{block_id}@v{current.version}",
            source_ref=source_ref or current.source_ref,
            checked_at=_now(), updated_at=_now(), hash="")
        updated.hash = content_hash(updated.block_type, updated.body,
                                    updated.owner, updated.source_ref,
                                    updated.version)
        with self._lock, self._conn:
            self._insert_current(updated, replace=True)
            self._insert_version(updated)
        return updated

    # -- reads ----------------------------------------------------------
    def get(self, block_id: str, roles: set[str]) -> Block:
        block = self._fetch(block_id)
        if block is None:
            raise KeyError(block_id)
        if not block.can_read(roles):
            raise PermissionError(
                f"roles {sorted(roles)} may not read block {block_id!r}")
        return block

    def search(self, query: str, roles: set[str]) -> list[Block]:
        """Substring search over bodies, filtered by the reader ACL."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM blocks WHERE body LIKE ? ORDER BY block_id",
                (f"%{query}%",)).fetchall()
        return [b for b in (self._row_to_block(r) for r in rows)
                if b.can_read(roles)]

    def history(self, block_id: str, roles: set[str]) -> list[dict]:
        self.get(block_id, roles)  # ACL check before exposing history
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM block_versions WHERE block_id=? ORDER BY version",
                (block_id,)).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]

    def close(self) -> None:
        self._conn.close()

    # -- internals ------------------------------------------------------
    def _fetch(self, block_id: str) -> Block | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM blocks WHERE block_id=?", (block_id,)).fetchone()
        return self._row_to_block(row) if row else None

    def _insert_current(self, b: Block, replace: bool = False) -> None:
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        self._conn.execute(
            f"{verb} INTO blocks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (b.block_id, b.block_type, b.body, b.owner, b.source_ref,
             b.checked_at, json.dumps(b.readers), json.dumps(b.writers),
             b.supersedes, b.author, b.version, b.created_at, b.updated_at,
             b.hash))

    def _insert_version(self, b: Block) -> None:
        self._conn.execute(
            "INSERT INTO block_versions VALUES (?,?,?,?,?,?,?,?)",
            (b.block_id, b.version, b.body, b.author, b.source_ref,
             b.supersedes, b.hash, b.updated_at))

    @staticmethod
    def _row_to_block(row: sqlite3.Row) -> Block:
        return Block(
            block_id=row["block_id"], block_type=row["block_type"],
            body=row["body"], owner=row["owner"], source_ref=row["source_ref"],
            checked_at=row["checked_at"], readers=json.loads(row["readers"]),
            writers=json.loads(row["writers"]), supersedes=row["supersedes"],
            author=row["author"], version=row["version"],
            created_at=row["created_at"], updated_at=row["updated_at"],
            hash=row["hash"])
