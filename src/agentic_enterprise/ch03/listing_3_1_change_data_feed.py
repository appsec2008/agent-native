"""Listing 3.1 -- Credit-ledger table with a row-level Change Data Feed.

Chapter context (section 3.1): Delta Lake records row-level inserts, updates,
and deletes in its transaction log when table owners enable the Change Data
Feed, so a credit team that updates an exposure limit or places a hold
publishes a change event as part of the same commit. The Delta SQL text is in
``credit-ledger-change-data-feed.sql`` alongside this module.

Substitution: no Delta Lake runtime is available in a stdlib-only
environment, so this module implements the identical contract on SQLite.
Triggers on ``credit_ledger`` write one ``change_feed`` row per affected row
-- ``insert``, ``update_preimage``, ``update_postimage``, ``delete`` -- with
JSON pre/post row images, inside the same transaction as the write itself.
A commit therefore either publishes both the new ledger state and its change
events or neither, exactly the atomicity the chapter relies on. Each write
statement advances a monotonically increasing ``commit_version`` (the Delta
table version analogue) and each event also carries a global ``change_id``
offset, so consumers can read incrementally since a version or an offset.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

_SCHEMA = """
CREATE TABLE IF NOT EXISTS credit_ledger (
    credit_id            TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL,
    exposure_limit_cents INTEGER NOT NULL CHECK (exposure_limit_cents >= 0),
    hold_status          TEXT NOT NULL DEFAULT 'none'
                         CHECK (hold_status IN ('none', 'watch', 'hold')),
    region               TEXT NOT NULL,
    updated_at           TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS change_feed (
    change_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    credit_id        TEXT NOT NULL,
    change_type      TEXT NOT NULL CHECK (change_type IN
                     ('insert', 'update_preimage', 'update_postimage', 'delete')),
    commit_version   INTEGER NOT NULL,
    commit_timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    pre_image        TEXT,
    post_image       TEXT
);
CREATE INDEX IF NOT EXISTS idx_change_feed_version
    ON change_feed (commit_version, change_id);
CREATE TABLE IF NOT EXISTS table_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    commit_version INTEGER NOT NULL
);
INSERT OR IGNORE INTO table_meta (id, commit_version) VALUES (1, 0);
"""

# json_object builds the row image inside the trigger, so the image is taken
# from the row as committed, never reconstructed later by application code.
_IMAGE_NEW = """json_object('credit_id', NEW.credit_id,
    'customer_id', NEW.customer_id,
    'exposure_limit_cents', NEW.exposure_limit_cents,
    'hold_status', NEW.hold_status, 'region', NEW.region,
    'updated_at', NEW.updated_at)"""
_IMAGE_OLD = _IMAGE_NEW.replace("NEW.", "OLD.")

_TRIGGERS = f"""
CREATE TRIGGER IF NOT EXISTS trg_credit_insert AFTER INSERT ON credit_ledger
BEGIN
    UPDATE table_meta SET commit_version = commit_version + 1 WHERE id = 1;
    INSERT INTO change_feed (credit_id, change_type, commit_version, post_image)
    VALUES (NEW.credit_id, 'insert',
            (SELECT commit_version FROM table_meta WHERE id = 1),
            {_IMAGE_NEW});
END;
CREATE TRIGGER IF NOT EXISTS trg_credit_update AFTER UPDATE ON credit_ledger
BEGIN
    UPDATE table_meta SET commit_version = commit_version + 1 WHERE id = 1;
    INSERT INTO change_feed (credit_id, change_type, commit_version, pre_image)
    VALUES (OLD.credit_id, 'update_preimage',
            (SELECT commit_version FROM table_meta WHERE id = 1),
            {_IMAGE_OLD});
    INSERT INTO change_feed (credit_id, change_type, commit_version, post_image)
    VALUES (NEW.credit_id, 'update_postimage',
            (SELECT commit_version FROM table_meta WHERE id = 1),
            {_IMAGE_NEW});
END;
CREATE TRIGGER IF NOT EXISTS trg_credit_delete AFTER DELETE ON credit_ledger
BEGIN
    UPDATE table_meta SET commit_version = commit_version + 1 WHERE id = 1;
    INSERT INTO change_feed (credit_id, change_type, commit_version, pre_image)
    VALUES (OLD.credit_id, 'delete',
            (SELECT commit_version FROM table_meta WHERE id = 1),
            {_IMAGE_OLD});
END;
"""


@dataclass(frozen=True)
class ChangeEvent:
    """One row-level change, mirroring a Delta Change Data Feed record."""

    change_id: int
    credit_id: str
    change_type: str
    commit_version: int
    commit_timestamp: str
    pre_image: Optional[dict]
    post_image: Optional[dict]


class CreditLedger:
    """Credit ledger whose every committed write publishes change events."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.executescript(_TRIGGERS)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "CreditLedger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Group writes into one transaction; rollback drops their events too."""
        try:
            yield self._conn
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    # -- writes (each publishes its change event in the same commit) -------

    def insert_credit(
        self,
        credit_id: str,
        customer_id: str,
        exposure_limit_cents: int,
        region: str,
        hold_status: str = "none",
    ) -> int:
        """Insert a credit record; returns the new commit version."""
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO credit_ledger"
                " (credit_id, customer_id, exposure_limit_cents, hold_status, region)"
                " VALUES (?, ?, ?, ?, ?)",
                (credit_id, customer_id, exposure_limit_cents, hold_status, region),
            )
        return self.latest_version()

    def update_exposure_limit(self, credit_id: str, exposure_limit_cents: int) -> int:
        if exposure_limit_cents < 0:
            raise ValueError("exposure_limit_cents must be >= 0")
        return self._update(credit_id, "exposure_limit_cents = ?", (exposure_limit_cents,))

    def set_hold_status(self, credit_id: str, hold_status: str) -> int:
        if hold_status not in ("none", "watch", "hold"):
            raise ValueError(f"unknown hold_status: {hold_status!r}")
        return self._update(credit_id, "hold_status = ?", (hold_status,))

    def _update(self, credit_id: str, assignment: str, params: tuple) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                f"UPDATE credit_ledger SET {assignment}, updated_at = datetime('now')"
                " WHERE credit_id = ?",
                (*params, credit_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no credit record {credit_id!r}")
        return self.latest_version()

    def delete_credit(self, credit_id: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM credit_ledger WHERE credit_id = ?", (credit_id,)
            )
            if cur.rowcount == 0:
                raise KeyError(f"no credit record {credit_id!r}")
        return self.latest_version()

    # -- reads --------------------------------------------------------------

    def get_credit(self, credit_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM credit_ledger WHERE credit_id = ?", (credit_id,)
        ).fetchone()
        return dict(row) if row else None

    def latest_version(self) -> int:
        return self._conn.execute(
            "SELECT commit_version FROM table_meta WHERE id = 1"
        ).fetchone()[0]

    def read_changes(
        self,
        since_version: int = 0,
        since_offset: int = 0,
        limit: Optional[int] = None,
    ) -> list[ChangeEvent]:
        """Events after ``since_version`` and after offset ``since_offset``.

        A streaming consumer checkpoints the last ``change_id`` it applied
        and passes it as ``since_offset``; a batch reader that thinks in
        table versions passes ``since_version``. Both filters may combine.
        """
        sql = (
            "SELECT * FROM change_feed"
            " WHERE commit_version > ? AND change_id > ? ORDER BY change_id"
        )
        params: list = [since_version, since_offset]
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            sql += " LIMIT ?"
            params.append(limit)
        events = []
        for row in self._conn.execute(sql, params):
            events.append(
                ChangeEvent(
                    change_id=row["change_id"],
                    credit_id=row["credit_id"],
                    change_type=row["change_type"],
                    commit_version=row["commit_version"],
                    commit_timestamp=row["commit_timestamp"],
                    pre_image=json.loads(row["pre_image"]) if row["pre_image"] else None,
                    post_image=json.loads(row["post_image"]) if row["post_image"] else None,
                )
            )
        return events
