"""Listing 3.3 -- Checkpointed streaming job over a Change Data Feed.

Chapter context (section 3.3): streaming indexers read the operation type,
commit version, and commit time for each row; they filter for inserts and
post-update images when they build new vectors, treat deletes as instructions
to remove vectors, keep only the net change for each key inside a micro-batch,
and rely on watermarks and checkpoints so operators can restart a failed job
without skipping or replaying committed changes. Filters drop pre-update
images, and a composite text field joins the columns that carry searchable
meaning.

Substitution: PySpark Structured Streaming with a Delta source and a cloud
checkpoint location becomes a Python micro-batch consumer over the Listing
3.1 SQLite change feed, with the checkpoint offset persisted in a SQLite
table. The index update and the checkpoint advance commit in ONE transaction,
which is stronger than the usual two-system arrangement: a crash mid-batch
rolls both back, so restart resumes exactly at the last committed offset --
no duplicates, no loss. Applying a batch is also idempotent (upsert/delete
by primary key), so even a rewound checkpoint replays harmlessly.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from .listing_3_1_change_data_feed import ChangeEvent, CreditLedger

_SCHEMA = """
CREATE TABLE IF NOT EXISTS search_index (
    credit_id            TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL,
    region               TEXT NOT NULL,
    hold_status          TEXT NOT NULL,
    exposure_limit_cents INTEGER NOT NULL,
    search_text          TEXT NOT NULL,
    indexed_version      INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS stream_checkpoint (
    job_name       TEXT PRIMARY KEY,
    last_change_id INTEGER NOT NULL DEFAULT 0,
    last_version   INTEGER NOT NULL DEFAULT 0,
    batches_applied INTEGER NOT NULL DEFAULT 0,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class SimulatedCrash(RuntimeError):
    """Raised by tests/demos to kill a batch after writes, before commit."""


@dataclass(frozen=True)
class BatchResult:
    events_read: int          # raw feed events in the micro-batch
    preimages_dropped: int    # update_preimage events filtered out
    keys_applied: int         # net changes after composite-key dedup
    deletes_applied: int
    checkpoint_offset: int    # last_change_id after the batch committed
    checkpoint_version: int


def composite_search_text(image: dict) -> str:
    """Join the columns that carry searchable meaning into one text field."""
    return " ".join(
        str(image[field])
        for field in ("credit_id", "customer_id", "region", "hold_status")
    ) + f" exposure {image['exposure_limit_cents']}"


class ChangeFeedIndexer:
    """Micro-batch indexer maintaining ``search_index`` from the change feed.

    ``source`` is a :class:`CreditLedger`; the indexer shares its database
    file so index writes and checkpoint advances are atomic. (In the Delta
    design the checkpoint lives in cloud storage and the sink is idempotent;
    the observable contract -- restart without duplicates or loss -- is the
    same, and the tests exercise both crash-rollback and replay.)
    """

    def __init__(self, source: CreditLedger, job_name: str = "credit-indexer") -> None:
        if source.db_path == ":memory:":
            # Sharing the in-memory connection keeps source and sink atomic.
            self._conn = source._conn
        else:
            self._conn = sqlite3.connect(source.db_path)
        self._conn.row_factory = sqlite3.Row
        self._source = source
        self.job_name = job_name
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "INSERT OR IGNORE INTO stream_checkpoint (job_name) VALUES (?)",
            (job_name,),
        )
        self._conn.commit()

    def checkpoint(self) -> tuple[int, int]:
        row = self._conn.execute(
            "SELECT last_change_id, last_version FROM stream_checkpoint"
            " WHERE job_name = ?",
            (self.job_name,),
        ).fetchone()
        return row[0], row[1]

    def process_next_batch(
        self,
        max_events: int = 100,
        crash_before_commit: bool = False,
    ) -> BatchResult:
        """Consume one micro-batch and commit index + checkpoint together."""
        offset, _ = self.checkpoint()
        events = self._source.read_changes(since_offset=offset, limit=max_events)
        if not events:
            return BatchResult(0, 0, 0, 0, offset, self.checkpoint()[1])

        # Filter: pre-update images never reach the index writer.
        kept = [e for e in events if e.change_type != "update_preimage"]
        preimages = len(events) - len(kept)

        # Composite-key dedup: within the micro-batch keep only the net
        # (latest) change per (credit_id); the (credit_id, commit_version)
        # pair identifies each change, and later versions supersede earlier
        # ones so rapid successive edits trigger one index write.
        net: dict[str, ChangeEvent] = {}
        for event in kept:
            previous = net.get(event.credit_id)
            if previous is None or (event.commit_version, event.change_id) >= (
                previous.commit_version,
                previous.change_id,
            ):
                net[event.credit_id] = event

        deletes = 0
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            for event in sorted(net.values(), key=lambda e: e.change_id):
                if event.change_type == "delete":
                    self._conn.execute(
                        "DELETE FROM search_index WHERE credit_id = ?",
                        (event.credit_id,),
                    )
                    deletes += 1
                else:
                    image = event.post_image
                    assert image is not None
                    self._conn.execute(
                        "INSERT INTO search_index VALUES (?, ?, ?, ?, ?, ?, ?)"
                        " ON CONFLICT(credit_id) DO UPDATE SET"
                        " customer_id = excluded.customer_id,"
                        " region = excluded.region,"
                        " hold_status = excluded.hold_status,"
                        " exposure_limit_cents = excluded.exposure_limit_cents,"
                        " search_text = excluded.search_text,"
                        " indexed_version = excluded.indexed_version",
                        (
                            image["credit_id"],
                            image["customer_id"],
                            image["region"],
                            image["hold_status"],
                            image["exposure_limit_cents"],
                            composite_search_text(image),
                            event.commit_version,
                        ),
                    )
            new_offset = events[-1].change_id
            new_version = events[-1].commit_version
            self._conn.execute(
                "UPDATE stream_checkpoint SET last_change_id = ?, last_version = ?,"
                " batches_applied = batches_applied + 1, updated_at = datetime('now')"
                " WHERE job_name = ?",
                (new_offset, new_version, self.job_name),
            )
            if crash_before_commit:
                raise SimulatedCrash("killed after index writes, before commit")
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return BatchResult(
            events_read=len(events),
            preimages_dropped=preimages,
            keys_applied=len(net),
            deletes_applied=deletes,
            checkpoint_offset=new_offset,
            checkpoint_version=new_version,
        )

    def run_until_caught_up(self, max_events: int = 100) -> list[BatchResult]:
        results = []
        while True:
            result = self.process_next_batch(max_events=max_events)
            if result.events_read == 0:
                return results
            results.append(result)

    def search(self, term: str) -> list[dict]:
        """Substring search over the composite text field of the index."""
        rows = self._conn.execute(
            "SELECT * FROM search_index WHERE search_text LIKE ?"
            " ORDER BY credit_id",
            (f"%{term}%",),
        )
        return [dict(r) for r in rows]

    def indexed_ids(self) -> list[str]:
        return [r[0] for r in self._conn.execute(
            "SELECT credit_id FROM search_index ORDER BY credit_id")]

    def get_indexed(self, credit_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM search_index WHERE credit_id = ?", (credit_id,)
        ).fetchone()
        return dict(row) if row else None
