"""Listing 3.5 -- Ontology action: emergency maintenance with guardrails.

Chapter context (section 3.5): Palantir AIP places an operational ontology
between the model and backend systems, so agents query typed objects and
invoke typed actions instead of composing database writes. A maintenance
agent can invoke only the registered action, and the action checks that the
unit exists, remains active, and accepts the requested duration before any
write occurs; failed checks abort the transaction deterministically. The
TypeScript action definition is in ``palantir-ontology-action.ts``.

Substitution: the object graph (units, work orders) and the action catalogue
live in SQLite. Actions are registered with a required permission; discovery
returns only the actions the caller's identity may invoke, mirroring the
classification filtering the chapter describes. Invocation validates input
types and ranges, checks preconditions inside the write transaction, and
either commits the work order plus the unit status change together or writes
nothing at all. Every attempt, accepted or rejected, is audit-logged.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

_SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
    unit_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'maintenance', 'offline')),
    max_duration_hours REAL NOT NULL CHECK (max_duration_hours > 0)
);
CREATE TABLE IF NOT EXISTS work_orders (
    work_order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id TEXT NOT NULL REFERENCES units(unit_id),
    action TEXT NOT NULL,
    duration_hours REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'completed')),
    requested_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS action_catalogue (
    action TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    required_permission TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identity_permissions (
    identity TEXT NOT NULL,
    permission TEXT NOT NULL,
    PRIMARY KEY (identity, permission)
);
CREATE TABLE IF NOT EXISTS action_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    identity TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('accepted', 'rejected')),
    detail TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

EMERGENCY_MAINTENANCE = "emergency-maintenance"


class ActionRejected(RuntimeError):
    """A precondition or permission check failed; nothing was written."""


@dataclass(frozen=True)
class WorkOrder:
    work_order_id: int
    unit_id: str
    action: str
    duration_hours: float
    reason: str
    status: str
    requested_by: str


class Ontology:
    """Typed objects plus a permission-filtered catalogue of typed actions."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO action_catalogue VALUES (?, ?, ?)",
                (EMERGENCY_MAINTENANCE,
                 "Take an active unit into emergency maintenance for a bounded"
                 " duration and open a work order.",
                 "maintenance:invoke"),
            )

    def close(self) -> None:
        self._conn.close()

    # -- object graph ---------------------------------------------------------

    def add_unit(self, unit_id: str, name: str, status: str = "active",
                 max_duration_hours: float = 72.0) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO units VALUES (?, ?, ?, ?)"
                " ON CONFLICT(unit_id) DO UPDATE SET name = excluded.name,"
                " status = excluded.status,"
                " max_duration_hours = excluded.max_duration_hours",
                (unit_id, name, status, max_duration_hours),
            )

    def get_unit(self, unit_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM units WHERE unit_id = ?", (unit_id,)).fetchone()
        return dict(row) if row else None

    def grant_permission(self, identity: str, permission: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO identity_permissions VALUES (?, ?)",
                (identity, permission),
            )

    def register_action(self, action: str, description: str,
                        required_permission: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO action_catalogue VALUES (?, ?, ?)"
                " ON CONFLICT(action) DO UPDATE SET"
                " description = excluded.description,"
                " required_permission = excluded.required_permission",
                (action, description, required_permission),
            )

    def discover_actions(self, identity: str) -> list[dict]:
        """Actions this identity may invoke; the rest stay invisible."""
        rows = self._conn.execute(
            "SELECT c.action, c.description FROM action_catalogue c"
            " JOIN identity_permissions p"
            "   ON p.permission = c.required_permission AND p.identity = ?"
            " ORDER BY c.action",
            (identity,),
        )
        return [dict(r) for r in rows]

    # -- the emergency-maintenance action --------------------------------------

    def invoke_emergency_maintenance(
        self, identity: str, unit_id: str, duration_hours: float, reason: str
    ) -> WorkOrder:
        """Validate, check preconditions, then write back atomically.

        Input validation (types, positive bounded duration, non-empty
        reason) runs before any database read; permission and the unit
        preconditions (exists, active, duration accepted) run inside the
        transaction so the state checked is the state written.
        """
        try:
            self._validate_inputs(unit_id, duration_hours, reason)
            work_order = self._execute(identity, unit_id, float(duration_hours), reason)
        except ActionRejected as exc:
            self._audit(identity, "rejected", str(exc))
            raise
        self._audit(identity, "accepted",
                    f"unit={unit_id} work_order={work_order.work_order_id}")
        return work_order

    @staticmethod
    def _validate_inputs(unit_id: object, duration_hours: object, reason: object) -> None:
        if not isinstance(unit_id, str) or not unit_id.strip():
            raise ActionRejected("unit_id must be a non-empty string")
        if isinstance(duration_hours, bool) or not isinstance(duration_hours, (int, float)):
            raise ActionRejected("duration_hours must be a number")
        if not (0 < float(duration_hours) <= 24 * 30):
            raise ActionRejected("duration_hours must be in (0, 720]")
        if not isinstance(reason, str) or len(reason.strip()) < 8:
            raise ActionRejected("reason must explain the emergency (>= 8 chars)")

    def _execute(self, identity: str, unit_id: str,
                 duration_hours: float, reason: str) -> WorkOrder:
        conn = self._conn
        try:
            conn.execute("BEGIN IMMEDIATE")
            permitted = conn.execute(
                "SELECT 1 FROM identity_permissions"
                " WHERE identity = ? AND permission = 'maintenance:invoke'",
                (identity,),
            ).fetchone()
            if permitted is None:
                raise ActionRejected(
                    f"identity {identity!r} may not invoke {EMERGENCY_MAINTENANCE}")
            unit = conn.execute(
                "SELECT status, max_duration_hours FROM units WHERE unit_id = ?",
                (unit_id,),
            ).fetchone()
            if unit is None:
                raise ActionRejected(f"unit {unit_id!r} does not exist")
            if unit["status"] != "active":
                raise ActionRejected(
                    f"unit {unit_id!r} is {unit['status']}, not active")
            if duration_hours > unit["max_duration_hours"]:
                raise ActionRejected(
                    f"duration {duration_hours}h exceeds unit limit"
                    f" {unit['max_duration_hours']}h")
            cur = conn.execute(
                "INSERT INTO work_orders"
                " (unit_id, action, duration_hours, reason, status, requested_by)"
                " VALUES (?, ?, ?, ?, 'open', ?)",
                (unit_id, EMERGENCY_MAINTENANCE, duration_hours, reason.strip(), identity),
            )
            conn.execute(
                "UPDATE units SET status = 'maintenance' WHERE unit_id = ?",
                (unit_id,),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return WorkOrder(cur.lastrowid, unit_id, EMERGENCY_MAINTENANCE,
                         duration_hours, reason.strip(), "open", identity)

    def complete_maintenance(self, work_order_id: int) -> None:
        """Close a work order and return its unit to active service."""
        with self._conn:
            row = self._conn.execute(
                "SELECT unit_id, status FROM work_orders WHERE work_order_id = ?",
                (work_order_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"no work order {work_order_id}")
            if row["status"] != "open":
                raise ActionRejected(f"work order {work_order_id} is not open")
            self._conn.execute(
                "UPDATE work_orders SET status = 'completed'"
                " WHERE work_order_id = ?", (work_order_id,))
            self._conn.execute(
                "UPDATE units SET status = 'active' WHERE unit_id = ?",
                (row["unit_id"],))

    def work_orders(self, unit_id: Optional[str] = None) -> list[dict]:
        sql = "SELECT * FROM work_orders"
        params: tuple = ()
        if unit_id is not None:
            sql += " WHERE unit_id = ?"
            params = (unit_id,)
        return [dict(r) for r in self._conn.execute(sql + " ORDER BY work_order_id", params)]

    def audit_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM action_audit ORDER BY audit_id")]

    def _audit(self, identity: str, outcome: str, detail: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO action_audit (identity, action, outcome, detail)"
                " VALUES (?, ?, ?, ?)",
                (identity, EMERGENCY_MAINTENANCE, outcome, detail),
            )
