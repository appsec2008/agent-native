"""Listing 1.5 (Chapter 1): Agentforce Apex controller equivalent.

Chapter intent: bind Atlas reasoning to a deterministic record change.
Developers expose an invocable method, enforce object-level and
field-level security (``WITH SECURITY_ENFORCED`` in SOQL), check order
state and business parameters, and commit the update in one transaction,
returning a structured error the agent can use in the next turn.

Salesforce/Apex cannot run in this repository, so the runnable form is a
Python service with identical semantics over SQLite CRM tables
(accounts/cases/orders): per-agent-identity object/field permissions,
parameterised queries only, guard clauses, and commit-plus-audit in one
transaction. ``listing_1_5_apex.cls`` beside this module carries the
mirroring Apex source (reviewed, not executed).
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

# Object -> fields an agent identity may write. Anything unlisted is
# denied (the WITH SECURITY_ENFORCED analogue): reads of unlisted fields
# are stripped, writes to them are rejected.
AGENT_PERMISSIONS: dict[str, dict[str, frozenset[str]]] = {
    "service_agent": {
        "cases": frozenset({"status", "priority", "resolution_note"}),
        "orders": frozenset({"status"}),
    },
    "billing_agent": {
        "orders": frozenset({"status", "discount_pct"}),
        "accounts": frozenset({"billing_email"}),
    },
    "readonly_agent": {},
}
# Fields readable per object (all identities); sensitive fields excluded.
READABLE_FIELDS: dict[str, tuple[str, ...]] = {
    "accounts": ("account_id", "name", "billing_email", "tier"),
    "cases": ("case_id", "account_id", "subject", "status", "priority",
              "resolution_note"),
    "orders": ("order_id", "account_id", "status", "total_cents", "discount_pct"),
}
PRIMARY_KEYS = {"accounts": "account_id", "cases": "case_id", "orders": "order_id"}
# Guard clauses: legal status transitions per object.
STATUS_TRANSITIONS: dict[str, dict[str, frozenset[str]]] = {
    "orders": {
        "pending": frozenset({"confirmed", "cancelled"}),
        "confirmed": frozenset({"shipped", "cancelled"}),
        "shipped": frozenset({"delivered"}),
        "delivered": frozenset(),
        "cancelled": frozenset(),
    },
    "cases": {
        "open": frozenset({"in_progress", "closed"}),
        "in_progress": frozenset({"resolved", "closed"}),
        "resolved": frozenset({"closed", "in_progress"}),
        "closed": frozenset(),
    },
}


class BindingError(Exception):
    """Structured rejection the agent can act on in the next turn."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def as_dict(self) -> dict[str, str]:
        return {"ok": "false", "error_code": self.code, "message": str(self)}


@dataclass(frozen=True)
class ProposedAction:
    object_name: str
    record_id: str
    field_updates: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BindingResult:
    object_name: str
    record_id: str
    updated_fields: tuple[str, ...]
    audit_id: int


class StateBindingService:
    """Deterministic state binding: propose -> authorise -> commit+audit."""

    def __init__(self, db_path: str,
                 permissions: dict[str, dict[str, frozenset[str]]] | None = None) -> None:
        self.db_path = db_path
        self.permissions = permissions or AGENT_PERMISSIONS
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts(
                    account_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    billing_email TEXT NOT NULL, tier TEXT NOT NULL,
                    internal_credit_score INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS cases(
                    case_id TEXT PRIMARY KEY, account_id TEXT NOT NULL,
                    subject TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    resolution_note TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS orders(
                    order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    total_cents INTEGER NOT NULL,
                    discount_pct INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS binding_audit(
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL, object_name TEXT NOT NULL,
                    record_id TEXT NOT NULL, changes_json TEXT NOT NULL);
                """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def seed(self, table: str, rows: list[dict[str, Any]]) -> None:
        if table not in PRIMARY_KEYS:
            raise ValueError(f"unknown table {table!r}")
        with self._connect() as conn:
            for row in rows:
                cols = list(row)
                conn.execute(
                    f"INSERT INTO {table}({','.join(cols)})"
                    f" VALUES ({','.join('?' * len(cols))})",
                    [row[c] for c in cols])

    def query(self, agent_id: str, object_name: str,
              where_field: str, where_value: Any) -> list[dict[str, Any]]:
        """SOQL-like parameterised read; only readable fields are returned."""
        self._require_agent(agent_id)
        if object_name not in READABLE_FIELDS:
            raise BindingError("unknown_object", f"unknown object {object_name!r}")
        if where_field not in READABLE_FIELDS[object_name]:
            raise BindingError("field_not_readable",
                               f"{object_name}.{where_field} is not readable")
        cols = ",".join(READABLE_FIELDS[object_name])
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM {object_name} WHERE {where_field}=?",
                (where_value,)).fetchall()
        return [dict(r) for r in rows]

    def invoke(self, agent_id: str, action: ProposedAction) -> BindingResult:
        """The invocable method: authorise, guard, commit + audit atomically."""
        writable = self._require_agent(agent_id)
        if action.object_name not in PRIMARY_KEYS:
            raise BindingError("unknown_object",
                               f"unknown object {action.object_name!r}")
        if not action.field_updates:
            raise BindingError("empty_action", "no field updates proposed")
        allowed = writable.get(action.object_name, frozenset())
        for fname in action.field_updates:
            if fname not in allowed:
                raise BindingError(
                    "field_not_writable",
                    f"agent {agent_id} may not write {action.object_name}.{fname}")
        self._validate_values(action)
        pk = PRIMARY_KEYS[action.object_name]
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"SELECT * FROM {action.object_name} WHERE {pk}=?",
                (action.record_id,)).fetchone()
            if row is None:
                raise BindingError("record_not_found",
                                   f"{action.object_name} {action.record_id} not found")
            self._guard_transition(action, row)
            assignments = ",".join(f"{f}=?" for f in action.field_updates)
            conn.execute(
                f"UPDATE {action.object_name} SET {assignments} WHERE {pk}=?",
                [*action.field_updates.values(), action.record_id])
            cur = conn.execute(
                "INSERT INTO binding_audit(agent_id,object_name,record_id,"
                "changes_json) VALUES (?,?,?,?)",
                (agent_id, action.object_name, action.record_id,
                 json.dumps(action.field_updates, sort_keys=True, default=str)))
            conn.execute("COMMIT")
            return BindingResult(action.object_name, action.record_id,
                                 tuple(sorted(action.field_updates)), cur.lastrowid)
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _require_agent(self, agent_id: str) -> dict[str, frozenset[str]]:
        if agent_id not in self.permissions:
            raise BindingError("unknown_agent", f"unregistered agent {agent_id!r}")
        return self.permissions[agent_id]

    @staticmethod
    def _validate_values(action: ProposedAction) -> None:
        for fname, value in action.field_updates.items():
            if fname == "discount_pct" and not (
                    isinstance(value, int) and 0 <= value <= 50):
                raise BindingError("invalid_value",
                                   "discount_pct must be an int in [0, 50]")
            if fname == "priority" and value not in {"low", "normal", "high", "urgent"}:
                raise BindingError("invalid_value", f"bad priority {value!r}")
            if fname == "billing_email" and not (
                    isinstance(value, str) and "@" in value):
                raise BindingError("invalid_value", "billing_email must contain @")

    @staticmethod
    def _guard_transition(action: ProposedAction, row: sqlite3.Row) -> None:
        transitions = STATUS_TRANSITIONS.get(action.object_name)
        if transitions is None or "status" not in action.field_updates:
            return
        current, target = row["status"], action.field_updates["status"]
        if target not in transitions.get(current, frozenset()):
            raise BindingError(
                "illegal_transition",
                f"{action.object_name} cannot move {current} -> {target}; "
                f"allowed: {sorted(transitions.get(current, ()))}")
