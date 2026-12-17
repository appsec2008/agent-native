"""Listing 2.4 (Chapter 2): state-machine validator for agent sessions.

Chapter intent: customer-operations agents are a state-transition
problem, not a chat problem. Each state names the exact tools an agent
may call inside it; the validator raises before any tool runs when a
request breaks the current state. An attacker can persuade the model to
request a refund, and the validator still rejects the call while the
session sits in an unauthenticated state -- persuasion changes model
output, not the state machine.

This module expands the chapter's compact validator into a session
class with explicit transitions, preconditions (e.g. a refund may not
exceed the invoice total), and a persistent audit of rejected attempts.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable

ALLOWED_ACTIONS: dict[str, frozenset[str]] = {
    "unauthenticated": frozenset({"identify_customer", "explain_policy"}),
    "authenticated": frozenset(
        {"identify_customer", "explain_policy", "check_balance"}),
    "verified_for_refund": frozenset({"check_balance", "execute_refund"}),
    "closed": frozenset(),
}
# Action -> state entered after the action succeeds.
TRANSITIONS: dict[tuple[str, str], str] = {
    ("unauthenticated", "identify_customer"): "authenticated",
    ("authenticated", "check_balance"): "verified_for_refund",
    ("verified_for_refund", "execute_refund"): "closed",
}
INITIAL_STATE = "unauthenticated"


class StateViolation(ValueError):
    """Raised before a tool runs when the state forbids the action."""


def validate_transition(state: str, action: str) -> None:
    """The chapter's compact validator, verbatim in behaviour."""
    if action not in ALLOWED_ACTIONS.get(state, frozenset()):
        raise StateViolation(
            f"action {action} not permitted in state {state}")


@dataclass
class AuditRecord:
    session_id: str
    state: str
    action: str
    outcome: str            # allowed | rejected
    detail: str
    timestamp: float = field(default_factory=time.time)


class AuditLog:
    """Rejected (and allowed) attempts, in memory with SQLite persistence."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path
        self.records: list[AuditRecord] = []
        if db_path:
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS state_audit("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,"
                    "state TEXT, action TEXT, outcome TEXT, detail TEXT,"
                    "timestamp REAL)")

    def record(self, entry: AuditRecord) -> None:
        self.records.append(entry)
        if self.db_path:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO state_audit(session_id,state,action,outcome,"
                    "detail,timestamp) VALUES (?,?,?,?,?,?)",
                    (entry.session_id, entry.state, entry.action,
                     entry.outcome, entry.detail, entry.timestamp))

    def rejected(self, session_id: str | None = None) -> list[AuditRecord]:
        if self.db_path:
            sql = ("SELECT session_id,state,action,outcome,detail,timestamp"
                   " FROM state_audit WHERE outcome='rejected'")
            params: tuple[Any, ...] = ()
            if session_id:
                sql += " AND session_id=?"
                params = (session_id,)
            with sqlite3.connect(self.db_path) as conn:
                return [AuditRecord(*row) for row in conn.execute(sql, params)]
        return [r for r in self.records if r.outcome == "rejected"
                and (session_id is None or r.session_id == session_id)]


# Precondition hooks: (session context, action kwargs) -> error or None.
Precondition = Callable[[dict[str, Any], dict[str, Any]], str | None]


def refund_within_invoice(context: dict[str, Any],
                          kwargs: dict[str, Any]) -> str | None:
    """Invariant: a refund must not exceed the original invoice total."""
    amount = kwargs.get("amount_cents")
    total = context.get("invoice_total_cents")
    if not isinstance(amount, int) or amount <= 0:
        return "execute_refund requires positive integer amount_cents"
    if total is None:
        return "invoice total unknown; check_balance must run first"
    if amount > total:
        return f"refund {amount} exceeds invoice total {total}"
    return None


DEFAULT_PRECONDITIONS: dict[str, Precondition] = {
    "execute_refund": refund_within_invoice,
}


class AgentSession:
    """One customer session: state, context, guarded tool dispatch."""

    def __init__(self, session_id: str, audit: AuditLog | None = None,
                 preconditions: dict[str, Precondition] | None = None) -> None:
        self.session_id = session_id
        self.state = INITIAL_STATE
        self.context: dict[str, Any] = {}
        self.audit = audit or AuditLog()
        self.preconditions = (DEFAULT_PRECONDITIONS if preconditions is None
                              else preconditions)

    def permitted_actions(self) -> frozenset[str]:
        return ALLOWED_ACTIONS.get(self.state, frozenset())

    def perform(self, action: str,
                tool: Callable[..., Any] | None = None,
                **kwargs: Any) -> Any:
        """Validate, run the tool, then transition. Rejections are audited
        and the tool is never invoked."""
        try:
            validate_transition(self.state, action)
            check = self.preconditions.get(action)
            if check is not None:
                problem = check(self.context, kwargs)
                if problem:
                    raise StateViolation(problem)
        except StateViolation as exc:
            self.audit.record(AuditRecord(
                self.session_id, self.state, action, "rejected", str(exc)))
            raise
        result = tool(**kwargs) if tool is not None else None
        if isinstance(result, dict):
            self.context.update(result)  # e.g. check_balance sets invoice total
        self.audit.record(AuditRecord(
            self.session_id, self.state, action, "allowed", ""))
        self.state = TRANSITIONS.get((self.state, action), self.state)
        return result
