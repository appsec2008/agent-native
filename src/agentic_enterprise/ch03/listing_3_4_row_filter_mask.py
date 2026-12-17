"""Listing 3.4 -- Row filter and dynamic column mask on a contracts table.

Chapter context (section 3.4): Unity Catalog row filters compare record
attributes with the agent identity, its organisation, or its region, and the
engine applies those functions before returning rows or passages; masking
functions hide full account numbers from a billing agent while showing the
final digits, and compliance officers with elevated roles keep plaintext
access through the same table. Unauthorised passages never enter the model
context window because enforcement happens in the query layer, not in prompt
text. The Unity Catalog SQL is in ``unity-catalog-row-filter.sql``.

Substitution: SQLite has no row-filter/mask DDL, so this module is the query
layer that enforces the identical policy before results return. The row
filter is a SQL ``WHERE`` predicate bound to the caller's registered
organisation (never a post-filter over rows already fetched), masks are
applied to the projected values, unknown identities are denied, and every
access decision -- allow or deny, rows returned, columns masked -- lands in
an audit log.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Union

_SCHEMA = """
CREATE TABLE IF NOT EXISTS contracts (
    contract_id    TEXT PRIMARY KEY,
    org_id         TEXT NOT NULL,
    region         TEXT NOT NULL,
    counterparty   TEXT NOT NULL,
    contact_email  TEXT NOT NULL,
    pricing_cents  INTEGER NOT NULL,
    account_number TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('active', 'expired', 'draft')),
    clause_text    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identities (
    identity TEXT PRIMARY KEY,
    org_id   TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN ('agent', 'finance', 'compliance'))
);
CREATE TABLE IF NOT EXISTS access_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    identity TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny')),
    rows_returned INTEGER NOT NULL,
    masked_columns TEXT NOT NULL,
    detail TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Which columns each role sees in plaintext. Compliance keeps full access
# through the same table; finance sees pricing but not contact/account
# detail; a plain agent sees none of the three sensitive columns raw.
_PLAINTEXT = {
    "compliance": {"contact_email", "pricing_cents", "account_number"},
    "finance": {"pricing_cents"},
    "agent": set(),
}
_SENSITIVE = ("contact_email", "pricing_cents", "account_number")


def mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:1]}***@{domain}" if domain else "***"


def mask_account(account_number: str) -> str:
    return f"****{account_number[-4:]}" if len(account_number) >= 4 else "****"


class GovernedContracts:
    """Contracts table behind identity row filters and column masks."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def register_identity(self, identity: str, org_id: str, role: str = "agent") -> None:
        if role not in _PLAINTEXT:
            raise ValueError(f"unknown role: {role!r}")
        with self._conn:
            self._conn.execute(
                "INSERT INTO identities VALUES (?, ?, ?)"
                " ON CONFLICT(identity) DO UPDATE SET org_id = excluded.org_id,"
                " role = excluded.role",
                (identity, org_id, role),
            )

    def add_contract(self, contract_id: str, org_id: str, region: str,
                     counterparty: str, contact_email: str, pricing_cents: int,
                     account_number: str, status: str, clause_text: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO contracts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (contract_id, org_id, region, counterparty, contact_email,
                 pricing_cents, account_number, status, clause_text),
            )

    def query_contracts(
        self,
        identity: str,
        status: Optional[str] = None,
        clause_contains: Optional[str] = None,
    ) -> list[dict]:
        """Return only the caller's rows, with sensitive columns masked.

        The organisation predicate is part of the SQL query itself, so rows
        belonging to other organisations are never fetched, ranked, or
        returned -- prompt manipulation cannot widen access to data the
        query layer never produced.
        """
        who = self._conn.execute(
            "SELECT org_id, role FROM identities WHERE identity = ?", (identity,)
        ).fetchone()
        if who is None:
            self._audit(identity, "deny", 0, "", "unknown identity")
            raise PermissionError(f"unknown identity: {identity!r}")
        org_id, role = who["org_id"], who["role"]

        sql = "SELECT * FROM contracts WHERE 1 = 1"
        params: list = []
        if role != "compliance":
            sql += " AND org_id = ?"  # the row filter, enforced pre-return
            params.append(org_id)
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        if clause_contains is not None:
            sql += " AND clause_text LIKE ?"
            params.append(f"%{clause_contains}%")
        sql += " ORDER BY contract_id"

        masked = [c for c in _SENSITIVE if c not in _PLAINTEXT[role]]
        rows = []
        for row in self._conn.execute(sql, params):
            record = dict(row)
            if "contact_email" in masked:
                record["contact_email"] = mask_email(record["contact_email"])
            if "pricing_cents" in masked:
                record["pricing_cents"] = None
            if "account_number" in masked:
                record["account_number"] = mask_account(record["account_number"])
            rows.append(record)
        self._audit(identity, "allow", len(rows), ",".join(masked),
                    f"org={org_id} role={role} status={status}")
        return rows

    def audit_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM access_audit ORDER BY audit_id")]

    def _audit(self, identity: str, decision: str, rows: int,
               masked: str, detail: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO access_audit"
                " (identity, decision, rows_returned, masked_columns, detail)"
                " VALUES (?, ?, ?, ?, ?)",
                (identity, decision, rows, masked, detail),
            )
