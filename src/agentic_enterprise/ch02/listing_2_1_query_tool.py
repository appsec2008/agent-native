"""Listing 2.1 (Chapter 2): database query tool schema + safe executor.

Chapter intent (Layer 2, typed JSON schemas): gateways validate every
tool argument against a strict schema before dispatch. The schema
restricts the target to an allowlist of read-only views, bounds the
record count to 1-50, constrains filter fields with patterns, and
rejects undeclared properties. The executor then re-checks the allowlist
(defence in depth) and runs a parameterised SELECT against the view --
identifiers come only from the allowlist, values only from bound
parameters, so no agent-supplied string ever becomes SQL syntax.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any

QUERY_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_table": {"type": "string",
                         "enum": ["orders_view", "invoices_view"]},
        "record_limit": {"type": "integer", "minimum": 1, "maximum": 50},
        "filter_column": {"type": "string", "pattern": r"^[a-z_]+$"},
        "filter_value": {"type": "string", "pattern": r"^[A-Za-z0-9_-]+$"},
    },
    "required": ["target_table", "record_limit"],
    "additionalProperties": False,
}

# The executor's own allowlist: view -> columns that may be filtered on.
ALLOWED_VIEWS: dict[str, tuple[str, ...]] = {
    "orders_view": ("order_id", "account_id", "status", "total_cents"),
    "invoices_view": ("invoice_id", "account_id", "status", "amount_cents"),
}


class QueryValidationError(ValueError):
    """Schema or allowlist rejection, raised before any SQL runs."""


def validate_query_args(args: Any) -> dict[str, Any]:
    """Validate tool arguments against QUERY_TOOL_SCHEMA (subset impl)."""
    if not isinstance(args, dict):
        raise QueryValidationError("arguments must be a JSON object")
    props = QUERY_TOOL_SCHEMA["properties"]
    for name in QUERY_TOOL_SCHEMA["required"]:
        if name not in args:
            raise QueryValidationError(f"{name}: required property missing")
    for name in args:
        if name not in props:
            raise QueryValidationError(f"{name}: additional property not allowed")
    table = args["target_table"]
    if table not in props["target_table"]["enum"]:
        raise QueryValidationError(f"target_table: {table!r} not in allowlist")
    limit = args["record_limit"]
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise QueryValidationError("record_limit: must be an integer")
    if not 1 <= limit <= 50:
        raise QueryValidationError(f"record_limit: {limit} outside [1, 50]")
    has_col, has_val = "filter_column" in args, "filter_value" in args
    if has_col != has_val:
        raise QueryValidationError(
            "filter_column and filter_value must be supplied together")
    if has_col:
        if not re.fullmatch(r"[a-z_]+", str(args["filter_column"])):
            raise QueryValidationError("filter_column: pattern mismatch")
        if args["filter_column"] not in ALLOWED_VIEWS[table]:
            raise QueryValidationError(
                f"filter_column: {args['filter_column']!r} not filterable "
                f"on {table}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(args["filter_value"])):
            raise QueryValidationError("filter_value: pattern mismatch")
    return args


def create_demo_database(db_path: str) -> None:
    """Base tables plus the read-only views the tool may query.

    The views deliberately omit sensitive columns (e.g. internal notes,
    payment tokens) that exist on the base tables.
    """
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders(
                order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL,
                status TEXT NOT NULL, total_cents INTEGER NOT NULL,
                internal_note TEXT NOT NULL DEFAULT '');
            CREATE TABLE IF NOT EXISTS invoices(
                invoice_id TEXT PRIMARY KEY, account_id TEXT NOT NULL,
                status TEXT NOT NULL, amount_cents INTEGER NOT NULL,
                payment_token TEXT NOT NULL DEFAULT '');
            CREATE VIEW IF NOT EXISTS orders_view AS
                SELECT order_id, account_id, status, total_cents FROM orders;
            CREATE VIEW IF NOT EXISTS invoices_view AS
                SELECT invoice_id, account_id, status, amount_cents FROM invoices;
            """)


class SafeQueryExecutor:
    """Runs validated queries against allowlisted views, read-only."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def execute(self, args: Any) -> list[dict[str, Any]]:
        validated = validate_query_args(args)
        view = validated["target_table"]          # allowlisted identifier
        columns = ",".join(ALLOWED_VIEWS[view])   # allowlisted identifiers
        sql = f"SELECT {columns} FROM {view}"
        params: list[Any] = []
        if "filter_column" in validated:
            sql += f" WHERE {validated['filter_column']} = ?"
            params.append(validated["filter_value"])  # bound, never spliced
        sql += " LIMIT ?"
        params.append(validated["record_limit"])
        uri = f"file:{self.db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
