"""Listing 1.2 (Chapter 1): refund tool JSON Schema, validator, and service.

Chapter intent: bound a probabilistic agent proposal with a strongly typed
JSON Schema -- enumerated reason codes, bounded currency amount, pattern-
matched order identifier, mandatory idempotency key, and
``additionalProperties: false`` so injected extra fields cannot reach the
backend. The validator below implements that schema subset (types, enum,
pattern, numeric bounds, required, additionalProperties) with precise
errors, and the refund service executes idempotently against SQLite
orders/accounts tables in a single transaction.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

REFUND_TOOL_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "refund_order",
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "pattern": r"^ORD-[0-9]{6}$"},
        "amount": {"type": "string", "pattern": r"^[0-9]+\.[0-9]{2}$",
                   "description": "Decimal amount as string, e.g. '49.99'"},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
        "reason_code": {"type": "string", "enum": [
            "damaged_goods", "wrong_item", "late_delivery",
            "duplicate_charge", "customer_cancelled", "service_not_rendered"]},
        "idempotency_key": {"type": "string",
                            "pattern": r"^[A-Za-z0-9][A-Za-z0-9_-]{7,127}$"},
    },
    "required": ["order_id", "amount", "currency", "reason_code", "idempotency_key"],
    "additionalProperties": False,
}
# Amount bounds are enforced numerically after Decimal parsing (JSON Schema
# cannot bound a decimal string); they are part of the tool contract.
MIN_AMOUNT = Decimal("0.01")
MAX_AMOUNT = Decimal("10000.00")


class SchemaValidationError(ValueError):
    """A payload failed the refund schema; ``field`` names the culprit."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def validate_against_schema(payload: Any, schema: dict[str, Any]) -> None:
    """Validate ``payload`` against the schema subset used in this book.

    Supports: type (object/string/integer/number/boolean), properties,
    required, additionalProperties=false, enum, pattern, minimum, maximum,
    minLength/maxLength. Raises SchemaValidationError with a precise field.
    """
    _validate(payload, schema, "$")


def _validate(value: Any, schema: dict[str, Any], path: str) -> None:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise SchemaValidationError(path, f"expected object, got {type(value).__name__}")
        props: dict[str, Any] = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise SchemaValidationError(f"{path}.{name}", "required property missing")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    raise SchemaValidationError(
                        f"{path}.{name}", "additional property not allowed")
        for name, subschema in props.items():
            if name in value:
                _validate(value[name], subschema, f"{path}.{name}")
    elif expected == "string":
        if not isinstance(value, str):
            raise SchemaValidationError(path, f"expected string, got {type(value).__name__}")
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaValidationError(path, f"shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(path, f"longer than maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise SchemaValidationError(
                path, f"{value!r} does not match pattern {schema['pattern']!r}")
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(path, f"expected integer, got {type(value).__name__}")
        _check_bounds(value, schema, path)
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaValidationError(path, f"expected number, got {type(value).__name__}")
        _check_bounds(value, schema, path)
    elif expected == "boolean":
        if not isinstance(value, bool):
            raise SchemaValidationError(path, f"expected boolean, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(path, f"{value!r} not in enum {schema['enum']}")


def _check_bounds(value: float, schema: dict[str, Any], path: str) -> None:
    if "minimum" in schema and value < schema["minimum"]:
        raise SchemaValidationError(path, f"{value} below minimum {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise SchemaValidationError(path, f"{value} above maximum {schema['maximum']}")


@dataclass(frozen=True)
class RefundRequest:
    order_id: str
    amount: Decimal
    currency: str
    reason_code: str
    idempotency_key: str


def parse_refund_request(payload: Any) -> RefundRequest:
    """Validate a raw tool-call payload and return the typed request."""
    validate_against_schema(payload, REFUND_TOOL_SCHEMA)
    try:
        amount = Decimal(payload["amount"])
    except InvalidOperation as exc:  # pattern already guards this
        raise SchemaValidationError("$.amount", "not a decimal amount") from exc
    if not MIN_AMOUNT <= amount <= MAX_AMOUNT:
        raise SchemaValidationError(
            "$.amount", f"amount {amount} outside [{MIN_AMOUNT}, {MAX_AMOUNT}]")
    return RefundRequest(payload["order_id"], amount, payload["currency"],
                         payload["reason_code"], payload["idempotency_key"])


class RefundError(Exception):
    """Business-rule rejection (unknown order, over-refund, key conflict)."""


@dataclass(frozen=True)
class RefundReceipt:
    refund_id: int
    order_id: str
    amount_cents: int
    currency: str
    duplicate: bool = False


def _to_cents(amount: Decimal) -> int:
    return int((amount * 100).to_integral_value())


class RefundService:
    """Executes validated refunds against SQLite, idempotently.

    Money is stored as integer cents. The idempotency key is bound to the
    full request fingerprint: a retry returns the original receipt, reuse
    with different parameters is rejected.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts(
                    account_id TEXT PRIMARY KEY, balance_cents INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS orders(
                    order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL
                        REFERENCES accounts(account_id),
                    total_cents INTEGER NOT NULL, currency TEXT NOT NULL,
                    refunded_cents INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS refunds(
                    refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    fingerprint TEXT NOT NULL, order_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL, currency TEXT NOT NULL,
                    reason_code TEXT NOT NULL);
                """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def create_account(self, account_id: str, balance_cents: int = 0) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO accounts VALUES (?,?)",
                         (account_id, balance_cents))

    def create_order(self, order_id: str, account_id: str,
                     total: Decimal, currency: str = "USD") -> None:
        if not re.fullmatch(r"ORD-[0-9]{6}", order_id):
            raise ValueError(f"bad order_id {order_id!r}")
        with self._connect() as conn:
            conn.execute("INSERT INTO orders(order_id,account_id,total_cents,currency)"
                         " VALUES (?,?,?,?)",
                         (order_id, account_id, _to_cents(total), currency))

    def refund(self, payload: Any) -> RefundReceipt:
        request = parse_refund_request(payload)
        cents = _to_cents(request.amount)
        fingerprint = json.dumps(
            {"order_id": request.order_id, "amount_cents": cents,
             "currency": request.currency, "reason_code": request.reason_code},
            sort_keys=True)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            prior = conn.execute(
                "SELECT * FROM refunds WHERE idempotency_key=?",
                (request.idempotency_key,)).fetchone()
            if prior is not None:
                if prior["fingerprint"] != fingerprint:
                    raise RefundError(
                        "idempotency_key already used with different parameters")
                conn.execute("COMMIT")
                return RefundReceipt(prior["refund_id"], prior["order_id"],
                                     prior["amount_cents"], prior["currency"],
                                     duplicate=True)
            order = conn.execute("SELECT * FROM orders WHERE order_id=?",
                                 (request.order_id,)).fetchone()
            if order is None:
                raise RefundError(f"unknown order {request.order_id}")
            if order["currency"] != request.currency:
                raise RefundError(
                    f"currency mismatch: order is {order['currency']}")
            if order["refunded_cents"] + cents > order["total_cents"]:
                raise RefundError("refund exceeds remaining order total")
            cur = conn.execute(
                "INSERT INTO refunds(idempotency_key,fingerprint,order_id,"
                "amount_cents,currency,reason_code) VALUES (?,?,?,?,?,?)",
                (request.idempotency_key, fingerprint, request.order_id, cents,
                 request.currency, request.reason_code))
            conn.execute("UPDATE orders SET refunded_cents=refunded_cents+?"
                         " WHERE order_id=?", (cents, request.order_id))
            conn.execute("UPDATE accounts SET balance_cents=balance_cents+?"
                         " WHERE account_id=?", (cents, order["account_id"]))
            conn.execute("COMMIT")
            return RefundReceipt(cur.lastrowid, request.order_id, cents,
                                 request.currency)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def account_balance_cents(self, account_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT balance_cents FROM accounts WHERE account_id=?",
                               (account_id,)).fetchone()
        if row is None:
            raise RefundError(f"unknown account {account_id}")
        return int(row[0])
