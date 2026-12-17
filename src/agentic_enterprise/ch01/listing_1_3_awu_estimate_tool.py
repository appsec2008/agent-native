"""Listing 1.3 (Chapter 1): CrewAI-style read-only AWU estimate tool.

Chapter intent: framework adapters observe; they never settle. CrewAI
developers expose a custom tool that returns a read-only AWU usage
estimate under the chapter tariff without debiting an account.

No CrewAI dependency is taken. The class mirrors the documented CrewAI
custom-tool shape (``name``, ``description``, ``args_schema`` and a
``_run``/``run`` entry point returning a string/JSON result), so it can be
wrapped by ``crewai.tools.BaseTool`` in a deployment that installs CrewAI;
here it runs standalone. The ledger is opened with SQLite ``mode=ro`` so
the connection physically cannot write, and the tests prove the balance
is unchanged after an estimate.
"""
from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

from .listing_1_1_awu import (StateMutation, Tariff, ToolCall, ToolComplexity,
                              Workload, calculate_awu, price_milli_awu)

ARGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "account_id": {"type": "string", "pattern": r"^[A-Za-z0-9_-]+$"},
        "input_tokens": {"type": "integer", "minimum": 0},
        "output_tokens": {"type": "integer", "minimum": 0},
        "runtime_ms": {"type": "integer", "minimum": 0},
        "tool_complexity": {"type": "string",
                            "enum": [c.name.lower() for c in ToolComplexity]},
        "tool_count": {"type": "integer", "minimum": 0},
        "mutation": {"type": "string",
                     "enum": [m.name.lower() for m in StateMutation]},
    },
    "required": ["account_id", "input_tokens", "output_tokens", "runtime_ms"],
    "additionalProperties": False,
}


def create_usage_ledger(db_path: str, accounts: dict[str, int]) -> None:
    """Create a usage ledger (milli-AWU balances) for demos/tests.

    Production ledgers are written by the billing service (Listing 1.4);
    this helper only seeds one so the read-only tool has data to read.
    """
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS awu_accounts(
                account_id TEXT PRIMARY KEY, balance_milli_awu INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS awu_usage(
                usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL, milli_awu INTEGER NOT NULL,
                description TEXT NOT NULL DEFAULT '');
            """)
        conn.executemany("INSERT OR REPLACE INTO awu_accounts VALUES (?,?)",
                         list(accounts.items()))


class AwuEstimateTool:
    """Read-only AWU estimate tool (CrewAI BaseTool-compatible shape)."""

    name = "awu_usage_estimate"
    description = (
        "Estimate the AWU cost of a proposed workload and report the "
        "account's current balance and historical usage. Read-only: this "
        "tool never debits the account.")
    args_schema = ARGS_SCHEMA

    def __init__(self, ledger_path: str, tariff: Tariff | None = None) -> None:
        if not Path(ledger_path).exists():
            raise FileNotFoundError(f"usage ledger not found: {ledger_path}")
        self.ledger_path = ledger_path
        self.tariff = tariff or Tariff(Decimal("0.02"), "USD")

    def _read_only(self) -> sqlite3.Connection:
        # mode=ro: the driver refuses writes at the connection level.
        uri = f"file:{Path(self.ledger_path).as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def run(self, account_id: str, input_tokens: int, output_tokens: int,
            runtime_ms: int, tool_complexity: str = "query",
            tool_count: int = 0, mutation: str = "read_only") -> dict[str, Any]:
        """Estimate cost; return balance/usage context; debit nothing."""
        try:
            complexity = ToolComplexity[tool_complexity.upper()]
            mutation_kind = StateMutation[mutation.upper()]
        except KeyError as exc:
            raise ValueError(f"unknown tool_complexity/mutation: {exc}") from exc
        workload = Workload(
            input_tokens=input_tokens, output_tokens=output_tokens,
            runtime_ms=runtime_ms, mutation=mutation_kind,
            tool_calls=(ToolCall(complexity, tool_count),) if tool_count else ())
        breakdown = calculate_awu(workload)
        with self._read_only() as conn:
            account = conn.execute(
                "SELECT balance_milli_awu FROM awu_accounts WHERE account_id=?",
                (account_id,)).fetchone()
            if account is None:
                raise KeyError(f"unknown account {account_id!r}")
            usage = conn.execute(
                "SELECT COALESCE(SUM(milli_awu),0), COUNT(*) FROM awu_usage"
                " WHERE account_id=?", (account_id,)).fetchone()
        balance = int(account[0])
        return {
            "account_id": account_id,
            "estimated_milli_awu": breakdown.total_milli,
            "estimated_awu": str(breakdown.total_awu),
            "estimated_price": str(price_milli_awu(breakdown.total_milli, self.tariff)),
            "currency": self.tariff.currency,
            "balance_milli_awu": balance,
            "balance_after_estimate_milli_awu": balance,  # unchanged: read-only
            "affordable": balance >= breakdown.total_milli,
            "historical_usage_milli_awu": int(usage[0]),
            "historical_usage_events": int(usage[1]),
            "debited": False,
        }

    # CrewAI's BaseTool calls _run; keep both entry points identical.
    _run = run

    def run_json(self, arguments: str) -> str:
        """String-in/string-out form, as agent frameworks invoke tools."""
        parsed = json.loads(arguments)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        unknown = set(parsed) - set(ARGS_SCHEMA["properties"])
        if unknown:
            raise ValueError(f"unknown arguments: {sorted(unknown)}")
        return json.dumps(self.run(**parsed), sort_keys=True)
