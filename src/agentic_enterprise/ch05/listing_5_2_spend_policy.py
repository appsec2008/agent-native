"""Listing 5.2 -- Market-aware spend policy with hard cap and human review.

Chapter context (section 5.6): static limits fit real prices poorly -- a flat
hotel cap fails in a conference city and allows waste in a low-price town.
Policy owners compare a request with a current market rate for the category,
place, and date, then apply a company leniency factor. The chapter's compact
teaching function is::

    def decide(request, policy, market_rate):
        cap = market_rate(request.category, request.city, request.date)
        limit = min(policy.hard_cap, cap * policy.leniency)
        if request.amount <= limit and request.receipt_present:
            return {"decision": "approve", "limit": round(limit, 2)}
        return {"decision": "review", ...}

This module expands that miniature into a working policy engine. Market
rates live in SQLite keyed by (category, city, date) with a most-recent-rate
fallback inside a freshness window; money is integer cents so limits never
drift through float rounding; decisions are approve / review / reject with
explicit reasons (a hard cap really is hard, a missing receipt or an
above-market amount goes to a person, an unknown market rate goes to a
person rather than auto-approving blind); every decision writes an audit row
carrying the inputs, the rate used, and the limit applied, so reviewers can
replay why the engine decided as it did. Batch evaluation summarises a run.
This is a teaching implementation, not Brex source code or a description of
Brex internals, exactly as the chapter states.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

_SCHEMA = """
CREATE TABLE IF NOT EXISTS market_rates (
    category TEXT NOT NULL,
    city TEXT NOT NULL,
    rate_date TEXT NOT NULL,
    rate_cents INTEGER NOT NULL CHECK (rate_cents > 0),
    source TEXT NOT NULL DEFAULT 'manual',
    PRIMARY KEY (category, city, rate_date)
);
CREATE TABLE IF NOT EXISTS spend_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee TEXT NOT NULL,
    category TEXT NOT NULL,
    city TEXT NOT NULL,
    spend_date TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    receipt_present INTEGER NOT NULL,
    market_rate_cents INTEGER,
    limit_cents INTEGER,
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'review', 'reject')),
    reasons TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@dataclass(frozen=True)
class SpendRequest:
    employee: str
    category: str
    city: str
    spend_date: str  # ISO date, YYYY-MM-DD
    amount_cents: int
    receipt_present: bool


@dataclass(frozen=True)
class SpendPolicy:
    hard_cap_cents: int
    leniency: float = 1.15            # approve up to 115% of market rate
    receipt_required_above_cents: int = 2_500
    rate_freshness_days: int = 30     # oldest usable market rate


@dataclass(frozen=True)
class SpendDecision:
    decision: str                     # approve | review | reject
    limit_cents: Optional[int]
    market_rate_cents: Optional[int]
    reasons: list[str] = field(default_factory=list)


def decide(request: SpendRequest, policy: SpendPolicy,
           market_rate: Callable[[str, str, str], Optional[int]]) -> SpendDecision:
    """The chapter's decision logic, expanded with reject paths and reasons."""
    reasons: list[str] = []
    if request.amount_cents <= 0:
        return SpendDecision("reject", None, None,
                             ["amount must be positive"])
    rate = market_rate(request.category, request.city, request.spend_date)
    if rate is None:
        return SpendDecision(
            "review", None, None,
            [f"no current market rate for {request.category} in "
             f"{request.city}; a person must price this request"])
    limit = min(policy.hard_cap_cents, round(rate * policy.leniency))
    if request.amount_cents > policy.hard_cap_cents:
        return SpendDecision(
            "reject", limit, rate,
            [f"amount {request.amount_cents} exceeds hard cap "
             f"{policy.hard_cap_cents}"])
    receipt_needed = request.amount_cents > policy.receipt_required_above_cents
    if request.amount_cents <= limit and (request.receipt_present
                                          or not receipt_needed):
        reasons.append(
            f"amount within limit {limit} "
            f"(market {rate} x leniency {policy.leniency}, "
            f"hard cap {policy.hard_cap_cents})")
        if receipt_needed:
            reasons.append("receipt present")
        return SpendDecision("approve", limit, rate, reasons)
    if request.amount_cents > limit:
        reasons.append(
            f"amount {request.amount_cents} above market-aware limit {limit}")
    if receipt_needed and not request.receipt_present:
        reasons.append("receipt missing for amount above "
                       f"{policy.receipt_required_above_cents}")
    return SpendDecision("review", limit, rate, reasons)


class SpendPolicyEngine:
    """SQLite-backed market rates, decision audit, and batch evaluation."""

    def __init__(self, db_path: Union[str, Path] = ":memory:",
                 policy: Optional[SpendPolicy] = None) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.policy = policy or SpendPolicy(hard_cap_cents=50_000)

    def close(self) -> None:
        self._conn.close()

    def upsert_market_rate(self, category: str, city: str, rate_date: str,
                           rate_cents: int, source: str = "manual") -> None:
        date.fromisoformat(rate_date)  # validates ISO format
        if rate_cents <= 0:
            raise ValueError("rate_cents must be positive")
        with self._conn:
            self._conn.execute(
                "INSERT INTO market_rates VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(category, city, rate_date) DO UPDATE SET"
                " rate_cents = excluded.rate_cents, source = excluded.source",
                (category, city, rate_date, rate_cents, source),
            )

    def market_rate(self, category: str, city: str,
                    spend_date: str) -> Optional[int]:
        """Exact-date rate, else the freshest earlier rate inside the window."""
        spend = date.fromisoformat(spend_date)
        earliest = (spend - timedelta(days=self.policy.rate_freshness_days)).isoformat()
        row = self._conn.execute(
            "SELECT rate_cents FROM market_rates"
            " WHERE category = ? AND city = ?"
            "   AND rate_date <= ? AND rate_date >= ?"
            " ORDER BY rate_date DESC LIMIT 1",
            (category, city, spend_date, earliest),
        ).fetchone()
        return row[0] if row else None

    def evaluate(self, request: SpendRequest) -> SpendDecision:
        decision = decide(request, self.policy, self.market_rate)
        with self._conn:
            self._conn.execute(
                "INSERT INTO spend_decisions"
                " (employee, category, city, spend_date, amount_cents,"
                "  receipt_present, market_rate_cents, limit_cents,"
                "  decision, reasons)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (request.employee, request.category, request.city,
                 request.spend_date, request.amount_cents,
                 int(request.receipt_present), decision.market_rate_cents,
                 decision.limit_cents, decision.decision,
                 "; ".join(decision.reasons)),
            )
        return decision

    def evaluate_batch(self, requests: Iterable[SpendRequest]) -> dict:
        """Evaluate many requests; returns decisions plus outcome counts."""
        decisions = [self.evaluate(request) for request in requests]
        counts = Counter(d.decision for d in decisions)
        return {
            "decisions": decisions,
            "counts": {name: counts.get(name, 0)
                       for name in ("approve", "review", "reject")},
            "approved_cents": sum(
                request.amount_cents
                for request, d in zip(requests, decisions)
                if d.decision == "approve"
            ) if isinstance(requests, list) else None,
        }

    def decision_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM spend_decisions ORDER BY decision_id")]
