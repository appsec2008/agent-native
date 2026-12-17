"""Listing 8.2 -- Python refund policy engine.

Hard limits live in deterministic code outside the prompt: amount tiers,
days since purchase, reason codes, fraud flags and identity level decide
whether a refund is auto-approved, routed to a person, or denied.  Every
decision is logged with the rule version that produced it, and historical
cases can be replayed under another rule version so risk teams see the
effect of a threshold change before they ship it.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_CODES = {"defective", "not_delivered", "duplicate_charge",
                "cancelled_subscription", "change_of_mind",
                "fraudulent_charge", "damaged_in_transit", "wrong_item"}
# Reasons that stay eligible long after purchase (statutory / scheme rights).
LONG_WINDOW_REASONS = {"defective", "fraudulent_charge", "duplicate_charge"}
SEVERE_FRAUD_FLAGS = {"confirmed_fraud", "account_takeover", "sanctions_hit"}


@dataclass
class RefundCase:
    case_id: str
    customer_id: str
    amount_cents: int
    days_since_purchase: int
    reason_code: str
    fraud_flags: list[str] = field(default_factory=list)
    identity_level: int = 2          # 0 anonymous .. 3 step-up verified
    prior_refunds_90d: int = 0

    def __post_init__(self) -> None:
        if self.reason_code not in REASON_CODES:
            raise ValueError(f"unknown reason_code {self.reason_code!r}")
        if self.amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        if self.days_since_purchase < 0:
            raise ValueError("days_since_purchase must be non-negative")


@dataclass(frozen=True)
class RuleSet:
    version: str
    auto_approve_limit_cents: int = 5_000        # EUR 50
    human_review_limit_cents: int = 50_000       # above -> always a person
    standard_window_days: int = 30
    long_window_days: int = 365
    max_prior_refunds_auto: int = 2
    min_identity_for_auto: int = 1


RULESETS: dict[str, RuleSet] = {
    "v1": RuleSet(version="v1"),
    # v2: finance raised the auto limit after a quarter of clean data and
    # tightened repeat-refund automation.
    "v2": RuleSet(version="v2", auto_approve_limit_cents=10_000,
                  max_prior_refunds_auto=1),
}


@dataclass
class RefundDecision:
    case_id: str
    route: str                 # "auto_approve" | "human_review" | "deny"
    reasons: list[str]
    rule_version: str


def evaluate(case: RefundCase, rules: RuleSet) -> RefundDecision:
    """Pure rule evaluation: same case + same rules -> same decision."""
    reasons: list[str] = []
    severe = SEVERE_FRAUD_FLAGS & set(case.fraud_flags)
    if severe:
        return RefundDecision(case.case_id, "deny",
                              [f"severe fraud flag present: {sorted(severe)}"],
                              rules.version)
    window = (rules.long_window_days if case.reason_code in LONG_WINDOW_REASONS
              else rules.standard_window_days)
    if case.days_since_purchase > window:
        return RefundDecision(
            case.case_id, "deny",
            [f"{case.days_since_purchase} days since purchase exceeds the "
             f"{window}-day window for {case.reason_code}"], rules.version)
    if case.fraud_flags:
        reasons.append(f"fraud flags need a person: {case.fraud_flags}")
        return RefundDecision(case.case_id, "human_review", reasons,
                              rules.version)
    if case.amount_cents > rules.human_review_limit_cents:
        reasons.append(f"amount {case.amount_cents} cents exceeds the "
                       f"{rules.human_review_limit_cents}-cent human threshold")
        return RefundDecision(case.case_id, "human_review", reasons,
                              rules.version)
    if case.amount_cents > rules.auto_approve_limit_cents:
        reasons.append(f"amount {case.amount_cents} cents exceeds the "
                       f"{rules.auto_approve_limit_cents}-cent auto limit")
        return RefundDecision(case.case_id, "human_review", reasons,
                              rules.version)
    if case.prior_refunds_90d > rules.max_prior_refunds_auto:
        reasons.append(f"{case.prior_refunds_90d} refunds in 90 days exceeds "
                       f"the auto limit of {rules.max_prior_refunds_auto}")
        return RefundDecision(case.case_id, "human_review", reasons,
                              rules.version)
    if case.identity_level < rules.min_identity_for_auto:
        reasons.append("identity level too low for automatic refund; "
                       "step-up authentication or human review required")
        return RefundDecision(case.case_id, "human_review", reasons,
                              rules.version)
    reasons.append(
        f"within {window}-day window, amount at or under the "
        f"{rules.auto_approve_limit_cents}-cent auto limit, no fraud flags")
    return RefundDecision(case.case_id, "auto_approve", reasons, rules.version)


class RefundEngine:
    """Evaluates cases and logs every decision with its rule version."""

    def __init__(self, db_path: str = ":memory:",
                 rulesets: dict[str, RuleSet] | None = None) -> None:
        self.rulesets = rulesets or RULESETS
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS refund_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT,
                    customer_id TEXT, case_json TEXT, route TEXT,
                    reasons TEXT, rule_version TEXT, decided_at TEXT)""")

    def decide(self, case: RefundCase, rule_version: str = "v1") -> RefundDecision:
        rules = self.rulesets[rule_version]
        decision = evaluate(case, rules)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO refund_decisions(case_id,customer_id,case_json,"
                "route,reasons,rule_version,decided_at) VALUES (?,?,?,?,?,?,?)",
                (case.case_id, case.customer_id,
                 json.dumps(vars(case)), decision.route,
                 json.dumps(decision.reasons), decision.rule_version,
                 datetime.now(timezone.utc).isoformat()))
        return decision

    def history(self, case_id: str | None = None) -> list[dict]:
        with self._lock:
            if case_id:
                rows = self._conn.execute(
                    "SELECT * FROM refund_decisions WHERE case_id=?"
                    " ORDER BY id", (case_id,)).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM refund_decisions ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def replay(self, rule_version: str) -> list[dict]:
        """Re-evaluate every logged case under ``rule_version``.

        Returns one row per distinct case showing the route originally
        logged, the route the replayed rules produce, and whether the
        outcome changes -- the pre-ship impact report for a rule change.
        Replay never writes new decisions.
        """
        rules = self.rulesets[rule_version]
        latest: dict[str, dict] = {}
        for row in self.history():
            latest[row["case_id"]] = row
        report = []
        for case_id, row in sorted(latest.items()):
            case = RefundCase(**json.loads(row["case_json"]))
            replayed = evaluate(case, rules)
            report.append({
                "case_id": case_id,
                "original_route": row["route"],
                "original_rule_version": row["rule_version"],
                "replay_route": replayed.route,
                "replay_rule_version": rule_version,
                "changed": replayed.route != row["route"],
                "reasons": replayed.reasons,
            })
        return report

    def close(self) -> None:
        self._conn.close()
