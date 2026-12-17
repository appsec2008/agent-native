"""Listing 8.4 -- Fraud risk scoring for dispute claims.

Feature-based scoring over governed data in SQLite: claim amount against
the customer's own history, claim velocity, account age, prior dispute
outcomes and merchant risk.  Each feature contributes explained points to
a 0-100 score; calibrated bands route the claim to auto-approve, an
investigator, or conditional escrow, with an evidence checklist the
customer receives either way.  A fairness helper computes approval rates
by customer group (the four-fifths check) so teams can test outcomes
across groups and correct features that punish legitimate behaviour.
Group labels are stored for audit only and are never a scoring feature.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

# Calibrated bands (points): below -> auto-approve; middle -> investigator;
# at/above the top band -> conditional escrow pending evidence.
AUTO_APPROVE_BELOW = 30
ESCROW_AT_OR_ABOVE = 65


@dataclass
class DisputeClaim:
    claim_id: str
    customer_id: str
    merchant_id: str
    amount_cents: int
    reason_code: str = "not_delivered"
    claim_date: str = ""             # ISO date; defaults to today
    group_label: str = ""            # audit-only, never scored

    def __post_init__(self) -> None:
        if self.amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        self.claim_date = self.claim_date or date.today().isoformat()
        date.fromisoformat(self.claim_date)   # validate


@dataclass
class RiskScore:
    claim_id: str
    score: float                     # 0..100
    band: str                        # "auto_approve" | "investigator" | "escrow"
    contributions: dict[str, float]  # feature -> points, for explanation
    features: dict[str, float]
    evidence_checklist: list[str] = field(default_factory=list)


def evidence_checklist(claim: DisputeClaim, band: str,
                       features: dict[str, float]) -> list[str]:
    items = ["order confirmation or receipt",
             "merchant communication thread"]
    if claim.reason_code == "not_delivered":
        items += ["delivery tracking record", "proof of non-delivery or "
                  "carrier exception notice"]
    elif claim.reason_code == "fraudulent_charge":
        items += ["signed statement that the charge was not authorised",
                  "device and session history for the transaction date"]
    elif claim.reason_code == "defective":
        items += ["photographs of the defect", "return shipping receipt"]
    elif claim.reason_code == "cancelled_subscription":
        items += ["cancellation confirmation with date"]
    if claim.amount_cents >= 50_000:
        items.append("government-issued identity verification (step-up)")
    if features.get("velocity_30d", 0) >= 3:
        items.append("explanation covering the recent cluster of claims")
    if band == "escrow":
        items.append("acknowledgement that funds sit in conditional escrow "
                     "until evidence review completes")
    return items


class FraudScorer:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    customer_id TEXT PRIMARY KEY, opened_on TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS merchants (
                    merchant_id TEXT PRIMARY KEY, risk REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS claim_history (
                    claim_id TEXT PRIMARY KEY, customer_id TEXT,
                    merchant_id TEXT, amount_cents INTEGER, claim_date TEXT,
                    outcome TEXT);
                CREATE TABLE IF NOT EXISTS scored_claims (
                    claim_id TEXT PRIMARY KEY, customer_id TEXT,
                    merchant_id TEXT, amount_cents INTEGER, score REAL,
                    band TEXT, contributions TEXT, features TEXT,
                    checklist TEXT, group_label TEXT, scored_at TEXT);""")

    # -- governed reference data -----------------------------------------
    def add_account(self, customer_id: str, opened_on: str) -> None:
        date.fromisoformat(opened_on)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO accounts VALUES (?,?)",
                (customer_id, opened_on))

    def add_merchant(self, merchant_id: str, risk: float) -> None:
        if not 0.0 <= risk <= 1.0:
            raise ValueError("merchant risk must be within [0, 1]")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO merchants VALUES (?,?)",
                (merchant_id, risk))

    def record_history(self, claim_id: str, customer_id: str,
                       merchant_id: str, amount_cents: int, claim_date: str,
                       outcome: str = "approved") -> None:
        """Record a past claim/transaction amount for feature computation."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO claim_history VALUES (?,?,?,?,?,?)",
                (claim_id, customer_id, merchant_id, amount_cents,
                 claim_date, outcome))

    # -- scoring ----------------------------------------------------------
    def _features(self, claim: DisputeClaim) -> dict[str, float]:
        claim_day = date.fromisoformat(claim.claim_date)
        with self._lock:
            account = self._conn.execute(
                "SELECT opened_on FROM accounts WHERE customer_id=?",
                (claim.customer_id,)).fetchone()
            merchant = self._conn.execute(
                "SELECT risk FROM merchants WHERE merchant_id=?",
                (claim.merchant_id,)).fetchone()
            history = self._conn.execute(
                "SELECT amount_cents, claim_date, outcome FROM claim_history"
                " WHERE customer_id=? AND claim_date<=?",
                (claim.customer_id, claim.claim_date)).fetchall()
        amounts = [r["amount_cents"] for r in history]
        median = statistics.median(amounts) if amounts else float(claim.amount_cents)
        account_age = ((claim_day - date.fromisoformat(account["opened_on"])).days
                       if account else 0)
        velocity_7d = velocity_30d = prior_disputes = denied = 0
        for row in history:
            age = (claim_day - date.fromisoformat(row["claim_date"])).days
            if age <= 7:
                velocity_7d += 1
            if age <= 30:
                velocity_30d += 1
            if row["outcome"] in ("approved", "denied", "escrow_released"):
                prior_disputes += 1
            if row["outcome"] == "denied":
                denied += 1
        return {
            "amount_ratio": claim.amount_cents / median if median else 1.0,
            "median_history_cents": float(median),
            "velocity_7d": float(velocity_7d),
            "velocity_30d": float(velocity_30d),
            "account_age_days": float(account_age),
            "prior_disputes": float(prior_disputes),
            "prior_denied_ratio": denied / prior_disputes if prior_disputes else 0.0,
            "merchant_risk": float(merchant["risk"]) if merchant else 0.5,
            "history_count": float(len(amounts)),
        }

    @staticmethod
    def _contributions(f: dict[str, float]) -> dict[str, float]:
        c: dict[str, float] = {}
        ratio = f["amount_ratio"]
        c["amount_vs_history"] = (0.0 if ratio <= 1.5 else
                                  10.0 if ratio <= 3 else
                                  20.0 if ratio <= 6 else 30.0)
        c["velocity"] = min(25.0, f["velocity_7d"] * 8.0
                            + max(0.0, f["velocity_30d"] - f["velocity_7d"]) * 3.0)
        age = f["account_age_days"]
        c["account_age"] = (20.0 if age < 30 else 12.0 if age < 90 else
                            5.0 if age < 365 else 0.0)
        c["prior_disputes"] = min(15.0, f["prior_disputes"] * 3.0
                                  + f["prior_denied_ratio"] * 10.0)
        c["merchant_risk"] = round(f["merchant_risk"] * 20.0, 2)
        if f["history_count"] == 0:
            c["no_history"] = 5.0
        return c

    def score_claim(self, claim: DisputeClaim) -> RiskScore:
        features = self._features(claim)
        contributions = self._contributions(features)
        score = round(min(100.0, sum(contributions.values())), 2)
        band = ("auto_approve" if score < AUTO_APPROVE_BELOW else
                "escrow" if score >= ESCROW_AT_OR_ABOVE else "investigator")
        checklist = evidence_checklist(claim, band, features)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO scored_claims VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (claim.claim_id, claim.customer_id, claim.merchant_id,
                 claim.amount_cents, score, band, json.dumps(contributions),
                 json.dumps(features), json.dumps(checklist),
                 claim.group_label, datetime.now(timezone.utc).isoformat()))
        return RiskScore(claim.claim_id, score, band, contributions,
                         features, checklist)

    def scored(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scored_claims ORDER BY claim_id").fetchall()
        return [dict(r) for r in rows]

    def fairness_report(self) -> dict:
        """Approval rates by audit group over scored claims."""
        records = [(r["group_label"], r["band"] == "auto_approve")
                   for r in self.scored() if r["group_label"]]
        return fairness_check(records)

    def close(self) -> None:
        self._conn.close()


def fairness_check(records: list[tuple[str, bool]]) -> dict:
    """Four-fifths check: flag when the lowest group approval rate falls
    below 80% of the highest.  Records are (group, approved) pairs."""
    groups: dict[str, list[bool]] = {}
    for group, approved in records:
        groups.setdefault(group, []).append(bool(approved))
    rates = {g: {"n": len(v), "approved": sum(v),
                 "rate": round(sum(v) / len(v), 4) if v else 0.0}
             for g, v in sorted(groups.items())}
    if len(rates) < 2:
        return {"groups": rates, "disparity_ratio": 1.0, "flagged": False,
                "note": "fewer than two groups; no comparison possible"}
    values = [r["rate"] for r in rates.values()]
    ratio = min(values) / max(values) if max(values) > 0 else 1.0
    return {"groups": rates, "disparity_ratio": round(ratio, 4),
            "flagged": ratio < 0.8,
            "note": ("lowest group rate is below 80% of the highest; "
                     "investigate features before shipping"
                     if ratio < 0.8 else
                     "group approval rates within the four-fifths band")}
