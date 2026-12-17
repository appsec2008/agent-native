"""Listing 7.1 -- Human-oversight policy gate (Python twin of policy.rego).

The Rego rule in ``policy.rego`` and :class:`PolicyEngine` implement the
same decision semantics:

* ``require_human_oversight`` -- EU + legal effect + high/critical risk;
  high/critical legal-effect action classes in any jurisdiction; payments
  at or above the amount threshold.
* ``deny`` -- prohibited action classes, whatever the approval says.
* ``allow`` -- not denied, and either no oversight is required or a valid,
  unexpired, correctly bound approval token from an authorised approver
  (who is not the actor) is presented.

Python verifies the approval token's HMAC signature -- a step OPA would
receive as pre-verified input fields (``approval_valid`` etc.) -- and then
applies exactly the Rego decision logic.  Every decision is audited in
SQLite.  In production the HMAC key lives in an HSM/KMS and the approver
signs with a hardware-backed key; the token format here (base64url JSON
payload + HMAC-SHA256) keeps the same binding properties: approver,
action id, action class and expiry are all inside the signed payload.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field

RISK_TIERS = ("low", "medium", "high", "critical")
LEGAL_ACTION_CLASSES = {"contract_sign", "legal_filing",
                        "employment_termination", "credit_denial",
                        "benefit_refusal"}
PROHIBITED_ACTION_CLASSES = {"sanctions_evasion", "evidence_destruction",
                             "covert_surveillance"}
PAYMENT_OVERSIGHT_THRESHOLD = 100_000  # currency units


@dataclass
class ActionRequest:
    action_id: str
    action_class: str
    actor: str                       # agent or person proposing the action
    jurisdiction: str = "EU"
    legal_effect: bool = False
    risk_tier: str = "low"
    amount: float = 0.0

    def __post_init__(self) -> None:
        if self.risk_tier not in RISK_TIERS:
            raise ValueError(f"risk_tier must be one of {RISK_TIERS}")


@dataclass
class Decision:
    allowed: bool
    require_human_oversight: bool
    denied: bool
    reasons: list[str] = field(default_factory=list)
    approver: str | None = None


# --------------------------------------------------------------------------
# Approval tokens
# --------------------------------------------------------------------------
def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def issue_approval(secret: bytes, approver: str, action_id: str,
                   action_class: str, ttl_seconds: int = 3600,
                   now: float | None = None) -> str:
    """Mint a signed approval token bound to one action and one approver."""
    now = time.time() if now is None else now
    payload = {"approver": approver, "action_id": action_id,
               "action_class": action_class, "issued_at": now,
               "expires_at": now + ttl_seconds}
    body = _b64(json.dumps(payload, sort_keys=True).encode())
    signature = hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def verify_approval(secret: bytes, token: str) -> dict | None:
    """Return the token payload when the signature is valid, else None."""
    try:
        body, signature = token.rsplit(".", 1)
        expected = hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature):
            return None
        payload = json.loads(_unb64(body))
        if not {"approver", "action_id", "action_class", "expires_at"} <= set(payload):
            return None
        return payload
    except (ValueError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------
# Policy engine
# --------------------------------------------------------------------------
class PolicyEngine:
    def __init__(self, secret: bytes, authorized_approvers: set[str],
                 db_path: str = ":memory:",
                 payment_threshold: float = PAYMENT_OVERSIGHT_THRESHOLD) -> None:
        self._secret = secret
        self.authorized_approvers = set(authorized_approvers)
        self.payment_threshold = payment_threshold
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS policy_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, action_id TEXT,
                    action_class TEXT, actor TEXT, jurisdiction TEXT,
                    legal_effect INTEGER, risk_tier TEXT, amount REAL,
                    allowed INTEGER, require_human_oversight INTEGER,
                    denied INTEGER, approver TEXT, reasons TEXT,
                    decided_at REAL)""")

    # The three predicates below mirror policy.rego rule for rule.
    @staticmethod
    def _denied(req: ActionRequest) -> bool:
        return req.action_class in PROHIBITED_ACTION_CLASSES

    def _require_oversight(self, req: ActionRequest) -> list[str]:
        reasons = []
        if (req.jurisdiction == "EU" and req.legal_effect
                and req.risk_tier in ("high", "critical")):
            reasons.append("EU legal-effect action at high/critical risk "
                           "requires human oversight (GDPR Art. 22 route)")
        if (req.action_class in LEGAL_ACTION_CLASSES
                and req.risk_tier in ("high", "critical")):
            reasons.append(f"{req.action_class} at {req.risk_tier} risk "
                           "requires a human signature")
        if (req.action_class == "payment"
                and req.amount >= self.payment_threshold):
            reasons.append(f"payment of {req.amount:,.0f} reaches the "
                           f"{self.payment_threshold:,.0f} oversight threshold")
        return reasons

    def evaluate(self, req: ActionRequest, approval_token: str | None = None,
                 now: float | None = None) -> Decision:
        now = time.time() if now is None else now
        reasons = self._require_oversight(req)
        require = bool(reasons)
        denied = self._denied(req)
        approver = None
        if denied:
            reasons.append(f"{req.action_class} is a prohibited action class")
            decision = Decision(False, require, True, reasons)
        elif not require:
            reasons.append("no oversight rule matched; action may proceed")
            decision = Decision(True, False, False, reasons)
        else:
            ok, approver, why = self._check_approval(req, approval_token, now)
            reasons.append(why)
            decision = Decision(ok, True, False, reasons, approver=approver)
        self._audit(req, decision, now)
        return decision

    def _check_approval(self, req: ActionRequest, token: str | None,
                        now: float) -> tuple[bool, str | None, str]:
        if not token:
            return False, None, "held: no human approval token presented"
        payload = verify_approval(self._secret, token)
        if payload is None:
            return False, None, "held: approval token signature invalid"
        approver = payload["approver"]
        if payload["action_id"] != req.action_id \
                or payload["action_class"] != req.action_class:
            return False, approver, "held: approval token bound to another action"
        if now >= payload["expires_at"]:
            return False, approver, "held: approval token expired"
        if approver not in self.authorized_approvers:
            return False, approver, f"held: {approver} is not an authorised approver"
        if approver == req.actor:
            return False, approver, "held: approver must differ from the actor"
        return True, approver, f"approved by {approver} with a valid signed token"

    def _audit(self, req: ActionRequest, d: Decision, now: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO policy_audit(action_id,action_class,actor,"
                "jurisdiction,legal_effect,risk_tier,amount,allowed,"
                "require_human_oversight,denied,approver,reasons,decided_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (req.action_id, req.action_class, req.actor, req.jurisdiction,
                 int(req.legal_effect), req.risk_tier, req.amount,
                 int(d.allowed), int(d.require_human_oversight), int(d.denied),
                 d.approver, json.dumps(d.reasons), now))

    def audit_rows(self, action_id: str | None = None) -> list[dict]:
        with self._lock:
            if action_id:
                rows = self._conn.execute(
                    "SELECT * FROM policy_audit WHERE action_id=? ORDER BY id",
                    (action_id,)).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM policy_audit ORDER BY id").fetchall()
        out = []
        for row in rows:
            record = dict(row)
            record["reasons"] = json.loads(record["reasons"])
            out.append(record)
        return out

    def close(self) -> None:
        self._conn.close()
