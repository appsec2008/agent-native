"""Listing 8.5 -- Dispute arbitration crew (CrewAI-style role separation).

Triage and arbitration are separate deterministic agents -- classes with
distinct tools and duties, no LLM -- mirroring the CrewAI crew the chapter
describes while keeping every step reproducible:

* :class:`TriageAgent` gathers facts from the case database and classifies
  urgency (amount, scheme deadline, vulnerability, fraud band).
* :class:`ArbitrationAgent` weighs the evidence records and proposes an
  outcome, citing the exact evidence record IDs behind the proposal.
* A policy gate plus, where required, a recorded human approval stand
  between the proposal and any money movement; the ledger write is
  double-entry and idempotent per case.
* Every run is logged with framework/model/prompt versions, tool calls
  and policy decisions, so auditors reconstruct the case without chat text.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

FRAMEWORK_VERSION = "deterministic-crew 1.0 (CrewAI-style roles)"
MODEL_VERSION = "none-deterministic"
PROMPT_VERSION = "n/a-no-prompt"
AUTO_EXECUTE_LIMIT_CENTS = 20_000        # above this a person approves
EVIDENCE_WEIGHTS = {                     # probative weight by record kind
    "delivery_proof": 3.0, "carrier_exception": 3.0, "receipt": 1.0,
    "cancellation_notice": 3.0, "merchant_terms": 1.0,
    "customer_statement": 1.0, "photo_evidence": 2.0,
    "refund_already_issued": 4.0, "tracking_scan": 2.0,
    "chat_transcript": 1.0,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TriageReport:
    case_id: str
    category: str
    urgency: str                 # "low" | "normal" | "high" | "critical"
    urgency_reasons: list[str]
    facts: dict
    evidence_ids: list[str]


@dataclass
class Proposal:
    case_id: str
    outcome: str                 # refund_full|refund_partial|deny|escrow
    amount_cents: int
    rationale: str
    evidence_citations: list[str]
    customer_score: float
    merchant_score: float


@dataclass
class CrewResult:
    case_id: str
    triage: TriageReport
    proposal: Proposal
    policy_allowed: bool
    human_approval_required: bool
    executed: bool
    ledger_entry_ids: list[int] = field(default_factory=list)
    status: str = ""


class CaseStore:
    """Cases, evidence, approvals, ledger and run log in one SQLite file."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY, customer_id TEXT,
                    merchant_id TEXT, amount_cents INTEGER, reason_code TEXT,
                    opened_on TEXT, deadline_on TEXT, fraud_band TEXT,
                    vulnerability TEXT, status TEXT DEFAULT 'open');
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY, case_id TEXT, kind TEXT,
                    supports TEXT, summary TEXT, recorded_at TEXT);
                CREATE TABLE IF NOT EXISTS approvals (
                    case_id TEXT PRIMARY KEY, approver TEXT, approved_at TEXT);
                CREATE TABLE IF NOT EXISTS ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT,
                    account TEXT, debit_cents INTEGER, credit_cents INTEGER,
                    memo TEXT, recorded_at TEXT,
                    UNIQUE(case_id, account));
                CREATE TABLE IF NOT EXISTS run_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT,
                    step TEXT, actor TEXT, detail TEXT,
                    framework_version TEXT, model_version TEXT,
                    prompt_version TEXT, recorded_at TEXT);""")

    def add_case(self, case_id: str, customer_id: str, merchant_id: str,
                 amount_cents: int, reason_code: str, opened_on: str,
                 deadline_on: str, fraud_band: str = "auto_approve",
                 vulnerability: str = "") -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,'open')",
                (case_id, customer_id, merchant_id, amount_cents, reason_code,
                 opened_on, deadline_on, fraud_band, vulnerability))

    def add_evidence(self, evidence_id: str, case_id: str, kind: str,
                     supports: str, summary: str) -> None:
        if kind not in EVIDENCE_WEIGHTS:
            raise ValueError(f"unknown evidence kind {kind!r}")
        if supports not in ("customer", "merchant"):
            raise ValueError("supports must be 'customer' or 'merchant'")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO evidence VALUES (?,?,?,?,?,?)",
                (evidence_id, case_id, kind, supports, summary, _now()))

    def get_case(self, case_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return dict(row)

    def evidence_for(self, case_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evidence WHERE case_id=? ORDER BY evidence_id",
                (case_id,)).fetchall()
        return [dict(r) for r in rows]

    def record_approval(self, case_id: str, approver: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO approvals VALUES (?,?,?)",
                (case_id, approver, _now()))

    def approval_for(self, case_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE case_id=?",
                (case_id,)).fetchone()
        return dict(row) if row else None

    def log(self, case_id: str, step: str, actor: str, detail: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO run_log(case_id,step,actor,detail,"
                "framework_version,model_version,prompt_version,recorded_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (case_id, step, actor, json.dumps(detail), FRAMEWORK_VERSION,
                 MODEL_VERSION, PROMPT_VERSION, _now()))

    def run_log(self, case_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM run_log WHERE case_id=? ORDER BY id",
                (case_id,)).fetchall()
        out = []
        for row in rows:
            record = dict(row)
            record["detail"] = json.loads(record["detail"])
            out.append(record)
        return out

    def ledger_entries(self, case_id: str | None = None) -> list[dict]:
        with self._lock:
            if case_id:
                rows = self._conn.execute(
                    "SELECT * FROM ledger WHERE case_id=? ORDER BY id",
                    (case_id,)).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM ledger ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def set_status(self, case_id: str, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE cases SET status=? WHERE case_id=?", (status, case_id))

    def close(self) -> None:
        self._conn.close()


class TriageAgent:
    """Gathers facts and classifies urgency; never proposes an outcome."""

    name = "triage-agent"

    def __init__(self, store: CaseStore) -> None:
        self.store = store

    def run(self, case_id: str, today: str | None = None) -> TriageReport:
        case = self.store.get_case(case_id)
        evidence = self.store.evidence_for(case_id)
        today_date = date.fromisoformat(today or date.today().isoformat())
        days_to_deadline = (date.fromisoformat(case["deadline_on"])
                            - today_date).days
        reasons, points = [], 0
        if days_to_deadline <= 3:
            points += 3
            reasons.append(f"scheme deadline in {days_to_deadline} days")
        elif days_to_deadline <= 10:
            points += 1
            reasons.append(f"scheme deadline in {days_to_deadline} days")
        if case["amount_cents"] >= 50_000:
            points += 2
            reasons.append("amount at or above EUR 500")
        elif case["amount_cents"] >= 10_000:
            points += 1
            reasons.append("amount at or above EUR 100")
        if case["vulnerability"]:
            points += 2
            reasons.append(f"vulnerability signal: {case['vulnerability']}")
        if case["fraud_band"] == "escrow":
            points += 2
            reasons.append("fraud score in the escrow band")
        elif case["fraud_band"] == "investigator":
            points += 1
            reasons.append("fraud score needs an investigator")
        urgency = ("critical" if points >= 5 else "high" if points >= 3
                   else "normal" if points >= 1 else "low")
        report = TriageReport(
            case_id=case_id, category=case["reason_code"], urgency=urgency,
            urgency_reasons=reasons or ["no urgency factor present"],
            facts={**case, "days_to_deadline": days_to_deadline,
                   "evidence_count": len(evidence)},
            evidence_ids=[e["evidence_id"] for e in evidence])
        self.store.log(case_id, "triage", self.name,
                       {"tool_call": "case_db.read", "urgency": urgency,
                        "reasons": report.urgency_reasons,
                        "evidence_ids": report.evidence_ids})
        return report


class ArbitrationAgent:
    """Weighs evidence and proposes an outcome with record citations."""

    name = "arbitration-agent"

    def __init__(self, store: CaseStore) -> None:
        self.store = store

    def propose(self, triage: TriageReport) -> Proposal:
        case = triage.facts
        evidence = self.store.evidence_for(triage.case_id)
        customer = sum(EVIDENCE_WEIGHTS[e["kind"]] for e in evidence
                       if e["supports"] == "customer")
        merchant = sum(EVIDENCE_WEIGHTS[e["kind"]] for e in evidence
                       if e["supports"] == "merchant")
        citations = [e["evidence_id"] for e in evidence]
        amount = case["amount_cents"]
        if any(e["kind"] == "refund_already_issued" for e in evidence):
            outcome, pay = "deny", 0
            rationale = "merchant record shows the refund was already issued"
        elif not evidence:
            outcome, pay = "escrow", amount
            rationale = "no evidence on file; hold funds pending documents"
        elif customer >= merchant + 2:
            outcome, pay = "refund_full", amount
            rationale = (f"customer evidence outweighs merchant evidence "
                         f"{customer:g} to {merchant:g}")
        elif merchant >= customer + 2:
            outcome, pay = "deny", 0
            rationale = (f"merchant evidence outweighs customer evidence "
                         f"{merchant:g} to {customer:g}")
        elif customer > merchant:
            outcome, pay = "refund_partial", amount // 2
            rationale = (f"evidence is close ({customer:g} to {merchant:g}); "
                         "split the loss")
        else:
            outcome, pay = "escrow", amount
            rationale = (f"evidence is tied ({customer:g} to {merchant:g}); "
                         "escrow until one side produces decisive records")
        proposal = Proposal(triage.case_id, outcome, pay, rationale,
                            citations, customer, merchant)
        self.store.log(triage.case_id, "arbitration", self.name,
                       {"tool_call": "evidence_db.read", "outcome": outcome,
                        "amount_cents": pay, "rationale": rationale,
                        "evidence_citations": citations})
        return proposal


class PolicyGate:
    """Deterministic gate between a proposal and money movement."""

    name = "policy-gate"

    def __init__(self, store: CaseStore,
                 auto_limit_cents: int = AUTO_EXECUTE_LIMIT_CENTS) -> None:
        self.store = store
        self.auto_limit_cents = auto_limit_cents

    def check(self, proposal: Proposal, triage: TriageReport) -> dict:
        reasons, human_required = [], False
        if proposal.outcome in ("refund_full", "refund_partial", "escrow") \
                and proposal.amount_cents > self.auto_limit_cents:
            human_required = True
            reasons.append(f"amount {proposal.amount_cents} cents exceeds "
                           f"the {self.auto_limit_cents}-cent auto limit")
        if proposal.outcome == "deny" and triage.facts["amount_cents"] \
                > self.auto_limit_cents:
            human_required = True
            reasons.append("high-value denial needs a person before the "
                           "customer is refused")
        if triage.facts["fraud_band"] == "escrow" \
                and proposal.outcome.startswith("refund"):
            human_required = True
            reasons.append("fraud escrow band: investigator sign-off required")
        if triage.facts["vulnerability"] and proposal.outcome == "deny":
            human_required = True
            reasons.append("vulnerable customer: denial needs human review")
        approval = self.store.approval_for(proposal.case_id)
        allowed = (not human_required) or approval is not None
        if human_required and approval:
            reasons.append(f"human approval recorded from {approval['approver']}")
        elif human_required:
            reasons.append("held for human approval; no money moves yet")
        else:
            reasons.append("within policy auto-execute limits")
        decision = {"allowed": allowed, "human_required": human_required,
                    "reasons": reasons,
                    "approver": approval["approver"] if approval else None}
        self.store.log(proposal.case_id, "policy", self.name, decision)
        return decision


class DisputeCrew:
    """Orchestrates triage -> arbitration -> policy -> ledger execution."""

    def __init__(self, store: CaseStore) -> None:
        self.store = store
        self.triage_agent = TriageAgent(store)
        self.arbitration_agent = ArbitrationAgent(store)
        self.policy_gate = PolicyGate(store)

    def run(self, case_id: str, human_approver: str | None = None,
            today: str | None = None) -> CrewResult:
        if human_approver:
            self.store.record_approval(case_id, human_approver)
            self.store.log(case_id, "human_approval", human_approver,
                           {"tool_call": "approval.record"})
        triage = self.triage_agent.run(case_id, today=today)
        proposal = self.arbitration_agent.propose(triage)
        gate = self.policy_gate.check(proposal, triage)
        executed, entry_ids = False, []
        if gate["allowed"]:
            entry_ids = self._execute(proposal, triage)
            executed = True
            status = {"refund_full": "refunded", "refund_partial": "partially_refunded",
                      "deny": "denied", "escrow": "in_escrow"}[proposal.outcome]
        else:
            status = "awaiting_human_approval"
        self.store.set_status(case_id, status)
        self.store.log(case_id, "execution", "crew-orchestrator",
                       {"executed": executed, "status": status,
                        "ledger_entry_ids": entry_ids})
        return CrewResult(case_id, triage, proposal, gate["allowed"],
                          gate["human_required"], executed, entry_ids, status)

    def _execute(self, proposal: Proposal, triage: TriageReport) -> list[int]:
        """Double-entry ledger write, idempotent per case and account."""
        if proposal.outcome == "deny" or proposal.amount_cents == 0:
            return []
        case = triage.facts
        if proposal.outcome == "escrow":
            debit_account = f"escrow:{case['merchant_id']}"
            credit_account = f"customer:{case['customer_id']}:pending"
        else:
            debit_account = f"merchant_payable:{case['merchant_id']}"
            credit_account = f"customer:{case['customer_id']}"
        rows = [(debit_account, proposal.amount_cents, 0),
                (credit_account, 0, proposal.amount_cents)]
        ids = []
        with self.store._lock, self.store._conn:
            for account, debit, credit in rows:
                cur = self.store._conn.execute(
                    "INSERT OR IGNORE INTO ledger(case_id,account,debit_cents,"
                    "credit_cents,memo,recorded_at) VALUES (?,?,?,?,?,?)",
                    (proposal.case_id, account, debit, credit,
                     f"{proposal.outcome}: {proposal.rationale}", _now()))
                if cur.lastrowid and cur.rowcount:
                    ids.append(cur.lastrowid)
        if not ids:   # already executed: return the original entry ids
            ids = [e["id"] for e in self.store.ledger_entries(proposal.case_id)]
        return ids
