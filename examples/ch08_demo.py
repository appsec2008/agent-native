"""Chapter 8 demo: edge limiter/router (8.1), refund policy (8.2),
escalation trigger (8.3), fraud scoring (8.4), arbitration crew (8.5).
Run: PYTHONPATH=src python3 examples/ch08_demo.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agentic_enterprise.ch08.arbitration import CaseStore, DisputeCrew
from agentic_enterprise.ch08.edge import (Backend, EdgeGateway,
                                          SessionRouter, SqliteCounterStore,
                                          TokenBucketLimiter)
from agentic_enterprise.ch08.escalation import ConversationStore
from agentic_enterprise.ch08.fraud import DisputeClaim, FraudScorer
from agentic_enterprise.ch08.refund import RefundCase, RefundEngine


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # 8.1 -- edge gateway: shared SQLite counters + sticky routing.
        counters = SqliteCounterStore(os.path.join(tmp, "counters.db"))
        gateway = EdgeGateway(
            TokenBucketLimiter(capacity=3, refill_per_sec=1.0,
                               store=counters),
            TokenBucketLimiter(capacity=100, refill_per_sec=10.0),
            SessionRouter([Backend("edge-a", "http://a"),
                           Backend("edge-b", "http://b")]))
        decisions = [gateway.handle("cust-1", "203.0.113.7", "sess-1")
                     for _ in range(4)]
        assert [d.allowed for d in decisions] == [True, True, True, False]
        assert len({d.backend for d in decisions[:3]}) == 1
        print(f"8.1 session pinned to {decisions[0].backend}; 4th request "
              f"limited ({decisions[3].reason}, retry in "
              f"{decisions[3].retry_after:.1f}s)")

        # 8.2 -- refund policy: tiers, logging, replay under v2.
        refunds = RefundEngine(os.path.join(tmp, "refunds.db"))
        small = refunds.decide(RefundCase(
            "r-1", "cust-1", 2_500, 5, "not_delivered"), "v1")
        mid = refunds.decide(RefundCase(
            "r-2", "cust-2", 7_500, 5, "not_delivered"), "v1")
        assert (small.route, mid.route) == ("auto_approve", "human_review")
        replay = {row["case_id"]: row for row in refunds.replay("v2")}
        assert replay["r-2"]["changed"]
        print(f"8.2 v1: r-1 {small.route}, r-2 {mid.route}; replay under "
              f"v2 flips r-2 to {replay['r-2']['replay_route']}")

        # 8.3 -- repetition + vulnerability escalation.
        conversations = ConversationStore(os.path.join(tmp, "chat.db"))
        decision = None
        for _ in range(3):
            decision = conversations.add_message(
                "conv-1", "customer",
                "where is my refund for the cancelled order please")
        assert decision.escalate
        print(f"8.3 repetition escalates: {decision.reasons[0]}")
        distress = conversations.add_message(
            "conv-2", "customer",
            "I am terrified, this fraud emptied my account and I am in debt")
        assert distress.escalate and "fraud" in distress.signals
        print(f"8.3 vulnerability escalates: {distress.reasons[0]}")

        # 8.4 -- fraud scoring bands + fairness check.
        scorer = FraudScorer(os.path.join(tmp, "fraud.db"))
        scorer.add_account("cust-1", "2020-01-01")
        scorer.add_account("cust-new", "2026-12-01")
        scorer.add_merchant("trusted-shop", 0.05)
        scorer.add_merchant("risky-shop", 0.9)
        for i in range(6):
            scorer.record_history(f"h-{i}", "cust-1", "trusted-shop",
                                  4_000, f"2026-0{i + 1}-15", "purchase")
        for i in range(4):
            scorer.record_history(f"b-{i}", "cust-new", "risky-shop",
                                  3_000, "2026-12-08", "denied")
        clean = scorer.score_claim(DisputeClaim(
            "claim-1", "cust-1", "trusted-shop", 4_500,
            claim_date="2026-12-10", group_label="group-a"))
        risky = scorer.score_claim(DisputeClaim(
            "claim-2", "cust-new", "risky-shop", 90_000,
            reason_code="fraudulent_charge", claim_date="2026-12-10",
            group_label="group-b"))
        assert clean.band == "auto_approve" and risky.band == "escrow"
        print(f"8.4 clean claim score {clean.score} -> {clean.band}; "
              f"risky claim score {risky.score} -> {risky.band} with "
              f"{len(risky.evidence_checklist)} evidence items")
        print(f"8.4 fairness report: {scorer.fairness_report()['note']}")

        # 8.5 -- arbitration crew: triage, proposal, policy, ledger.
        store = CaseStore(os.path.join(tmp, "cases.db"))
        store.add_case("case-1", "cust-1", "trusted-shop", 8_000,
                       "not_delivered", "2026-12-01", "2026-12-20")
        store.add_evidence("ev-1", "case-1", "carrier_exception",
                           "customer", "carrier lost the parcel")
        store.add_evidence("ev-2", "case-1", "receipt", "customer",
                           "paid invoice")
        store.add_evidence("ev-3", "case-1", "merchant_terms", "merchant",
                           "terms exclude carrier delays")
        crew = DisputeCrew(store)
        result = crew.run("case-1", today="2026-12-10")
        assert result.executed and result.proposal.outcome == "refund_full"
        entries = store.ledger_entries("case-1")
        assert sum(e["debit_cents"] for e in entries) == \
            sum(e["credit_cents"] for e in entries) == 8_000
        print(f"8.5 triage urgency={result.triage.urgency}, proposal "
              f"{result.proposal.outcome} citing "
              f"{result.proposal.evidence_citations}, ledger balanced "
              f"at 8000 cents, run log steps "
              f"{[r['step'] for r in store.run_log('case-1')]}")
        print("ch08 demo OK")


if __name__ == "__main__":
    main()
