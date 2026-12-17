"""Tests for Chapter 8 listings 8.1-8.5."""
import os
import tempfile
import threading
import unittest

from agentic_enterprise.ch08.arbitration import CaseStore, DisputeCrew
from agentic_enterprise.ch08.edge import (Backend, EdgeGateway, SessionRouter,
                                          SqliteCounterStore,
                                          TokenBucketLimiter)
from agentic_enterprise.ch08.escalation import (ConversationStore,
                                                assess_messages, jaccard,
                                                sentiment_score, shingles,
                                                vulnerability_signals)
from agentic_enterprise.ch08.fraud import (DisputeClaim, FraudScorer,
                                           fairness_check)
from agentic_enterprise.ch08.refund import RefundCase, RefundEngine


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestEdge(unittest.TestCase):
    def test_token_bucket_refill_with_injected_clock(self):
        clock = FakeClock()
        limiter = TokenBucketLimiter(capacity=3, refill_per_sec=1.0,
                                     clock=clock)
        self.assertTrue(all(limiter.allow("id:a").allowed for _ in range(3)))
        denied = limiter.allow("id:a")
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after, 1.0)
        clock.advance(2.0)
        self.assertTrue(limiter.allow("id:a").allowed)
        self.assertTrue(limiter.allow("id:a").allowed)
        self.assertFalse(limiter.allow("id:a").allowed)
        # A different identity has its own bucket.
        self.assertTrue(limiter.allow("id:b").allowed)

    def test_sqlite_counter_store_shared_and_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "counters.db")
            store_a, store_b = SqliteCounterStore(path), SqliteCounterStore(path)
            clock = FakeClock()
            limiter_a = TokenBucketLimiter(2, 0.0, store=store_a, clock=clock)
            limiter_b = TokenBucketLimiter(2, 0.0, store=store_b, clock=clock)
            self.assertTrue(limiter_a.allow("id:x").allowed)
            self.assertTrue(limiter_b.allow("id:x").allowed)
            # Both edge nodes share one bucket: the third request fails.
            self.assertFalse(limiter_a.allow("id:x").allowed)
            store_a.close()
            store_b.close()

    def test_concurrent_allow_never_overshoots_capacity(self):
        limiter = TokenBucketLimiter(capacity=50, refill_per_sec=0.0,
                                     clock=FakeClock())
        allowed = []
        lock = threading.Lock()

        def hammer():
            for _ in range(25):
                if limiter.allow("id:burst").allowed:
                    with lock:
                        allowed.append(1)

        threads = [threading.Thread(target=hammer) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(allowed), 50)

    def test_session_affinity_and_health_failover(self):
        router = SessionRouter([Backend("a", "http://a", weight=1),
                                Backend("b", "http://b", weight=1)])
        first = router.route("session-1").name
        for _ in range(5):
            self.assertEqual(router.route("session-1").name, first)
        router.set_health(first, False)
        moved = router.route("session-1").name
        self.assertNotEqual(moved, first)
        router.set_health(moved, False)
        self.assertIsNone(router.route("session-1"))

    def test_gateway_limits_then_routes(self):
        clock = FakeClock()
        gateway = EdgeGateway(
            TokenBucketLimiter(2, 0.0, clock=clock),
            TokenBucketLimiter(100, 0.0, clock=clock),
            SessionRouter([Backend("a", "http://a")]))
        self.assertTrue(gateway.handle("u1", "1.2.3.4", "s1").allowed)
        decision = gateway.handle("u1", "1.2.3.4", "s1")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.backend, "a")
        blocked = gateway.handle("u1", "1.2.3.4", "s1")
        self.assertFalse(blocked.allowed)
        self.assertIn("identity", blocked.reason)

    def test_go_source_present_with_same_semantics(self):
        path = os.path.join(os.path.dirname(__file__), "..", "src",
                            "agentic_enterprise", "ch08", "edge_limiter.go")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        for needle in ("package edge", "type TokenBucket struct",
                       "func (t *TokenBucket) Allow",
                       "type SessionRouter struct",
                       "func (r *SessionRouter) Route"):
            self.assertIn(needle, source)


def refund_case(**overrides):
    fields = dict(case_id="r-1", customer_id="c-1", amount_cents=2_500,
                  days_since_purchase=5, reason_code="not_delivered")
    fields.update(overrides)
    return RefundCase(**fields)


class TestRefund(unittest.TestCase):
    def setUp(self):
        self.engine = RefundEngine()

    def tearDown(self):
        self.engine.close()

    def test_auto_approve_small_recent_clean_case(self):
        decision = self.engine.decide(refund_case(), "v1")
        self.assertEqual(decision.route, "auto_approve")
        self.assertEqual(decision.rule_version, "v1")

    def test_amount_tiers_route_to_human(self):
        self.assertEqual(self.engine.decide(
            refund_case(case_id="r-2", amount_cents=7_500), "v1").route,
            "human_review")
        # The same case auto-approves under v2's raised limit.
        self.assertEqual(self.engine.decide(
            refund_case(case_id="r-2", amount_cents=7_500), "v2").route,
            "auto_approve")
        self.assertEqual(self.engine.decide(
            refund_case(case_id="r-3", amount_cents=900_000), "v2").route,
            "human_review")

    def test_windows_and_reason_codes(self):
        stale = refund_case(case_id="r-4", days_since_purchase=45,
                            reason_code="change_of_mind")
        self.assertEqual(self.engine.decide(stale, "v1").route, "deny")
        defective = refund_case(case_id="r-5", days_since_purchase=200,
                                reason_code="defective")
        self.assertEqual(self.engine.decide(defective, "v1").route,
                         "auto_approve")

    def test_fraud_flags_and_identity(self):
        flagged = refund_case(case_id="r-6", fraud_flags=["velocity_alert"])
        self.assertEqual(self.engine.decide(flagged, "v1").route,
                         "human_review")
        severe = refund_case(case_id="r-7", fraud_flags=["confirmed_fraud"])
        self.assertEqual(self.engine.decide(severe, "v1").route, "deny")
        anon = refund_case(case_id="r-8", identity_level=0)
        self.assertEqual(self.engine.decide(anon, "v1").route, "human_review")

    def test_decisions_logged_and_replay_reports_changes(self):
        self.engine.decide(refund_case(case_id="r-1"), "v1")
        self.engine.decide(refund_case(case_id="r-2", amount_cents=7_500),
                           "v1")
        self.engine.decide(refund_case(case_id="r-9", prior_refunds_90d=2),
                           "v1")
        self.assertEqual(len(self.engine.history()), 3)
        report = {row["case_id"]: row for row in self.engine.replay("v2")}
        self.assertFalse(report["r-1"]["changed"])
        self.assertTrue(report["r-2"]["changed"])       # limit raised
        self.assertEqual(report["r-2"]["replay_route"], "auto_approve")
        self.assertTrue(report["r-9"]["changed"])       # repeat rule tightened
        self.assertEqual(report["r-9"]["replay_route"], "human_review")
        # Replay writes nothing.
        self.assertEqual(len(self.engine.history()), 3)


class TestEscalation(unittest.TestCase):
    def test_sentiment_lexicon_negation_and_intensifiers(self):
        self.assertGreater(sentiment_score("thank you, that was great"), 0.3)
        self.assertLess(sentiment_score("this is terrible and useless"), -0.3)
        self.assertLess(sentiment_score("I am not happy with this"), 0)
        self.assertLess(sentiment_score("very angry"),
                        sentiment_score("angry"))
        self.assertEqual(sentiment_score("the balance is shown"), 0.0)

    def test_shingle_jaccard_repetition(self):
        a = shingles("where is my refund please tell me")
        b = shingles("where is my refund please tell me now")
        self.assertGreater(jaccard(a, b), 0.5)
        self.assertEqual(jaccard(a, shingles("completely different words "
                                             "about another topic entirely")),
                         0.0)

    def test_vulnerability_signals(self):
        signals = vulnerability_signals(
            "I am in debt and someone ran a scam that emptied my account")
        self.assertIn("debt", signals)
        self.assertIn("fraud", signals)
        self.assertIn("bereavement",
                      vulnerability_signals("my husband died last week"))

    def test_repetition_escalates(self):
        messages = ["where is my refund for the cancelled order please",
                    "where is my refund for the cancelled order please",
                    "where is my refund for the cancelled order please"]
        decision = assess_messages(messages)
        self.assertTrue(decision.escalate)
        self.assertTrue(any("repeated" in r for r in decision.reasons))

    def test_vulnerability_with_distress_escalates_immediately(self):
        decision = assess_messages(
            ["I am terrified, this fraud has emptied my account and "
             "I cannot afford my rent, I am in debt"])
        self.assertTrue(decision.escalate)
        self.assertIn("fraud", decision.signals)

    def test_calm_conversation_does_not_escalate(self):
        decision = assess_messages(
            ["hello, could you check my balance please",
             "thanks, that is great and very helpful"])
        self.assertFalse(decision.escalate)

    def test_conversation_store_persists_and_logs_escalation(self):
        store = ConversationStore()
        store.add_message("conv-1", "customer", "where is my refund please")
        store.add_message("conv-1", "agent", "checking now")
        decision = None
        for _ in range(2):
            decision = store.add_message(
                "conv-1", "customer", "where is my refund please")
        self.assertTrue(decision.escalate)
        self.assertEqual(len(store.transcript("conv-1")), 4)
        self.assertGreaterEqual(len(store.escalations("conv-1")), 1)
        store.close()


class TestFraud(unittest.TestCase):
    def setUp(self):
        self.scorer = FraudScorer()
        self.scorer.add_account("old-customer", "2020-01-01")
        self.scorer.add_account("new-customer", "2026-12-01")
        self.scorer.add_merchant("trusted-shop", 0.05)
        self.scorer.add_merchant("risky-shop", 0.9)
        for i in range(6):
            self.scorer.record_history(f"h-{i}", "old-customer",
                                       "trusted-shop", 4_000,
                                       f"2026-0{i + 1}-15", "purchase")

    def tearDown(self):
        self.scorer.close()

    def test_low_risk_claim_auto_approves(self):
        result = self.scorer.score_claim(DisputeClaim(
            "claim-1", "old-customer", "trusted-shop", 4_500,
            claim_date="2026-12-10", group_label="group-a"))
        self.assertEqual(result.band, "auto_approve")
        self.assertLess(result.score, 30)
        self.assertIn("order confirmation or receipt",
                      result.evidence_checklist)

    def test_high_risk_claim_goes_to_escrow(self):
        for i in range(4):
            self.scorer.record_history(f"burst-{i}", "new-customer",
                                       "risky-shop", 3_000,
                                       "2026-12-08", "denied")
        result = self.scorer.score_claim(DisputeClaim(
            "claim-2", "new-customer", "risky-shop", 90_000,
            reason_code="fraudulent_charge", claim_date="2026-12-10"))
        self.assertEqual(result.band, "escrow")
        self.assertGreaterEqual(result.score, 65)
        self.assertGreater(result.contributions["velocity"], 0)
        self.assertTrue(any("escrow" in item
                            for item in result.evidence_checklist))

    def test_mid_risk_claim_goes_to_investigator(self):
        self.scorer.add_account("mid-customer", "2026-06-01")
        for i in range(4):
            self.scorer.record_history(f"mid-{i}", "mid-customer",
                                       "trusted-shop", 4_000,
                                       f"2026-0{i + 1}-10", "purchase")
        result = self.scorer.score_claim(DisputeClaim(
            "claim-3", "mid-customer", "risky-shop", 20_000,
            claim_date="2026-12-10"))
        self.assertEqual(result.band, "investigator")

    def test_fairness_check_flags_disparity(self):
        records = ([("group-a", True)] * 9 + [("group-a", False)]
                   + [("group-b", True)] * 5 + [("group-b", False)] * 5)
        report = fairness_check(records)
        self.assertTrue(report["flagged"])
        self.assertAlmostEqual(report["groups"]["group-a"]["rate"], 0.9)
        balanced = fairness_check([("a", True), ("a", False),
                                   ("b", True), ("b", False)])
        self.assertFalse(balanced["flagged"])

    def test_fairness_report_from_scored_claims(self):
        for i in range(4):
            self.scorer.score_claim(DisputeClaim(
                f"fair-{i}", "old-customer", "trusted-shop", 4_000,
                claim_date="2026-12-10",
                group_label="group-a" if i % 2 else "group-b"))
        report = self.scorer.fairness_report()
        self.assertEqual(set(report["groups"]), {"group-a", "group-b"})
        self.assertFalse(report["flagged"])


class TestArbitrationCrew(unittest.TestCase):
    def setUp(self):
        self.store = CaseStore()
        self.crew = DisputeCrew(self.store)

    def tearDown(self):
        self.store.close()

    def add_case(self, case_id="case-1", amount=8_000, **overrides):
        fields = dict(customer_id="cust-1", merchant_id="shop-1",
                      amount_cents=amount, reason_code="not_delivered",
                      opened_on="2026-12-01", deadline_on="2026-12-20")
        fields.update(overrides)
        self.store.add_case(case_id, **fields)

    def test_customer_evidence_wins_and_ledger_balances(self):
        self.add_case()
        self.store.add_evidence("ev-1", "case-1", "carrier_exception",
                                "customer", "carrier lost the parcel")
        self.store.add_evidence("ev-2", "case-1", "receipt", "customer",
                                "paid invoice")
        self.store.add_evidence("ev-3", "case-1", "merchant_terms",
                                "merchant", "terms exclude delays")
        result = self.crew.run("case-1", today="2026-12-10")
        self.assertEqual(result.proposal.outcome, "refund_full")
        self.assertEqual(result.proposal.evidence_citations,
                         ["ev-1", "ev-2", "ev-3"])
        self.assertTrue(result.executed)
        entries = self.store.ledger_entries("case-1")
        self.assertEqual(sum(e["debit_cents"] for e in entries), 8_000)
        self.assertEqual(sum(e["credit_cents"] for e in entries), 8_000)
        # Idempotent: a second run moves no further money.
        again = self.crew.run("case-1", today="2026-12-10")
        self.assertEqual(len(self.store.ledger_entries("case-1")), 2)
        self.assertEqual(again.ledger_entry_ids, result.ledger_entry_ids)

    def test_high_value_held_until_human_approves(self):
        self.add_case(case_id="case-2", amount=150_000)
        self.store.add_evidence("ev-9", "case-2", "delivery_proof",
                                "merchant", "signed delivery note")
        self.store.add_evidence("ev-10", "case-2", "tracking_scan",
                                "merchant", "delivered scan")
        held = self.crew.run("case-2", today="2026-12-10")
        self.assertEqual(held.proposal.outcome, "deny")
        self.assertTrue(held.human_approval_required)
        self.assertFalse(held.executed)
        self.assertEqual(held.status, "awaiting_human_approval")
        self.assertEqual(self.store.ledger_entries("case-2"), [])
        approved = self.crew.run("case-2", human_approver="officer-1",
                                 today="2026-12-10")
        self.assertTrue(approved.executed)
        self.assertEqual(approved.status, "denied")

    def test_tied_evidence_goes_to_escrow_and_urgency_classified(self):
        self.add_case(case_id="case-3", amount=60_000,
                      deadline_on="2026-12-12", vulnerability="debt",
                      fraud_band="escrow")
        self.store.add_evidence("ev-20", "case-3", "receipt", "customer",
                                "invoice")
        self.store.add_evidence("ev-21", "case-3", "merchant_terms",
                                "merchant", "terms")
        result = self.crew.run("case-3", human_approver="officer-1",
                               today="2026-12-10")
        self.assertEqual(result.triage.urgency, "critical")
        self.assertEqual(result.proposal.outcome, "escrow")
        self.assertTrue(result.executed)
        accounts = {e["account"] for e in self.store.ledger_entries("case-3")}
        self.assertTrue(any(a.startswith("escrow:") for a in accounts))

    def test_run_log_records_versions_tools_and_policy(self):
        self.add_case(case_id="case-4")
        self.store.add_evidence("ev-30", "case-4", "carrier_exception",
                                "customer", "lost parcel")
        self.crew.run("case-4", today="2026-12-10")
        log = self.store.run_log("case-4")
        steps = [row["step"] for row in log]
        self.assertEqual(steps, ["triage", "arbitration", "policy",
                                 "execution"])
        self.assertTrue(all(row["framework_version"] for row in log))
        self.assertTrue(all(row["model_version"] == "none-deterministic"
                            for row in log))
        policy_row = [r for r in log if r["step"] == "policy"][0]
        self.assertIn("allowed", policy_row["detail"])


if __name__ == "__main__":
    unittest.main()
