"""Tests for Chapter 5 listings 5.1-5.4.

Run: PYTHONPATH=src python3 -m unittest tests.test_ch05
"""

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from agentic_enterprise.ch05.listing_5_1_skill_manifest import (
    ManifestError,
    SkillManifest,
    SkillRegistry,
    ToolNotAllowed,
    load_manifest,
    parse_manifest_yaml,
    validate_manifest,
)
from agentic_enterprise.ch05.listing_5_2_spend_policy import (
    SpendPolicy,
    SpendPolicyEngine,
    SpendRequest,
)
from agentic_enterprise.ch05.listing_5_3_skill_routing import SkillRouter
from agentic_enterprise.ch05.listing_5_4_audit_log import AuditLog, hash_content

MANIFEST_PATH = (Path(__file__).resolve().parents[1] / "src"
                 / "agentic_enterprise" / "ch05" / "invoice-reconcile.yaml")


class TestListing51SkillManifest(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest(MANIFEST_PATH)
        self.registry = SkillRegistry()
        self.registry.register(self.manifest)

    def tearDown(self):
        self.registry.close()

    def test_yaml_manifest_parses_to_chapter_values(self):
        m = self.manifest
        self.assertEqual((m.name, m.version, m.owner, m.tier),
                         ("invoice-reconcile", "1.3.0",
                          "accounts-payable-platform", 3))
        self.assertEqual(m.tools, ("mcp://erp/purchase-orders.read",
                                   "mcp://erp/invoices.draft",
                                   "mcp://policy/spend.check"))
        self.assertEqual(m.limits["timeout_seconds"], 120)
        self.assertEqual(m.limits["network"], ["erp.internal"])
        self.assertEqual(
            m.input_schema["properties"]["supplier_id"]["pattern"],
            "^SUP-[0-9]{6}$")
        self.assertIs(m.input_schema["additionalProperties"], False)
        self.assertEqual(m.output_schema["properties"]["status"]["enum"],
                         ["matched", "needs_review", "rejected"])

    def test_gateway_allows_listed_and_rejects_unlisted_tools(self):
        self.assertTrue(self.registry.check_tool_call(
            "invoice-reconcile", "1.3.0", "mcp://erp/invoices.draft"))
        self.assertFalse(self.registry.check_tool_call(
            "invoice-reconcile", "1.3.0", "mcp://erp/payments.release"))
        with self.assertRaises(ToolNotAllowed):
            self.registry.require_tool_call(
                "invoice-reconcile", "1.3.0", "mcp://shell/exec")
        decisions = [d["decision"] for d in self.registry.gateway_log()]
        self.assertEqual(decisions, ["allow", "reject", "reject"])

    def test_input_schema_validation(self):
        good = {"document_uri": "s3://invoices/2026/8841.pdf",
                "supplier_id": "SUP-123456"}
        self.assertEqual(self.registry.validate_input(
            "invoice-reconcile", "1.3.0", good), [])
        bad = {"document_uri": "https://evil.example/x.pdf",
               "supplier_id": "SUP-12", "extra": True}
        errors = self.registry.validate_input(
            "invoice-reconcile", "1.3.0", bad)
        self.assertEqual(len(errors), 3)  # two patterns + additional property
        missing = self.registry.validate_input(
            "invoice-reconcile", "1.3.0", {"supplier_id": "SUP-123456"})
        self.assertTrue(any("document_uri" in e for e in missing))

    def test_output_schema_validation(self):
        self.assertEqual(self.registry.validate_output(
            "invoice-reconcile", "1.3.0",
            {"invoice_id": "INV-1", "status": "matched"}), [])
        errors = self.registry.validate_output(
            "invoice-reconcile", "1.3.0",
            {"invoice_id": "INV-1", "status": "paid"})
        self.assertTrue(any("enum" in e for e in errors))

    def test_invalid_manifests_rejected_with_all_errors(self):
        data = parse_manifest_yaml(MANIFEST_PATH.read_text())
        data["version"] = "1.3"
        data["tier"] = 9
        data["tools"] = ["https://not-mcp.example/tool"]
        errors = validate_manifest(data)
        self.assertEqual(len(errors), 3)
        with self.assertRaises(ManifestError):
            SkillManifest.from_dict(data)
        with self.assertRaises(ManifestError):
            parse_manifest_yaml("just a scalar line without colon\n")

    def test_same_version_different_content_needs_version_bump(self):
        self.registry.register(self.manifest)  # identical: no-op
        changed = parse_manifest_yaml(MANIFEST_PATH.read_text())
        changed["tools"] = changed["tools"] + ["mcp://erp/payments.release"]
        with self.assertRaises(ManifestError):
            self.registry.register(SkillManifest.from_dict(changed))
        changed["version"] = "1.4.0"
        self.registry.register(SkillManifest.from_dict(changed))
        self.assertEqual(len(self.registry.list_skills()), 2)


class TestListing52SpendPolicy(unittest.TestCase):
    def setUp(self):
        self.engine = SpendPolicyEngine(
            policy=SpendPolicy(hard_cap_cents=50_000, leniency=1.15))
        self.engine.upsert_market_rate("hotel", "San Francisco",
                                       "2026-12-10", 30_000)
        self.engine.upsert_market_rate("hotel", "Smalltown",
                                       "2026-12-10", 8_000)

    def tearDown(self):
        self.engine.close()

    def request(self, **overrides):
        base = dict(employee="emp-1", category="hotel", city="San Francisco",
                    spend_date="2026-12-12", amount_cents=32_000,
                    receipt_present=True)
        base.update(overrides)
        return SpendRequest(**base)

    def test_market_aware_approval_uses_leniency_and_recent_rate(self):
        decision = self.engine.evaluate(self.request())
        self.assertEqual(decision.decision, "approve")
        self.assertEqual(decision.market_rate_cents, 30_000)  # 2-day-old rate
        self.assertEqual(decision.limit_cents, 34_500)        # 30000 x 1.15

    def test_same_amount_reviews_in_cheap_city(self):
        decision = self.engine.evaluate(self.request(city="Smalltown"))
        self.assertEqual(decision.decision, "review")
        self.assertEqual(decision.limit_cents, 9_200)

    def test_hard_cap_rejects_even_with_receipt(self):
        decision = self.engine.evaluate(self.request(amount_cents=60_000))
        self.assertEqual(decision.decision, "reject")
        self.assertTrue(any("hard cap" in r for r in decision.reasons))

    def test_missing_receipt_reviews_and_unknown_market_reviews(self):
        no_receipt = self.engine.evaluate(self.request(receipt_present=False))
        self.assertEqual(no_receipt.decision, "review")
        self.assertTrue(any("receipt" in r for r in no_receipt.reasons))
        unknown = self.engine.evaluate(self.request(city="Atlantis"))
        self.assertEqual(unknown.decision, "review")
        self.assertIsNone(unknown.market_rate_cents)
        stale = self.engine.evaluate(self.request(spend_date="2027-03-01"))
        self.assertEqual(stale.decision, "review")  # rate outside freshness

    def test_batch_counts_and_audit_rows(self):
        batch = self.engine.evaluate_batch([
            self.request(),
            self.request(city="Smalltown"),
            self.request(amount_cents=60_000),
            self.request(amount_cents=-5),
        ])
        self.assertEqual(batch["counts"],
                         {"approve": 1, "review": 1, "reject": 2})
        self.assertEqual(batch["approved_cents"], 32_000)
        log = self.engine.decision_log()
        self.assertEqual(len(log), 4)
        self.assertEqual(log[0]["decision"], "approve")
        self.assertEqual(log[0]["limit_cents"], 34_500)


class TestListing53SkillRouting(unittest.TestCase):
    def setUp(self):
        self.router = SkillRouter()
        self.router.register_skill(
            "invoice-reconcile", "finance",
            "match supplier invoices to purchase orders and reconcile "
            "invoice amounts for payment", required_roles=["finance", "admin"])
        self.router.register_skill(
            "expense-report", "finance",
            "submit employee expense receipts and travel reimbursement claims")
        self.router.register_skill(
            "contract-review", "legal",
            "review contract clauses indemnity liability and termination terms",
            required_roles=["legal", "admin"])
        self.router.register_skill(
            "deploy-service", "infrastructure",
            "deploy containers to kubernetes clusters and roll back releases")
        self.router.register_skill(
            "incident-triage", "operations",
            "triage production incidents page on-call engineers and track "
            "outage resolution")

    def tearDown(self):
        self.router.close()

    def test_finance_query_routes_to_invoice_skill(self):
        result = self.router.route(
            "reconcile this supplier invoice against the purchase order",
            role="finance")
        self.assertEqual(result.domain, "finance")
        self.assertFalse(result.below_threshold)
        self.assertEqual(result.matches[0].name, "invoice-reconcile")

    def test_legal_query_routes_to_legal_domain(self):
        result = self.router.route(
            "check the indemnity clause and liability terms in this contract",
            role="legal")
        self.assertEqual(result.domain, "legal")
        self.assertEqual(result.matches[0].name, "contract-review")

    def test_role_filter_excludes_restricted_skills_before_ranking(self):
        # An operations employee asking a finance question must not receive
        # the finance-only invoice skill.
        result = self.router.route(
            "reconcile supplier invoice purchase order", role="operations")
        self.assertNotIn("invoice-reconcile",
                         [m.name for m in result.matches])

    def test_unrelated_query_falls_below_threshold(self):
        result = self.router.route("zebra quantum banana smoothie recipe",
                                   role="admin")
        self.assertTrue(result.below_threshold)
        self.assertEqual(result.matches, [])

    def test_registry_and_centres_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "router.db")
            router = SkillRouter(db)
            router.register_skill("invoice-reconcile", "finance",
                                  "reconcile supplier invoices payments")
            router.close()
            reopened = SkillRouter(db)
            self.assertIn("finance", reopened.domain_centres())
            result = reopened.route("reconcile supplier invoice",
                                    role="anyone")
            self.assertEqual(result.matches[0].name, "invoice-reconcile")
            reopened.close()


class TestListing54AuditLog(unittest.TestCase):
    def test_chain_verifies_and_links_genesis(self):
        log = AuditLog()
        first = log.append("agent-1", "tool_call", {"tool": "search"})
        second = log.append("agent-1", "tool_result", {"rows": 3})
        self.assertEqual(first["previous_hash"], "GENESIS")
        self.assertEqual(second["previous_hash"], first["record_hash"])
        self.assertEqual(log.verify(), -1)
        self.assertEqual(log.checkpoint()["records"], 2)
        self.assertEqual(log.checkpoint()["head_hash"], second["record_hash"])

    def test_tampering_locates_first_altered_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "audit.db")
            log = AuditLog(db)
            for i in range(5):
                log.append("agent-1", "event", {"i": i})
            self.assertEqual(log.verify(), -1)
            conn = sqlite3.connect(db)
            conn.execute(
                "UPDATE audit_events SET payload_json = ? WHERE seq = 3",
                ('{"i": 999}',))
            conn.commit()
            conn.close()
            self.assertEqual(log.verify(), 3)

    def test_deleted_record_breaks_chain_at_next_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "audit.db")
            log = AuditLog(db)
            for i in range(4):
                log.append("agent-1", "event", {"i": i})
            conn = sqlite3.connect(db)
            conn.execute("DELETE FROM audit_events WHERE seq = 2")
            conn.commit()
            conn.close()
            self.assertEqual(log.verify(), 3)

    def test_hash_payloads_stores_digests_not_raw_text(self):
        log = AuditLog(hash_payloads=True)
        record = log.append("agent-1", "model_call", {
            "prompt": "secret customer prompt",
            "output": "secret model output",
            "model": "example-1",
        })
        payload = record["payload"]
        self.assertNotIn("prompt", payload)
        self.assertNotIn("output", payload)
        self.assertEqual(payload["prompt_sha256"],
                         hash_content("secret customer prompt"))
        self.assertEqual(payload["model"], "example-1")
        stored = log.events()[0]["payload"]
        self.assertNotIn("secret", str(stored))
        self.assertEqual(log.verify(), -1)

    def test_concurrent_appends_keep_one_unbroken_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "audit.db")
            log = AuditLog(db)
            errors = []

            def worker(worker_id):
                try:
                    for i in range(25):
                        log.append(f"agent-{worker_id}", "event",
                                   {"worker": worker_id, "i": i})
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(n,))
                       for n in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            events = log.events()
            self.assertEqual(len(events), 200)
            self.assertEqual([e["seq"] for e in events],
                             list(range(1, 201)))
            self.assertEqual(log.verify(), -1)


if __name__ == "__main__":
    unittest.main()
