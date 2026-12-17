"""Tests for Chapter 3 listings 3.1-3.8.

Run: PYTHONPATH=src python3 -m unittest tests.test_ch03
"""

import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agentic_enterprise.ch03.listing_3_1_change_data_feed import CreditLedger
from agentic_enterprise.ch03.listing_3_2_foreign_catalogue import (
    ForeignCatalogueRegistry,
    create_supplier_catalogue,
)
from agentic_enterprise.ch03.listing_3_3_streaming_job import (
    ChangeFeedIndexer,
    SimulatedCrash,
)
from agentic_enterprise.ch03.listing_3_4_row_filter_mask import GovernedContracts
from agentic_enterprise.ch03.listing_3_5_ontology_action import (
    ActionRejected,
    Ontology,
)
from agentic_enterprise.ch03.listing_3_6_hybrid_search import HybridSearchIndex
from agentic_enterprise.ch03.listing_3_7_drift_monitor import (
    DriftMonitor,
    cosine_centroid_shift,
    ks_statistic,
    population_stability_index,
)
from agentic_enterprise.ch03.listing_3_8_governed_search_tool import (
    GovernedEndpoint,
    GovernedSearchTool,
)


class TestListing31ChangeDataFeed(unittest.TestCase):
    def setUp(self):
        self.ledger = CreditLedger()
        self.ledger.insert_credit("CR-1", "CUST-1", 1_000_000, "eu-west")

    def tearDown(self):
        self.ledger.close()

    def test_insert_publishes_event_with_post_image(self):
        events = self.ledger.read_changes()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].change_type, "insert")
        self.assertEqual(events[0].commit_version, 1)
        self.assertIsNone(events[0].pre_image)
        self.assertEqual(events[0].post_image["exposure_limit_cents"], 1_000_000)

    def test_update_publishes_pre_and_post_images_at_one_version(self):
        self.ledger.update_exposure_limit("CR-1", 2_500_000)
        events = self.ledger.read_changes(since_version=1)
        self.assertEqual([e.change_type for e in events],
                         ["update_preimage", "update_postimage"])
        self.assertEqual(events[0].commit_version, events[1].commit_version)
        self.assertEqual(events[0].pre_image["exposure_limit_cents"], 1_000_000)
        self.assertEqual(events[1].post_image["exposure_limit_cents"], 2_500_000)

    def test_hold_and_delete_events(self):
        self.ledger.set_hold_status("CR-1", "hold")
        self.ledger.delete_credit("CR-1")
        types = [e.change_type for e in self.ledger.read_changes()]
        self.assertEqual(types, ["insert", "update_preimage",
                                 "update_postimage", "delete"])
        delete = self.ledger.read_changes()[-1]
        self.assertEqual(delete.pre_image["hold_status"], "hold")
        self.assertIsNone(self.ledger.get_credit("CR-1"))

    def test_read_since_offset_is_incremental(self):
        self.ledger.update_exposure_limit("CR-1", 2_000_000)
        first = self.ledger.read_changes(limit=1)
        rest = self.ledger.read_changes(since_offset=first[0].change_id)
        self.assertEqual(len(rest), 2)
        self.assertTrue(all(e.change_id > first[0].change_id for e in rest))

    def test_rollback_publishes_no_events(self):
        with self.assertRaises(RuntimeError):
            with self.ledger.transaction() as conn:
                conn.execute(
                    "INSERT INTO credit_ledger (credit_id, customer_id,"
                    " exposure_limit_cents, region) VALUES ('CR-2', 'C', 1, 'us')")
                raise RuntimeError("abort")
        self.assertIsNone(self.ledger.get_credit("CR-2"))
        self.assertEqual([e.credit_id for e in self.ledger.read_changes()],
                         ["CR-1"])

    def test_unknown_credit_and_bad_hold_rejected(self):
        with self.assertRaises(KeyError):
            self.ledger.update_exposure_limit("CR-404", 1)
        with self.assertRaises(ValueError):
            self.ledger.set_hold_status("CR-1", "frozen")


class TestListing32ForeignCatalogue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        foreign = Path(self.tmp.name) / "supplier.db"
        create_supplier_catalogue(foreign, [
            {"sku": "SKU-1", "supplier_id": "SUP-1", "stock_units": 500,
             "unit_price_cents": 1299, "region": "eu-west"},
            {"sku": "SKU-2", "supplier_id": "SUP-1", "stock_units": 40,
             "unit_price_cents": 899, "region": "eu-west"},
            {"sku": "SKU-3", "supplier_id": "SUP-2", "stock_units": 900,
             "unit_price_cents": 499, "region": "us-east"},
        ])
        self.registry = ForeignCatalogueRegistry()
        self.registry.register_catalogue("supplier_catalogue", foreign,
                                         "supplier_share")
        self.registry.upsert_local_demand("SKU-1", "WH-EU", 100, 20)
        self.registry.upsert_local_demand("SKU-2", "WH-EU", 100, 95)
        self.registry.upsert_local_demand("SKU-3", "WH-US", 100, 10)

    def tearDown(self):
        self.registry.close()
        self.tmp.cleanup()

    def test_granted_identity_gets_federated_join_with_pushdown(self):
        self.registry.grant_use("supplier_catalogue", "procurement-agent")
        rows = self.registry.federated_supplier_stock(
            "procurement-agent", "supplier_catalogue",
            region="eu-west", min_stock_units=100)
        # Region + stock filters pushed to the foreign side: only SKU-1
        # survives (SKU-2 too little stock, SKU-3 wrong region), joined
        # with local demand.
        self.assertEqual([r["sku"] for r in rows], ["SKU-1"])
        self.assertEqual(rows[0]["shortfall"], 80)
        self.assertEqual(rows[0]["warehouse"], "WH-EU")

    def test_ungranted_identity_denied_and_audited(self):
        with self.assertRaises(PermissionError):
            self.registry.federated_supplier_stock(
                "sales-agent", "supplier_catalogue")
        audit = self.registry.audit_log()
        self.assertEqual(audit[-1]["decision"], "deny")
        self.assertEqual(audit[-1]["identity"], "sales-agent")

    def test_revocation_blocks_next_query(self):
        self.registry.grant_use("supplier_catalogue", "procurement-agent")
        self.registry.revoke_use("supplier_catalogue", "procurement-agent")
        self.assertFalse(self.registry.has_use_grant(
            "supplier_catalogue", "procurement-agent"))
        with self.assertRaises(PermissionError):
            self.registry.federated_supplier_stock(
                "procurement-agent", "supplier_catalogue")

    def test_projection_is_whitelisted_and_narrow(self):
        self.registry.grant_use("supplier_catalogue", "procurement-agent")
        rows = self.registry.federated_supplier_stock(
            "procurement-agent", "supplier_catalogue",
            columns=("sku", "stock_units"))
        self.assertNotIn("unit_price_cents", rows[0])
        with self.assertRaises(ValueError):
            self.registry.federated_supplier_stock(
                "procurement-agent", "supplier_catalogue",
                columns=("sku", "stock_units; DROP TABLE supplier_stock"))

    def test_only_below_reorder_and_missing_catalogue(self):
        self.registry.grant_use("supplier_catalogue", "procurement-agent")
        rows = self.registry.federated_supplier_stock(
            "procurement-agent", "supplier_catalogue", only_below_reorder=True)
        self.assertEqual({r["sku"] for r in rows}, {"SKU-1", "SKU-2", "SKU-3"})
        with self.assertRaises(KeyError):
            self.registry.federated_supplier_stock(
                "procurement-agent", "no_such_catalogue")


class TestListing33StreamingJob(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "ledger.db")
        self.ledger = CreditLedger(self.db)
        self.ledger.insert_credit("CR-1", "CUST-1", 1_000_000, "eu-west")
        self.ledger.insert_credit("CR-2", "CUST-2", 500_000, "us-east")
        self.ledger.update_exposure_limit("CR-1", 1_500_000)
        self.ledger.update_exposure_limit("CR-1", 1_750_000)

    def tearDown(self):
        self.ledger.close()
        self.tmp.cleanup()

    def test_micro_batch_drops_preimages_and_dedups_net_change(self):
        indexer = ChangeFeedIndexer(self.ledger)
        result = indexer.process_next_batch()
        self.assertEqual(result.events_read, 6)       # 2 inserts + 2x2 updates
        self.assertEqual(result.preimages_dropped, 2)
        self.assertEqual(result.keys_applied, 2)      # net change per key
        indexed = indexer.get_indexed("CR-1")
        self.assertEqual(indexed["exposure_limit_cents"], 1_750_000)
        self.assertIn("eu-west", indexed["search_text"])
        self.assertEqual(indexer.search("CUST-2")[0]["credit_id"], "CR-2")

    def test_restart_resumes_without_duplicates_or_loss(self):
        indexer = ChangeFeedIndexer(self.ledger)
        indexer.process_next_batch(max_events=3)
        offset_after_first = indexer.checkpoint()[0]
        self.assertEqual(offset_after_first, 3)
        # Simulate process restart: a brand-new indexer over the same files.
        restarted = ChangeFeedIndexer(self.ledger)
        self.assertEqual(restarted.checkpoint()[0], 3)
        restarted.run_until_caught_up()
        self.assertEqual(restarted.indexed_ids(), ["CR-1", "CR-2"])
        self.assertEqual(
            restarted.get_indexed("CR-1")["exposure_limit_cents"], 1_750_000)
        # Caught up: another run applies nothing.
        self.assertEqual(restarted.process_next_batch().events_read, 0)

    def test_crash_before_commit_rolls_back_index_and_checkpoint(self):
        indexer = ChangeFeedIndexer(self.ledger)
        with self.assertRaises(SimulatedCrash):
            indexer.process_next_batch(crash_before_commit=True)
        self.assertEqual(indexer.checkpoint(), (0, 0))
        self.assertEqual(indexer.indexed_ids(), [])
        # Restart after the crash replays the batch exactly once.
        restarted = ChangeFeedIndexer(self.ledger)
        restarted.run_until_caught_up()
        self.assertEqual(restarted.indexed_ids(), ["CR-1", "CR-2"])

    def test_delete_removes_from_index_and_replay_is_idempotent(self):
        indexer = ChangeFeedIndexer(self.ledger)
        indexer.run_until_caught_up()
        self.ledger.delete_credit("CR-2")
        result = indexer.process_next_batch()
        self.assertEqual(result.deletes_applied, 1)
        self.assertEqual(indexer.indexed_ids(), ["CR-1"])
        # Rewind the checkpoint by hand: replaying applied events must not
        # duplicate or resurrect rows (upsert/delete by primary key).
        conn = sqlite3.connect(self.db)
        conn.execute("UPDATE stream_checkpoint SET last_change_id = 0")
        conn.commit()
        conn.close()
        indexer.run_until_caught_up()
        self.assertEqual(indexer.indexed_ids(), ["CR-1"])


class TestListing34RowFilterMask(unittest.TestCase):
    def setUp(self):
        self.contracts = GovernedContracts()
        self.contracts.register_identity("billing-agent", "org-a", "agent")
        self.contracts.register_identity("finance-user", "org-a", "finance")
        self.contracts.register_identity("compliance-officer", "org-a",
                                         "compliance")
        self.contracts.add_contract(
            "CT-1", "org-a", "eu", "Acme", "alice@acme.example", 99000,
            "DE89370400440532013000", "active", "termination for convenience")
        self.contracts.add_contract(
            "CT-2", "org-b", "us", "Globex", "bob@globex.example", 50000,
            "US1234567890123456", "active", "termination for cause")

    def tearDown(self):
        self.contracts.close()

    def test_row_filter_never_returns_other_org(self):
        rows = self.contracts.query_contracts("billing-agent")
        self.assertEqual([r["contract_id"] for r in rows], ["CT-1"])
        # Even a clause search matching org-b text cannot widen access.
        rows = self.contracts.query_contracts(
            "billing-agent", clause_contains="termination")
        self.assertEqual([r["contract_id"] for r in rows], ["CT-1"])

    def test_agent_sees_masks_finance_sees_pricing(self):
        agent_row = self.contracts.query_contracts("billing-agent")[0]
        self.assertEqual(agent_row["contact_email"], "a***@acme.example")
        self.assertIsNone(agent_row["pricing_cents"])
        self.assertEqual(agent_row["account_number"], "****3000")
        finance_row = self.contracts.query_contracts("finance-user")[0]
        self.assertEqual(finance_row["pricing_cents"], 99000)
        self.assertEqual(finance_row["account_number"], "****3000")

    def test_compliance_sees_plaintext_across_orgs(self):
        rows = self.contracts.query_contracts("compliance-officer")
        self.assertEqual({r["contract_id"] for r in rows}, {"CT-1", "CT-2"})
        self.assertEqual(rows[0]["contact_email"], "alice@acme.example")
        self.assertEqual(rows[0]["pricing_cents"], 99000)

    def test_unknown_identity_denied_and_all_decisions_audited(self):
        with self.assertRaises(PermissionError):
            self.contracts.query_contracts("intruder")
        self.contracts.query_contracts("billing-agent")
        audit = self.contracts.audit_log()
        self.assertEqual([a["decision"] for a in audit], ["deny", "allow"])
        self.assertEqual(audit[1]["rows_returned"], 1)
        self.assertIn("account_number", audit[1]["masked_columns"])


class TestListing35OntologyAction(unittest.TestCase):
    def setUp(self):
        self.ontology = Ontology()
        self.ontology.add_unit("UNIT-7", "Refinery train 7", "active", 48)
        self.ontology.add_unit("UNIT-9", "Offline pump", "offline", 24)
        self.ontology.grant_permission("maintenance-agent",
                                       "maintenance:invoke")

    def tearDown(self):
        self.ontology.close()

    def test_successful_action_writes_work_order_and_status(self):
        order = self.ontology.invoke_emergency_maintenance(
            "maintenance-agent", "UNIT-7", 12, "bearing temperature alarm")
        self.assertEqual(order.status, "open")
        self.assertEqual(self.ontology.get_unit("UNIT-7")["status"],
                         "maintenance")
        self.assertEqual(len(self.ontology.work_orders("UNIT-7")), 1)
        self.ontology.complete_maintenance(order.work_order_id)
        self.assertEqual(self.ontology.get_unit("UNIT-7")["status"], "active")

    def test_preconditions_reject_without_writing(self):
        cases = [
            ("UNIT-404", 4, "unit does not exist here"),      # missing unit
            ("UNIT-9", 4, "offline unit cannot be taken"),    # not active
            ("UNIT-7", 96, "duration exceeds the unit cap"),  # too long
        ]
        for unit_id, duration, reason in cases:
            with self.assertRaises(ActionRejected):
                self.ontology.invoke_emergency_maintenance(
                    "maintenance-agent", unit_id, duration, reason)
        self.assertEqual(self.ontology.work_orders(), [])
        self.assertEqual(self.ontology.get_unit("UNIT-7")["status"], "active")
        outcomes = [a["outcome"] for a in self.ontology.audit_log()]
        self.assertEqual(outcomes, ["rejected"] * 3)

    def test_input_validation_and_permission(self):
        with self.assertRaises(ActionRejected):
            self.ontology.invoke_emergency_maintenance(
                "maintenance-agent", "UNIT-7", -2, "negative duration")
        with self.assertRaises(ActionRejected):
            self.ontology.invoke_emergency_maintenance(
                "maintenance-agent", "UNIT-7", 4, "short")
        with self.assertRaises(ActionRejected):
            self.ontology.invoke_emergency_maintenance(
                "unprivileged-agent", "UNIT-7", 4, "no permission at all")

    def test_discovery_filtered_by_permission(self):
        visible = self.ontology.discover_actions("maintenance-agent")
        self.assertEqual([a["action"] for a in visible],
                         ["emergency-maintenance"])
        self.assertEqual(self.ontology.discover_actions("nobody"), [])


class TestListing36HybridSearch(unittest.TestCase):
    def setUp(self):
        self.index = HybridSearchIndex()
        self.index.add_document(
            "DOC-1", "Invoice INV-8841 dispute",
            "customer disputes invoice INV-8841 chargeback amount",
            "org-a", "DE", "2026-11-01")
        self.index.add_document(
            "DOC-2", "Chargeback handling guide",
            "how agents handle a chargeback dispute and refund evidence",
            "org-a", "DE", "2026-10-01")
        self.index.add_document(
            "DOC-3", "Invoice INV-8841 other tenant",
            "invoice INV-8841 chargeback", "org-b", "DE", "2026-11-02")
        self.index.add_document(
            "DOC-4", "Warehouse safety",
            "forklift inspection schedule and loading dock rules",
            "org-a", "FR", "2025-01-15")

    def tearDown(self):
        self.index.close()

    def test_exact_identifier_ranks_first(self):
        result = self.index.search("INV-8841", org_id="org-a")
        self.assertEqual(result.hits[0].fields["doc_id"], "DOC-1")
        self.assertGreater(result.hits[0].bm25_score, 0)

    def test_metadata_filters_apply_before_ranking(self):
        result = self.index.search("chargeback invoice", org_id="org-a")
        self.assertEqual(result.candidates_considered, 3)  # org-b excluded
        self.assertNotIn("DOC-3",
                         [h.fields["doc_id"] for h in result.hits])
        french = self.index.search("forklift", jurisdiction="FR")
        self.assertEqual([h.fields["doc_id"] for h in french.hits], ["DOC-4"])
        recent = self.index.search("chargeback", date_from="2026-10-15",
                                   org_id="org-a")
        self.assertEqual([h.fields["doc_id"] for h in recent.hits], ["DOC-1"])

    def test_narrow_projection_and_latency_budget_reported(self):
        result = self.index.search("chargeback", org_id="org-a",
                                   columns=("doc_id", "title"),
                                   latency_budget_ms=10_000)
        self.assertEqual(set(result.hits[0].fields), {"doc_id", "title"})
        self.assertGreaterEqual(result.elapsed_ms, 0)
        self.assertTrue(result.within_budget)
        with self.assertRaises(ValueError):
            self.index.search("x", columns=("doc_id", "term_freq"))

    def test_replacement_keeps_term_stats_consistent(self):
        self.index.add_document(
            "DOC-4", "Warehouse safety", "chargeback chargeback chargeback",
            "org-a", "FR", "2025-01-15")
        result = self.index.search("forklift", org_id="org-a")
        self.assertEqual(result.hits, [])


class TestListing37DriftMonitor(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.baseline = [[rng.gauss(0, 1), rng.gauss(5, 0.5), rng.gauss(-2, 2)]
                         for _ in range(400)]
        self.monitor = DriftMonitor(self.baseline)

    def test_ks_statistic_known_values(self):
        self.assertEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(ks_statistic([1, 1, 1], [2, 2, 2]), 1.0)
        self.assertAlmostEqual(ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]), 0.5)

    def test_psi_zero_for_identical_and_large_for_shifted(self):
        sample = [float(i) for i in range(100)]
        self.assertAlmostEqual(
            population_stability_index(sample, sample), 0.0, places=6)
        shifted = [x + 50 for x in sample]
        self.assertGreater(population_stability_index(sample, shifted), 1.0)

    def test_centroid_shift_zero_for_same_window(self):
        self.assertAlmostEqual(
            cosine_centroid_shift(self.baseline, self.baseline), 0.0, places=9)

    def test_stable_window_does_not_alert(self):
        rng = random.Random(7)
        current = [[rng.gauss(0, 1), rng.gauss(5, 0.5), rng.gauss(-2, 2)]
                   for _ in range(400)]
        report = self.monitor.evaluate(current)
        self.assertFalse(report.alert, report.reasons)

    def test_shifted_window_alerts_with_reasons(self):
        rng = random.Random(7)
        current = [[rng.gauss(3, 1), rng.gauss(5, 0.5), rng.gauss(-2, 2)]
                   for _ in range(400)]
        report = self.monitor.evaluate(current)
        self.assertTrue(report.alert)
        self.assertGreater(report.max_ks, 0.5)
        self.assertTrue(report.reasons)

    def test_thresholds_calibrated_from_baseline(self):
        thresholds = self.monitor.thresholds
        self.assertGreaterEqual(thresholds.max_ks, 0.20)
        self.assertGreaterEqual(thresholds.max_psi, 0.10)


class TestListing38GovernedSearchTool(unittest.TestCase):
    def setUp(self):
        self.endpoint = GovernedEndpoint()
        self.endpoint.register_identity("agent-a", "org-a")
        self.endpoint.register_identity("agent-b", "org-b")
        self.endpoint.add_document(
            "DOC-1", "org-a", "Refund policy",
            "customers may request a refund within thirty days of purchase",
            owner="support-lead")
        self.endpoint.add_document(
            "DOC-2", "org-b", "Refund policy secret",
            "refund refund refund internal margin notes", owner="finance")
        self.tool = GovernedSearchTool(self.endpoint, "agent-a")

    def tearDown(self):
        self.endpoint.close()

    def test_identity_filter_applies_before_ranking(self):
        results = self.tool.run("refund policy")
        self.assertEqual([r["doc_id"] for r in results], ["DOC-1"])

    def test_projection_excludes_internal_fields(self):
        results = self.tool.run("refund")
        self.assertEqual(set(results[0]),
                         {"doc_id", "title", "snippet", "score"})

    def test_typed_argument_validation(self):
        with self.assertRaises(ValueError):
            self.tool.run("")
        with self.assertRaises(ValueError):
            self.tool.run("refund", top_k=0)
        with self.assertRaises(ValueError):
            self.tool.run("refund", top_k="five")  # type: ignore[arg-type]
        # Identity is not a tool argument: the schema has no such field.
        self.assertNotIn("identity", GovernedSearchTool.args_schema["properties"])

    def test_unknown_identity_denied_and_audited(self):
        rogue = GovernedSearchTool(self.endpoint, "rogue-agent")
        with self.assertRaises(PermissionError):
            rogue.run("refund")
        self.tool.run("refund")
        decisions = [a["decision"] for a in self.endpoint.audit_log()]
        self.assertEqual(decisions, ["deny", "allow"])


if __name__ == "__main__":
    unittest.main()
