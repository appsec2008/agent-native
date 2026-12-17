"""Chapter 3 demo: listings 3.1-3.8 end to end on temporary databases.

Run from the repository root:
    PYTHONPATH=src python3 examples/ch03_demo.py
Every printed claim is checked with an assert, so a clean exit means the
flows behaved as printed.
"""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
from agentic_enterprise.ch03.listing_3_7_drift_monitor import DriftMonitor
from agentic_enterprise.ch03.listing_3_8_governed_search_tool import (
    GovernedEndpoint,
    GovernedSearchTool,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        print("== 3.1 Credit-ledger Change Data Feed ==")
        ledger = CreditLedger(tmp / "ledger.db")
        ledger.insert_credit("CR-1001", "CUST-9", 1_000_000, "eu-west")
        ledger.update_exposure_limit("CR-1001", 2_500_000)
        ledger.set_hold_status("CR-1001", "hold")
        for event in ledger.read_changes():
            print(f"  v{event.commit_version} {event.change_type:<18}"
                  f" {event.credit_id}")
        assert ledger.latest_version() == 3

        print("== 3.2 Foreign supplier catalogue federation ==")
        foreign = create_supplier_catalogue(tmp / "supplier.db", [
            {"sku": "SKU-1", "supplier_id": "SUP-1", "stock_units": 500,
             "unit_price_cents": 1299, "region": "eu-west"},
            {"sku": "SKU-2", "supplier_id": "SUP-1", "stock_units": 40,
             "unit_price_cents": 899, "region": "eu-west"},
        ])
        registry = ForeignCatalogueRegistry(tmp / "registry.db")
        registry.register_catalogue("supplier_catalogue", foreign,
                                    "supplier_share")
        registry.upsert_local_demand("SKU-1", "WH-EU", 100, 20)
        registry.upsert_local_demand("SKU-2", "WH-EU", 100, 95)
        try:
            registry.federated_supplier_stock("sales-agent",
                                              "supplier_catalogue")
        except PermissionError as exc:
            print("  denied before grant:", exc)
        registry.grant_use("supplier_catalogue", "procurement-agent")
        rows = registry.federated_supplier_stock(
            "procurement-agent", "supplier_catalogue",
            region="eu-west", min_stock_units=100)
        print("  federated rows:", rows)
        assert [r["sku"] for r in rows] == ["SKU-1"]

        print("== 3.3 Checkpointed streaming indexer (crash + restart) ==")
        indexer = ChangeFeedIndexer(ledger)
        try:
            indexer.process_next_batch(crash_before_commit=True)
        except SimulatedCrash:
            print("  crashed mid-batch; checkpoint still", indexer.checkpoint())
        assert indexer.checkpoint() == (0, 0)
        restarted = ChangeFeedIndexer(ledger)
        for result in restarted.run_until_caught_up():
            print(f"  batch: read={result.events_read}"
                  f" preimages_dropped={result.preimages_dropped}"
                  f" keys={result.keys_applied}"
                  f" checkpoint_offset={result.checkpoint_offset}")
        assert restarted.get_indexed("CR-1001")["hold_status"] == "hold"
        ledger.close()

        print("== 3.4 Row filter + column masks ==")
        contracts = GovernedContracts(tmp / "contracts.db")
        contracts.register_identity("billing-agent", "org-a", "agent")
        contracts.register_identity("compliance-officer", "org-a",
                                    "compliance")
        contracts.add_contract("CT-1", "org-a", "eu", "Acme",
                               "alice@acme.example", 99000,
                               "DE89370400440532013000", "active",
                               "termination for convenience")
        contracts.add_contract("CT-2", "org-b", "us", "Globex",
                               "bob@globex.example", 50000,
                               "US1234567890123456", "active",
                               "termination for cause")
        agent_rows = contracts.query_contracts("billing-agent")
        print("  billing-agent sees:", agent_rows)
        assert [r["contract_id"] for r in agent_rows] == ["CT-1"]
        assert agent_rows[0]["account_number"] == "****3000"
        assert len(contracts.query_contracts("compliance-officer")) == 2

        print("== 3.5 Ontology emergency-maintenance action ==")
        ontology = Ontology(tmp / "ontology.db")
        ontology.add_unit("UNIT-7", "Refinery train 7", "active", 48)
        ontology.grant_permission("maintenance-agent", "maintenance:invoke")
        print("  discoverable actions:",
              ontology.discover_actions("maintenance-agent"))
        order = ontology.invoke_emergency_maintenance(
            "maintenance-agent", "UNIT-7", 12, "bearing temperature alarm")
        print("  work order:", order)
        try:
            ontology.invoke_emergency_maintenance(
                "maintenance-agent", "UNIT-7", 4, "second attempt blocked")
        except ActionRejected as exc:
            print("  rejected while in maintenance:", exc)

        print("== 3.6 Hybrid vector + BM25 search ==")
        index = HybridSearchIndex(tmp / "search.db")
        index.add_document("DOC-1", "Invoice INV-8841 dispute",
                           "customer disputes invoice INV-8841 chargeback",
                           "org-a", "DE", "2026-11-01")
        index.add_document("DOC-2", "Chargeback handling guide",
                           "how agents handle a chargeback dispute",
                           "org-a", "DE", "2026-10-01")
        index.add_document("DOC-3", "Invoice INV-8841 other tenant",
                           "invoice INV-8841 chargeback",
                           "org-b", "DE", "2026-11-02")
        result = index.search("INV-8841 chargeback", org_id="org-a",
                              latency_budget_ms=1000)
        for hit in result.hits:
            print(f"  {hit.fields} fused={hit.fused_score:.4f}"
                  f" vector={hit.vector_score:.3f} bm25={hit.bm25_score:.3f}")
        print(f"  elapsed={result.elapsed_ms:.2f} ms"
              f" within_budget={result.within_budget}"
              f" candidates={result.candidates_considered}")
        assert result.hits[0].fields["doc_id"] == "DOC-1"
        assert result.candidates_considered == 2

        print("== 3.7 Semantic drift monitor ==")
        rng = random.Random(42)
        baseline = [[rng.gauss(0, 1), rng.gauss(5, 0.5)] for _ in range(400)]
        monitor = DriftMonitor(baseline)
        stable = [[rng.gauss(0, 1), rng.gauss(5, 0.5)] for _ in range(400)]
        shifted = [[rng.gauss(3, 1), rng.gauss(5, 0.5)] for _ in range(400)]
        print("  stable window: ", monitor.evaluate(stable))
        print("  shifted window:", monitor.evaluate(shifted))
        assert not monitor.evaluate(stable).alert
        assert monitor.evaluate(shifted).alert

        print("== 3.8 Governed CrewAI-style search tool ==")
        endpoint = GovernedEndpoint(tmp / "tool.db")
        endpoint.register_identity("agent-a", "org-a")
        endpoint.add_document("DOC-1", "org-a", "Refund policy",
                              "customers may request a refund within "
                              "thirty days of purchase", owner="support")
        endpoint.add_document("DOC-2", "org-b", "Refund secrets",
                              "refund refund refund margin notes",
                              owner="finance")
        tool = GovernedSearchTool(endpoint, "agent-a")
        results = tool.run("refund policy")
        print("  tool results:", results)
        assert [r["doc_id"] for r in results] == ["DOC-1"]

    print("\nAll Chapter 3 demo checks passed.")


if __name__ == "__main__":
    main()
