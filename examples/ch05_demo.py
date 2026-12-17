"""Chapter 5 demo: listings 5.1-5.4 end to end on temporary databases.

Run from the repository root:
    PYTHONPATH=src python3 examples/ch05_demo.py
Every printed claim is checked with an assert, so a clean exit means the
flows behaved as printed.
"""

import sqlite3
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_enterprise.ch05.listing_5_1_skill_manifest import (
    SkillRegistry,
    ToolNotAllowed,
    load_manifest,
)
from agentic_enterprise.ch05.listing_5_2_spend_policy import (
    SpendPolicy,
    SpendPolicyEngine,
    SpendRequest,
)
from agentic_enterprise.ch05.listing_5_3_skill_routing import SkillRouter
from agentic_enterprise.ch05.listing_5_4_audit_log import AuditLog

MANIFEST = (Path(__file__).resolve().parents[1] / "src" / "agentic_enterprise"
            / "ch05" / "invoice-reconcile.yaml")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        print("== 5.1 Skill manifest, registry, gateway ==")
        manifest = load_manifest(MANIFEST)
        print(f"  {manifest.name} {manifest.version} tier={manifest.tier}"
              f" owner={manifest.owner}")
        print(f"  allowlisted tools: {list(manifest.tools)}")
        registry = SkillRegistry(tmp / "skills.db")
        registry.register(manifest)
        errors = registry.validate_input(
            "invoice-reconcile", "1.3.0",
            {"document_uri": "s3://invoices/2026/8841.pdf",
             "supplier_id": "SUP-123456"})
        print("  valid input errors:", errors)
        assert errors == []
        bad = registry.validate_input(
            "invoice-reconcile", "1.3.0",
            {"document_uri": "https://evil.example/x", "supplier_id": "X"})
        print("  invalid input errors:", bad)
        assert len(bad) == 2
        assert registry.check_tool_call("invoice-reconcile", "1.3.0",
                                        "mcp://erp/invoices.draft")
        try:
            registry.require_tool_call("invoice-reconcile", "1.3.0",
                                       "mcp://erp/payments.release")
        except ToolNotAllowed as exc:
            print("  gateway rejected unlisted tool:", exc)
        print("  gateway log:", registry.gateway_log())

        print("== 5.2 Market-aware spend policy ==")
        engine = SpendPolicyEngine(
            tmp / "spend.db",
            policy=SpendPolicy(hard_cap_cents=50_000, leniency=1.15))
        engine.upsert_market_rate("hotel", "San Francisco", "2026-12-10",
                                  30_000, source="demo-feed")
        engine.upsert_market_rate("hotel", "Smalltown", "2026-12-10", 8_000,
                                  source="demo-feed")
        requests = [
            SpendRequest("emp-1", "hotel", "San Francisco", "2026-12-12",
                         32_000, True),    # within market x leniency
            SpendRequest("emp-2", "hotel", "Smalltown", "2026-12-12",
                         32_000, True),    # same amount, cheap city: review
            SpendRequest("emp-3", "hotel", "San Francisco", "2026-12-12",
                         60_000, True),    # over hard cap: reject
            SpendRequest("emp-4", "hotel", "San Francisco", "2026-12-12",
                         30_000, False),   # no receipt: review
        ]
        batch = engine.evaluate_batch(requests)
        for request, decision in zip(requests, batch["decisions"]):
            print(f"  {request.employee} {request.city:<14}"
                  f" amount={request.amount_cents:>6}"
                  f" -> {decision.decision:<7} limit={decision.limit_cents}"
                  f" ({'; '.join(decision.reasons)})")
        print("  batch counts:", batch["counts"],
              "approved_cents:", batch["approved_cents"])
        assert batch["counts"] == {"approve": 1, "review": 2, "reject": 1}

        print("== 5.3 Two-stage skill routing ==")
        router = SkillRouter(tmp / "router.db")
        router.register_skill(
            "invoice-reconcile", "finance",
            "match supplier invoices to purchase orders and reconcile "
            "invoice amounts for payment", required_roles=["finance", "admin"])
        router.register_skill(
            "expense-report", "finance",
            "submit employee expense receipts and travel reimbursement claims")
        router.register_skill(
            "contract-review", "legal",
            "review contract clauses indemnity liability and termination "
            "terms", required_roles=["legal", "admin"])
        router.register_skill(
            "deploy-service", "infrastructure",
            "deploy containers to kubernetes clusters and roll back releases")
        result = router.route(
            "reconcile this supplier invoice against the purchase order",
            role="finance")
        print(f"  domain={result.domain} ({result.domain_score:.3f})"
              f" matches={[(m.name, round(m.score, 3)) for m in result.matches]}")
        assert result.matches[0].name == "invoice-reconcile"
        blocked = router.route("reconcile supplier invoice purchase order",
                               role="operations")
        print("  operations role matches:",
              [m.name for m in blocked.matches],
              "(finance-only skill filtered before ranking)")
        assert "invoice-reconcile" not in [m.name for m in blocked.matches]
        gibberish = router.route("zebra quantum banana smoothie", role="admin")
        print("  gibberish below_threshold:", gibberish.below_threshold)
        assert gibberish.below_threshold

        print("== 5.4 Hash-chained audit log ==")
        audit = AuditLog(tmp / "audit.db", hash_payloads=True)

        def worker(worker_id: int) -> None:
            for i in range(25):
                audit.append(f"agent-{worker_id}", "model_call", {
                    "prompt": f"private prompt {worker_id}-{i}",
                    "output": f"private output {worker_id}-{i}",
                    "tool": "mcp://erp/invoices.draft",
                })

        threads = [threading.Thread(target=worker, args=(n,))
                   for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        checkpoint = audit.checkpoint()
        print(f"  concurrent appends: records={checkpoint['records']}"
              f" head={checkpoint['head_hash'][:16]}..."
              f" verify={audit.verify()}")
        assert checkpoint["records"] == 100
        assert audit.verify() == -1
        sample = audit.events()[0]["payload"]
        print("  stored payload (hashes, not raw text):", sample)
        assert "prompt" not in sample and "prompt_sha256" in sample

        conn = sqlite3.connect(tmp / "audit.db")
        conn.execute("UPDATE audit_events SET payload_json = ? WHERE seq = 42",
                     ('{"tool": "mcp://erp/payments.release"}',))
        conn.commit()
        conn.close()
        print("  after tampering with seq 42, verify() ->", audit.verify())
        assert audit.verify() == 42

    print("\nAll Chapter 5 demo checks passed.")


if __name__ == "__main__":
    main()
