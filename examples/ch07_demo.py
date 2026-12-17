"""Chapter 7 demo: human-oversight policy gate (7.1, policy.rego twin)
and Merkle audit trail (7.2).  Run: PYTHONPATH=src python3 examples/ch07_demo.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agentic_enterprise.ch07.merkle import AuditStore, verify_proof
from agentic_enterprise.ch07.policy import (ActionRequest, PolicyEngine,
                                            issue_approval)

SECRET = b"demo-policy-secret"
AUDIT_KEY = b"demo-hsm-stand-in-key"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # 7.1 -- EU high-risk legal action held until a human signs.
        engine = PolicyEngine(SECRET, {"officer-1"},
                              db_path=os.path.join(tmp, "policy.db"))
        request = ActionRequest(
            action_id="act-credit-42", action_class="credit_denial",
            actor="agent-9", jurisdiction="EU", legal_effect=True,
            risk_tier="high")
        held = engine.evaluate(request)
        assert held.require_human_oversight and not held.allowed
        print(f"7.1 held without signature: {held.reasons[-1]}")
        token = issue_approval(SECRET, "officer-1", "act-credit-42",
                               "credit_denial", ttl_seconds=600)
        approved = engine.evaluate(request, token)
        assert approved.allowed and approved.approver == "officer-1"
        print(f"7.1 approved with signed token: {approved.reasons[-1]}")
        low = engine.evaluate(ActionRequest(
            "act-read-1", "read", "agent-9", risk_tier="low"))
        assert low.allowed and not low.require_human_oversight
        print(f"7.1 low-risk read allowed; audit rows "
              f"{len(engine.audit_rows())} (every decision recorded)")

        # 7.2 -- frames -> Merkle root -> signed seal -> inclusion proof.
        store = AuditStore(os.path.join(tmp, "audit.db"))
        for step in range(6):
            store.append({"step": step, "prompt_version": "p17",
                          "tool": "ledger.read" if step < 5 else "credit.deny",
                          "approver": "officer-1" if step == 5 else None})
        seal = store.seal(AUDIT_KEY)
        report = store.verify(AUDIT_KEY)
        assert report["ok"], report
        print(f"7.2 sealed {seal.frame_count} frames, root "
              f"{seal.root[:16]}..., signature {seal.signature[:16]}...")
        frame, proof, root = store.prove(6)
        assert verify_proof(frame, proof, root)
        assert not verify_proof(b'{"step":99}', proof, root)
        print(f"7.2 inclusion proof for frame 6: {len(proof)} sibling "
              f"hashes, verifies against the signed root; forged frame "
              f"rejected")
        print("ch07 demo OK")


if __name__ == "__main__":
    main()
