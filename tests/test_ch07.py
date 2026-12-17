"""Tests for Chapter 7 listings 7.1-7.2."""
import os
import sqlite3
import tempfile
import unittest

from agentic_enterprise.ch07.merkle import (AuditStore, inclusion_proof,
                                            merkle_root, sign_root,
                                            verify_proof, verify_signed_root)
from agentic_enterprise.ch07.policy import (ActionRequest, PolicyEngine,
                                            issue_approval, verify_approval)

SECRET = b"policy-secret"
NOW = 1_700_000_000.0


def high_risk(**overrides):
    fields = dict(action_id="act-1", action_class="credit_denial",
                  actor="agent-9", jurisdiction="EU", legal_effect=True,
                  risk_tier="high")
    fields.update(overrides)
    return ActionRequest(**fields)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.engine = PolicyEngine(SECRET, {"officer-1", "officer-2"})

    def tearDown(self):
        self.engine.close()

    def test_eu_high_risk_legal_action_held_without_signature(self):
        decision = self.engine.evaluate(high_risk(), now=NOW)
        self.assertTrue(decision.require_human_oversight)
        self.assertFalse(decision.allowed)
        self.assertFalse(decision.denied)

    def test_valid_signed_approval_allows(self):
        token = issue_approval(SECRET, "officer-1", "act-1", "credit_denial",
                               ttl_seconds=600, now=NOW)
        decision = self.engine.evaluate(high_risk(), token, now=NOW + 10)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.approver, "officer-1")

    def test_expired_forged_misbound_and_self_approval_held(self):
        expired = issue_approval(SECRET, "officer-1", "act-1",
                                 "credit_denial", ttl_seconds=60, now=NOW)
        self.assertFalse(self.engine.evaluate(
            high_risk(), expired, now=NOW + 61).allowed)
        forged = issue_approval(b"other-key", "officer-1", "act-1",
                                "credit_denial", now=NOW)
        self.assertFalse(self.engine.evaluate(
            high_risk(), forged, now=NOW).allowed)
        misbound = issue_approval(SECRET, "officer-1", "act-OTHER",
                                  "credit_denial", now=NOW)
        self.assertFalse(self.engine.evaluate(
            high_risk(), misbound, now=NOW).allowed)
        self_signed = issue_approval(SECRET, "agent-9", "act-1",
                                     "credit_denial", now=NOW)
        # agent-9 is neither authorised nor distinct from the actor.
        self.assertFalse(self.engine.evaluate(
            high_risk(), self_signed, now=NOW).allowed)
        unauthorised = issue_approval(SECRET, "intern-3", "act-1",
                                      "credit_denial", now=NOW)
        self.assertFalse(self.engine.evaluate(
            high_risk(), unauthorised, now=NOW).allowed)

    def test_low_risk_and_non_eu_paths(self):
        low = self.engine.evaluate(high_risk(risk_tier="low",
                                             action_class="read",
                                             legal_effect=False), now=NOW)
        self.assertTrue(low.allowed)
        self.assertFalse(low.require_human_oversight)
        # Legal class at high risk needs oversight in any jurisdiction.
        us = self.engine.evaluate(high_risk(jurisdiction="US"), now=NOW)
        self.assertTrue(us.require_human_oversight)
        self.assertFalse(us.allowed)
        # EU legal effect at medium risk, non-legal class: no hold.
        medium = self.engine.evaluate(
            high_risk(risk_tier="medium", action_class="data_export"),
            now=NOW)
        self.assertTrue(medium.allowed)

    def test_large_payment_and_prohibited_class(self):
        payment = ActionRequest("pay-1", "payment", "agent-9",
                                jurisdiction="US", risk_tier="low",
                                amount=250_000)
        self.assertTrue(self.engine.evaluate(payment, now=NOW)
                        .require_human_oversight)
        token = issue_approval(SECRET, "officer-2", "pay-1", "payment",
                               now=NOW)
        self.assertTrue(self.engine.evaluate(payment, token, now=NOW).allowed)
        prohibited = ActionRequest("bad-1", "sanctions_evasion", "agent-9",
                                   risk_tier="low")
        token = issue_approval(SECRET, "officer-1", "bad-1",
                               "sanctions_evasion", now=NOW)
        decision = self.engine.evaluate(prohibited, token, now=NOW)
        self.assertTrue(decision.denied)
        self.assertFalse(decision.allowed)

    def test_every_decision_audited(self):
        self.engine.evaluate(high_risk(), now=NOW)
        token = issue_approval(SECRET, "officer-1", "act-1", "credit_denial",
                               now=NOW)
        self.engine.evaluate(high_risk(), token, now=NOW)
        rows = self.engine.audit_rows("act-1")
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["allowed"] for r in rows], [0, 1])
        self.assertTrue(all(r["reasons"] for r in rows))

    def test_token_roundtrip_and_tamper(self):
        token = issue_approval(SECRET, "officer-1", "act-1", "credit_denial",
                               now=NOW)
        payload = verify_approval(SECRET, token)
        self.assertEqual(payload["approver"], "officer-1")
        body, _, sig = token.partition(".")
        self.assertIsNone(verify_approval(SECRET, body + "x." + sig))
        self.assertIsNone(verify_approval(SECRET, "not-a-token"))

    def test_rego_file_mirrors_rules(self):
        path = os.path.join(os.path.dirname(__file__), "..", "src",
                            "agentic_enterprise", "ch07", "policy.rego")
        with open(path, encoding="utf-8") as handle:
            rego = handle.read()
        for needle in ("package sovereign.gate", "require_human_oversight",
                       "credit_denial", "sanctions_evasion",
                       "payment_oversight_threshold := 100000",
                       "valid_approval"):
            self.assertIn(needle, rego)


class TestMerkle(unittest.TestCase):
    KEY = b"hsm-stand-in-key"

    def frames(self, n=5):
        return [f"frame-{i}".encode() for i in range(n)]

    def test_root_deterministic_and_sensitive(self):
        frames = self.frames()
        self.assertEqual(merkle_root(frames), merkle_root(list(frames)))
        changed = frames[:-1] + [b"frame-X"]
        self.assertNotEqual(merkle_root(frames), merkle_root(changed))
        self.assertEqual(len(merkle_root([])), 32)

    def test_inclusion_proofs_verify_for_every_index(self):
        for n in (1, 2, 3, 5, 8, 9):
            frames = self.frames(n)
            root = merkle_root(frames)
            for i in range(n):
                proof = inclusion_proof(frames, i)
                self.assertTrue(verify_proof(frames[i], proof, root),
                                f"n={n} i={i}")
                self.assertFalse(verify_proof(b"forged", proof, root))

    def test_signed_root_verification(self):
        signed = sign_root(merkle_root(self.frames()), self.KEY, 5,
                           sealed_at="2026-12-17T00:00:00+00:00")
        self.assertTrue(verify_signed_root(signed, self.KEY))
        self.assertFalse(verify_signed_root(signed, b"wrong-key"))
        signed.frame_count = 6
        self.assertFalse(verify_signed_root(signed, self.KEY))

    def test_audit_store_seal_and_prove(self):
        store = AuditStore()
        for i in range(6):
            seq = store.append({"step": i, "tool": "ledger.read",
                                "approver": "officer-1" if i == 3 else None})
            self.assertEqual(seq, i + 1)
        seal = store.seal(self.KEY)
        report = store.verify(self.KEY)
        self.assertTrue(report["ok"], report)
        frame, proof, root = store.prove(4)
        self.assertTrue(verify_proof(frame, proof, root))
        self.assertEqual(root.hex(), seal.root)
        store.close()

    def test_append_only_triggers_block_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "audit.db")
            store = AuditStore(path)
            store.append({"step": 0})
            store.seal(self.KEY)
            raw = sqlite3.connect(path)
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("UPDATE audit_frames SET frame='x' WHERE seq=1")
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("DELETE FROM audit_frames WHERE seq=1")
            raw.close()
            self.assertTrue(store.verify(self.KEY)["ok"])
            store.close()

    def test_tamper_detection_after_trigger_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "audit.db")
            store = AuditStore(path)
            for i in range(4):
                store.append({"step": i, "amount": 100 * (i + 1)})
            store.seal(self.KEY)
            self.assertTrue(store.verify(self.KEY)["ok"])
            # Attacker with file access drops the trigger and edits history.
            raw = sqlite3.connect(path)
            raw.execute("DROP TRIGGER audit_frames_no_update")
            raw.execute("UPDATE audit_frames SET frame=? WHERE seq=2",
                        ('{"amount":999999,"step":1}',))
            raw.commit()
            raw.close()
            report = store.verify(self.KEY)
            self.assertFalse(report["ok"])
            self.assertIn("root mismatch", report["reason"])
            store.close()

    def test_frames_after_seal_detected(self):
        store = AuditStore()
        store.append({"step": 0})
        store.seal(self.KEY)
        store.append({"step": 1})
        report = store.verify(self.KEY)
        self.assertFalse(report["ok"])
        store.close()


if __name__ == "__main__":
    unittest.main()
