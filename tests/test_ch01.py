"""Tests for Chapter 1 listings 1.1-1.6."""
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from decimal import Decimal
from pathlib import Path

from agentic_enterprise.ch01.listing_1_1_awu import (
    StateMutation, Tariff, ToolCall, ToolComplexity, Workload,
    calculate_awu, price_milli_awu, price_workload)
from agentic_enterprise.ch01.listing_1_2_refund_tool import (
    REFUND_TOOL_SCHEMA, RefundError, RefundService, SchemaValidationError,
    parse_refund_request, validate_against_schema)
from agentic_enterprise.ch01.listing_1_3_awu_estimate_tool import (
    AwuEstimateTool, create_usage_ledger)
from agentic_enterprise.ch01.listing_1_4_idempotent_ledger import (
    REDIS_LUA_DEBIT, IdempotencyConflict, IdempotentLedger, InsufficientFunds)
from agentic_enterprise.ch01.listing_1_5_state_binding import (
    BindingError, ProposedAction, StateBindingService)
from agentic_enterprise.ch01.listing_1_6_webhook_receiver import (
    WebhookServer, WebhookStore, send_webhook, sign_payload)

SECRET = b"test-webhook-secret"


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestListing11Auw(unittest.TestCase):
    def test_deterministic_composite(self):
        w = Workload(input_tokens=1000, output_tokens=250, runtime_ms=2000,
                     tool_calls=(ToolCall(ToolComplexity.QUERY, 2),))
        b = calculate_awu(w)
        self.assertEqual(b.token_milli, 1000 + 1000)
        self.assertEqual(b.runtime_milli, 1000)
        self.assertEqual(b.tool_milli, 500)
        self.assertEqual(b.total_milli, 3500)  # read-only x1.0
        self.assertEqual(b.total_awu, Decimal("3.500"))
        self.assertEqual(calculate_awu(w), b)  # deterministic

    def test_financial_write_multiplier(self):
        base = dict(input_tokens=1000, output_tokens=0, runtime_ms=0)
        ro = calculate_awu(Workload(**base))
        fin = calculate_awu(Workload(
            **base, mutation=StateMutation.FINANCIAL_WRITE))
        self.assertEqual(fin.total_milli, ro.total_milli * 5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Workload(input_tokens=-1, output_tokens=0, runtime_ms=0)
        with self.assertRaises(TypeError):
            Workload(input_tokens=1.5, output_tokens=0, runtime_ms=0)
        with self.assertRaises(ValueError):
            Workload(input_tokens=0, output_tokens=0, runtime_ms=10**9)

    def test_tariff_pricing_no_float(self):
        tariff = Tariff(Decimal("0.02"), "USD")
        self.assertEqual(price_milli_awu(3500, tariff), Decimal("0.07"))
        w = Workload(input_tokens=1000, output_tokens=250, runtime_ms=2000)
        self.assertEqual(price_workload(w, tariff), Decimal("0.06"))
        with self.assertRaises(TypeError):
            Tariff(0.02)  # float money refused


class TestListing12Refund(TempDirTest):
    def setUp(self):
        super().setUp()
        self.service = RefundService(str(self.dir / "refunds.db"))
        self.service.create_account("acct-1", 0)
        self.service.create_order("ORD-000123", "acct-1", Decimal("100.00"))
        self.payload = {
            "order_id": "ORD-000123", "amount": "49.99", "currency": "USD",
            "reason_code": "damaged_goods", "idempotency_key": "refund-key-1"}

    def test_schema_shape(self):
        self.assertFalse(REFUND_TOOL_SCHEMA["additionalProperties"])
        self.assertIn("idempotency_key", REFUND_TOOL_SCHEMA["required"])

    def test_validator_rejections(self):
        cases = [
            ({**self.payload, "extra": 1}, "additional"),
            ({k: v for k, v in self.payload.items() if k != "idempotency_key"},
             "required"),
            ({**self.payload, "reason_code": "whatever"}, "enum"),
            ({**self.payload, "order_id": "ORD-123; DROP TABLE orders"}, "pattern"),
            ({**self.payload, "amount": "0.00"}, "outside"),
            ({**self.payload, "amount": "99999.99"}, "outside"),
            ({**self.payload, "amount": 49.99}, "string"),
        ]
        for payload, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaises(SchemaValidationError) as ctx:
                    parse_refund_request(payload)
                self.assertIn(fragment, str(ctx.exception))

    def test_generic_validator_bounds(self):
        schema = {"type": "object",
                  "properties": {"n": {"type": "integer", "minimum": 1,
                                       "maximum": 50}},
                  "required": ["n"], "additionalProperties": False}
        validate_against_schema({"n": 50}, schema)
        with self.assertRaises(SchemaValidationError):
            validate_against_schema({"n": 51}, schema)

    def test_idempotent_execution(self):
        first = self.service.refund(self.payload)
        self.assertFalse(first.duplicate)
        self.assertEqual(self.service.account_balance_cents("acct-1"), 4999)
        retry = self.service.refund(self.payload)
        self.assertTrue(retry.duplicate)
        self.assertEqual(retry.refund_id, first.refund_id)
        self.assertEqual(self.service.account_balance_cents("acct-1"), 4999)

    def test_key_reuse_different_params_rejected(self):
        self.service.refund(self.payload)
        with self.assertRaises(RefundError):
            self.service.refund({**self.payload, "amount": "10.00"})

    def test_over_refund_and_unknown_order(self):
        with self.assertRaises(RefundError):
            self.service.refund({**self.payload, "amount": "100.01",
                                 "idempotency_key": "refund-key-2"})
        with self.assertRaises(RefundError):
            self.service.refund({**self.payload, "order_id": "ORD-999999",
                                 "idempotency_key": "refund-key-3"})
        self.assertEqual(self.service.account_balance_cents("acct-1"), 0)


class TestListing13EstimateTool(TempDirTest):
    def test_estimate_never_debits(self):
        db = str(self.dir / "ledger.db")
        create_usage_ledger(db, {"acct-1": 100_000})
        with sqlite3.connect(db) as conn:
            conn.execute("INSERT INTO awu_usage(account_id,milli_awu)"
                         " VALUES ('acct-1', 5000)")
        tool = AwuEstimateTool(db)
        self.assertEqual(tool.name, "awu_usage_estimate")
        result = tool.run("acct-1", input_tokens=1000, output_tokens=250,
                          runtime_ms=2000, tool_complexity="query",
                          tool_count=2)
        self.assertEqual(result["estimated_milli_awu"], 3500)
        self.assertFalse(result["debited"])
        self.assertTrue(result["affordable"])
        self.assertEqual(result["historical_usage_milli_awu"], 5000)
        # Balance provably unchanged, read back independently.
        with sqlite3.connect(db) as conn:
            balance = conn.execute(
                "SELECT balance_milli_awu FROM awu_accounts"
                " WHERE account_id='acct-1'").fetchone()[0]
        self.assertEqual(balance, 100_000)

    def test_run_json_and_unknown_account(self):
        db = str(self.dir / "ledger.db")
        create_usage_ledger(db, {"acct-1": 10})
        tool = AwuEstimateTool(db)
        out = json.loads(tool.run_json(json.dumps({
            "account_id": "acct-1", "input_tokens": 0, "output_tokens": 0,
            "runtime_ms": 0})))
        self.assertEqual(out["estimated_milli_awu"], 0)
        self.assertFalse(out["affordable"] is False)  # 10 >= 0
        with self.assertRaises(KeyError):
            tool.run("nope", 0, 0, 0)
        with self.assertRaises(ValueError):
            tool.run_json('{"account_id": "acct-1", "input_tokens": 0,'
                          ' "output_tokens": 0, "runtime_ms": 0, "x": 1}')


class TestListing14Ledger(TempDirTest):
    def setUp(self):
        super().setUp()
        self.ledger = IdempotentLedger(str(self.dir / "ledger.db"))
        self.ledger.open_account("acct-1", 10_000)

    def test_lua_script_present(self):
        self.assertIn("DECRBY", REDIS_LUA_DEBIT)
        self.assertIn("HGET", REDIS_LUA_DEBIT)

    def test_debit_duplicate_and_conflict(self):
        r1 = self.ledger.debit("acct-1", 2500, "key-1")
        self.assertEqual(r1.balance_after_milli_awu, 7500)
        r2 = self.ledger.debit("acct-1", 2500, "key-1")
        self.assertTrue(r2.duplicate)
        self.assertEqual(r2.balance_after_milli_awu, 7500)
        self.assertEqual(self.ledger.balance("acct-1"), 7500)
        with self.assertRaises(IdempotencyConflict):
            self.ledger.debit("acct-1", 999, "key-1")

    def test_insufficient_funds_no_partial_debit(self):
        with self.assertRaises(InsufficientFunds):
            self.ledger.debit("acct-1", 10_001, "key-big")
        self.assertEqual(self.ledger.balance("acct-1"), 10_000)
        # The failed key is not burned: a smaller retry succeeds.
        self.ledger.debit("acct-1", 10_000, "key-big")
        self.assertEqual(self.ledger.balance("acct-1"), 0)

    def test_concurrent_duplicate_debits(self):
        results, errors = [], []

        def worker():
            try:
                results.append(self.ledger.debit("acct-1", 3000, "key-race"))
            except Exception as exc:  # noqa: BLE001 - collected for assert
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(sum(1 for r in results if not r.duplicate), 1)
        self.assertTrue(all(r.balance_after_milli_awu == 7000 for r in results))
        self.assertEqual(self.ledger.balance("acct-1"), 7000)


class TestListing15StateBinding(TempDirTest):
    def setUp(self):
        super().setUp()
        self.db = str(self.dir / "crm.db")
        self.svc = StateBindingService(self.db)
        self.svc.seed("accounts", [{"account_id": "A1", "name": "Acme",
                                    "billing_email": "a@acme.example",
                                    "tier": "gold",
                                    "internal_credit_score": 720}])
        self.svc.seed("orders", [{"order_id": "O1", "account_id": "A1",
                                  "status": "pending", "total_cents": 5000}])
        self.svc.seed("cases", [{"case_id": "C1", "account_id": "A1",
                                 "subject": "help", "status": "open"}])

    def test_authorised_commit_with_audit(self):
        result = self.svc.invoke("service_agent",
                                 ProposedAction("orders", "O1",
                                                {"status": "confirmed"}))
        self.assertEqual(result.updated_fields, ("status",))
        rows = self.svc.query("service_agent", "orders", "order_id", "O1")
        self.assertEqual(rows[0]["status"], "confirmed")
        with sqlite3.connect(self.db) as conn:
            audit = conn.execute("SELECT agent_id, object_name FROM"
                                 " binding_audit").fetchall()
        self.assertEqual(audit, [("service_agent", "orders")])

    def test_unauthorised_field_write_rejected(self):
        with self.assertRaises(BindingError) as ctx:
            self.svc.invoke("service_agent",
                            ProposedAction("orders", "O1", {"discount_pct": 10}))
        self.assertEqual(ctx.exception.code, "field_not_writable")
        with self.assertRaises(BindingError):
            self.svc.invoke("readonly_agent",
                            ProposedAction("cases", "C1", {"status": "closed"}))
        with self.assertRaises(BindingError):
            self.svc.invoke("ghost_agent",
                            ProposedAction("cases", "C1", {"status": "closed"}))

    def test_illegal_transition_guard(self):
        with self.assertRaises(BindingError) as ctx:
            self.svc.invoke("service_agent",
                            ProposedAction("orders", "O1",
                                           {"status": "delivered"}))
        self.assertEqual(ctx.exception.code, "illegal_transition")

    def test_sensitive_field_not_readable(self):
        rows = self.svc.query("billing_agent", "accounts", "account_id", "A1")
        self.assertNotIn("internal_credit_score", rows[0])
        with self.assertRaises(BindingError):
            self.svc.query("billing_agent", "accounts",
                           "internal_credit_score", 720)
        # Parameterisation: injection string matches nothing, breaks nothing.
        self.assertEqual(self.svc.query("billing_agent", "accounts",
                                        "name", "Acme' OR '1'='1"), [])


class TestListing16Webhook(TempDirTest):
    def setUp(self):
        super().setUp()
        self.store = WebhookStore(str(self.dir / "hooks.db"))
        self.store.create_account("acct-1", 1000)
        self.server = WebhookServer(SECRET, self.store).start()
        self.payload = {"event_type": "balance.credit",
                        "account_id": "acct-1", "amount_cents": 250}

    def tearDown(self):
        self.server.stop()
        super().tearDown()

    def test_signed_delivery_and_idempotent_redelivery(self):
        status, body = send_webhook(self.server.url, SECRET, self.payload, "k1")
        self.assertEqual((status, body["status"]), (200, "applied"))
        self.assertEqual(self.store.balance("acct-1"), 1250)
        status, body = send_webhook(self.server.url, SECRET, self.payload, "k1")
        self.assertEqual((status, body["status"]), (200, "duplicate"))
        self.assertEqual(self.store.balance("acct-1"), 1250)

    def test_bad_signature_rejected(self):
        status, _ = send_webhook(self.server.url, b"wrong-secret",
                                 self.payload, "k2")
        self.assertEqual(status, 401)
        self.assertEqual(self.store.balance("acct-1"), 1000)

    def test_replayed_timestamp_rejected(self):
        status, _ = send_webhook(self.server.url, SECRET, self.payload, "k3",
                                 timestamp=int(time.time()) - 3600)
        self.assertEqual(status, 401)
        self.assertEqual(self.store.balance("acct-1"), 1000)

    def test_typed_payload_validation(self):
        bad = {"event_type": "balance.credit", "account_id": "acct-1",
               "amount_cents": -5}
        status, _ = send_webhook(self.server.url, SECRET, bad, "k4")
        self.assertEqual(status, 400)
        self.assertEqual(self.store.balance("acct-1"), 1000)

    def test_signature_covers_exact_bytes(self):
        body = b'{"a": 1}'
        self.assertNotEqual(sign_payload(SECRET, 100, body),
                            sign_payload(SECRET, 100, b'{"a":1}'))


if __name__ == "__main__":
    unittest.main()
