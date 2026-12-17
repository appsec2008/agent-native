"""Chapter 1 demo: run listings 1.1-1.6 end to end against temp files.

Usage: PYTHONPATH=src python3 examples/ch01_demo.py
"""
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_enterprise.ch01.listing_1_1_awu import (  # noqa: E402
    StateMutation, Tariff, ToolCall, ToolComplexity, Workload,
    calculate_awu, price_workload)
from agentic_enterprise.ch01.listing_1_2_refund_tool import RefundService  # noqa: E402
from agentic_enterprise.ch01.listing_1_3_awu_estimate_tool import (  # noqa: E402
    AwuEstimateTool, create_usage_ledger)
from agentic_enterprise.ch01.listing_1_4_idempotent_ledger import (  # noqa: E402
    IdempotentLedger)
from agentic_enterprise.ch01.listing_1_5_state_binding import (  # noqa: E402
    BindingError, ProposedAction, StateBindingService)
from agentic_enterprise.ch01.listing_1_6_webhook_receiver import (  # noqa: E402
    WebhookServer, WebhookStore, send_webhook)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ch01-demo-"))
    print(f"demo dir: {tmp}")

    # 1.1 AWU calculation + tariff
    workload = Workload(
        input_tokens=4000, output_tokens=800, runtime_ms=3200,
        mutation=StateMutation.FINANCIAL_WRITE,
        tool_calls=(ToolCall(ToolComplexity.QUERY, 3),
                    ToolCall(ToolComplexity.TRANSACTION, 1)))
    breakdown = calculate_awu(workload)
    tariff = Tariff(Decimal("0.02"), "USD")
    print(f"1.1 AWU: {breakdown.total_awu} AWU "
          f"({breakdown.total_milli} milli-AWU), "
          f"price ${price_workload(workload, tariff)}")

    # 1.2 Refund tool: validate + execute idempotently
    refunds = RefundService(str(tmp / "refunds.db"))
    refunds.create_account("acct-1", 0)
    refunds.create_order("ORD-000123", "acct-1", Decimal("100.00"))
    payload = {"order_id": "ORD-000123", "amount": "49.99", "currency": "USD",
               "reason_code": "damaged_goods", "idempotency_key": "demo-refund-1"}
    first = refunds.refund(payload)
    retry = refunds.refund(payload)
    print(f"1.2 refund #{first.refund_id} applied; retry duplicate="
          f"{retry.duplicate}; account balance="
          f"{refunds.account_balance_cents('acct-1')} cents")

    # 1.3 Read-only estimate tool
    ledger_db = str(tmp / "usage.db")
    create_usage_ledger(ledger_db, {"acct-1": 100_000})
    estimate = AwuEstimateTool(ledger_db).run(
        "acct-1", input_tokens=4000, output_tokens=800, runtime_ms=3200,
        tool_complexity="transaction", tool_count=1, mutation="financial_write")
    print(f"1.3 estimate: {estimate['estimated_awu']} AWU "
          f"(${estimate['estimated_price']}), debited={estimate['debited']}, "
          f"balance still {estimate['balance_after_estimate_milli_awu']} milli-AWU")

    # 1.4 Idempotent ledger debit
    ledger = IdempotentLedger(str(tmp / "ledger.db"))
    ledger.open_account("acct-1", 100_000)
    debit = ledger.debit("acct-1", breakdown.total_milli, "demo-debit-1")
    dupe = ledger.debit("acct-1", breakdown.total_milli, "demo-debit-1")
    print(f"1.4 debit {debit.cost_milli_awu} milli-AWU -> balance "
          f"{debit.balance_after_milli_awu}; duplicate replay duplicate="
          f"{dupe.duplicate}, balance {ledger.balance('acct-1')}")

    # 1.5 Deterministic state binding (Apex equivalent)
    crm = StateBindingService(str(tmp / "crm.db"))
    crm.seed("orders", [{"order_id": "O1", "account_id": "A1",
                         "status": "pending", "total_cents": 5000}])
    result = crm.invoke("service_agent",
                        ProposedAction("orders", "O1", {"status": "confirmed"}))
    print(f"1.5 bound orders.O1 status=confirmed, audit row #{result.audit_id}")
    try:
        crm.invoke("service_agent",
                   ProposedAction("orders", "O1", {"discount_pct": 90}))
    except BindingError as exc:
        print(f"1.5 unauthorised write rejected: {exc.code} ({exc})")

    # 1.6 Authenticated webhook receiver
    store = WebhookStore(str(tmp / "hooks.db"))
    store.create_account("acct-1", 1000)
    secret = b"demo-secret"
    with WebhookServer(secret, store) as server:
        status, body = send_webhook(
            server.url, secret,
            {"event_type": "balance.credit", "account_id": "acct-1",
             "amount_cents": 250}, "demo-hook-1")
        print(f"1.6 webhook HTTP {status}: {body}; "
              f"balance={store.balance('acct-1')} cents")
        status, body = send_webhook(
            server.url, b"forged",
            {"event_type": "balance.credit", "account_id": "acct-1",
             "amount_cents": 99999}, "demo-hook-2")
        print(f"1.6 forged webhook HTTP {status}: {body}; "
              f"balance still {store.balance('acct-1')} cents")


if __name__ == "__main__":
    main()
