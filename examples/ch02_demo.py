"""Chapter 2 demo: run listings 2.1-2.6 end to end against temp files.

Usage: PYTHONPATH=src python3 examples/ch02_demo.py
"""
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_enterprise.ch02.listing_2_1_query_tool import (  # noqa: E402
    QueryValidationError, SafeQueryExecutor, create_demo_database)
from agentic_enterprise.ch02.listing_2_2_ast_security import (  # noqa: E402
    safe_eval_math, verify_python)
from agentic_enterprise.ch02.listing_2_3_policy_engine import evaluate  # noqa: E402
from agentic_enterprise.ch02.listing_2_4_state_machine import (  # noqa: E402
    AgentSession, AuditLog, StateViolation)
from agentic_enterprise.ch02.listing_2_5_bubblewrap import (  # noqa: E402
    BubblewrapUnavailable, SandboxSpec, build_bwrap_argv, run_sandboxed)
from agentic_enterprise.ch02.listing_2_6_landlock import (  # noqa: E402
    LandlockUnavailable, landlock_abi_version, plan_ruleset)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ch02-demo-"))
    print(f"demo dir: {tmp}")

    # 2.1 Safe query tool
    db = str(tmp / "shop.db")
    create_demo_database(db)
    with sqlite3.connect(db) as conn:
        for i in range(10):
            conn.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                         (f"ORD-{i:06d}", "acct-1", "shipped", 1000 + i, "note"))
    rows = SafeQueryExecutor(db).execute({
        "target_table": "orders_view", "record_limit": 3,
        "filter_column": "status", "filter_value": "shipped"})
    print(f"2.1 query returned {len(rows)} rows, first={rows[0]}")
    try:
        SafeQueryExecutor(db).execute(
            {"target_table": "orders", "record_limit": 3})
    except QueryValidationError as exc:
        print(f"2.1 base-table query rejected: {exc}")

    # 2.2 AST visitor + safe evaluator
    violations = verify_python("import os\nos.system('id')\nx = ''.__class__")
    print("2.2 violations:", [v.detail for v in violations])
    print(f"2.2 safe_eval_math('sqrt(144) + 2**3') = "
          f"{safe_eval_math('sqrt(144) + 2**3')}")

    # 2.3 Default-deny policy
    good = evaluate({"imports": ["math"], "shell_binary": "ls",
                     "file_path": "/workspace/ephemeral/out.txt"})
    bad = evaluate({"imports": ["os"], "shell_binary": "curl",
                    "file_path": "/etc/passwd"})
    print(f"2.3 policy allow={good.allow}; deny reasons={list(bad.reasons)}")

    # 2.4 State machine
    audit = AuditLog(str(tmp / "audit.db"))
    session = AgentSession("demo-session", audit=audit)
    try:
        session.perform("execute_refund", amount_cents=100)
    except StateViolation as exc:
        print(f"2.4 refund while unauthenticated rejected: {exc}")
    session.perform("identify_customer")
    session.perform("check_balance", tool=lambda: {"invoice_total_cents": 5000})
    session.perform("execute_refund",
                    tool=lambda amount_cents: print(
                        f"2.4 refund tool ran: {amount_cents} cents"),
                    amount_cents=2500)
    print(f"2.4 final state={session.state}, "
          f"rejected attempts audited={len(audit.rejected())}")

    # 2.5 Bubblewrap
    workspace = tmp / "ephemeral"
    workspace.mkdir()
    script = workspace / "tool_script.py"
    script.write_text(
        "import os\nprint('inside sandbox, pid', os.getpid())\n"
        "print('workspace files:', sorted(os.listdir('/workspace')))\n")
    spec = SandboxSpec(workspace, script, interpreter=sys.executable)
    print("2.5 argv:", " ".join(build_bwrap_argv(spec)))
    try:
        result = run_sandboxed(spec)
        print(f"2.5 bwrap exit={result.returncode} stdout={result.stdout.strip()!r}")
        if result.stderr.strip():
            print(f"2.5 bwrap stderr={result.stderr.strip()!r}")
    except BubblewrapUnavailable as exc:
        print(f"2.5 bwrap unavailable: {exc}")

    # 2.6 Landlock planner + child-process restriction
    plan = plan_ruleset(["/usr"], [workspace])
    print("2.6 plan:", plan.describe())
    try:
        print(f"2.6 kernel Landlock ABI version: {landlock_abi_version()}")
    except LandlockUnavailable as exc:
        print(f"2.6 Landlock unavailable here: {exc}")
        return
    secret = tmp / "secret.txt"
    secret.write_text("outside the ruleset")
    (workspace / "ok.txt").write_text("inside the ruleset")
    child = (
        "from agentic_enterprise.ch02.listing_2_6_landlock import"
        " plan_ruleset, apply_plan\n"
        f"apply_plan(plan_ruleset([], [{str(workspace)!r}]))\n"
        f"print('allowed read:', open({str(workspace / 'ok.txt')!r}).read())\n"
        "try:\n"
        f"    open({str(secret)!r}).read()\n"
        "    print('LEAKED')\n"
        "except PermissionError:\n"
        "    print('outside read blocked by Landlock')\n")
    env = {**os.environ, "PYTHONPATH": str(
        Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run([sys.executable, "-c", child],
                            capture_output=True, text=True, env=env, timeout=30)
    print(f"2.6 child exit={result.returncode}:\n{result.stdout.strip()}")
    if result.stderr.strip():
        print(f"2.6 child stderr={result.stderr.strip()!r}")
    print(f"2.6 bwrap present: {shutil.which('bwrap') is not None}")


if __name__ == "__main__":
    main()
