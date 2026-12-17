"""Tests for Chapter 2 listings 2.1-2.6."""
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agentic_enterprise.ch02.listing_2_1_query_tool import (
    QUERY_TOOL_SCHEMA, QueryValidationError, SafeQueryExecutor,
    create_demo_database, validate_query_args)
from agentic_enterprise.ch02.listing_2_2_ast_security import (
    UnsafeCodeError, safe_eval_math, verify_python)
from agentic_enterprise.ch02.listing_2_3_policy_engine import (
    evaluate, load_rego_policy, require_allowed)
from agentic_enterprise.ch02.listing_2_4_state_machine import (
    AgentSession, AuditLog, StateViolation, validate_transition)
from agentic_enterprise.ch02.listing_2_5_bubblewrap import (
    BubblewrapUnavailable, SandboxConfigError, SandboxSpec,
    build_bwrap_argv, run_sandboxed)
from agentic_enterprise.ch02.listing_2_6_landlock import (
    READ_ONLY, READ_WRITE, LandlockUnavailable, PlanError,
    landlock_abi_version, plan_ruleset)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestListing21QueryTool(TempDirTest):
    def setUp(self):
        super().setUp()
        self.db = str(self.dir / "shop.db")
        create_demo_database(self.db)
        with sqlite3.connect(self.db) as conn:
            for i in range(60):
                conn.execute(
                    "INSERT INTO orders VALUES (?,?,?,?,?)",
                    (f"ORD-{i:06d}", "acct-1", "shipped" if i % 2 else "pending",
                     1000 + i, "secret note"))
            conn.execute("INSERT INTO invoices VALUES ('INV-1','acct-1','open',"
                         "5000,'tok_secret')")
        self.executor = SafeQueryExecutor(self.db)

    def test_schema_shape(self):
        self.assertEqual(QUERY_TOOL_SCHEMA["properties"]["record_limit"]
                         ["maximum"], 50)
        self.assertFalse(QUERY_TOOL_SCHEMA["additionalProperties"])

    def test_execute_with_filter_and_limit(self):
        rows = self.executor.execute({
            "target_table": "orders_view", "record_limit": 5,
            "filter_column": "status", "filter_value": "shipped"})
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["status"] == "shipped" for r in rows))
        self.assertNotIn("internal_note", rows[0])  # view hides it
        rows = self.executor.execute(
            {"target_table": "invoices_view", "record_limit": 50})
        self.assertEqual(rows[0]["invoice_id"], "INV-1")
        self.assertNotIn("payment_token", rows[0])

    def test_rejections(self):
        bad = [
            {"target_table": "orders", "record_limit": 5},          # base table
            {"target_table": "orders_view", "record_limit": 0},
            {"target_table": "orders_view", "record_limit": 51},
            {"target_table": "orders_view", "record_limit": 5, "x": 1},
            {"target_table": "orders_view", "record_limit": 5,
             "filter_column": "internal_note", "filter_value": "secret"},
            {"target_table": "orders_view", "record_limit": 5,
             "filter_column": "status"},                            # unpaired
            {"target_table": "orders_view", "record_limit": 5,
             "filter_column": "status", "filter_value": "x' OR '1'='1"},
            {"record_limit": 5},
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(QueryValidationError):
                    validate_query_args(args)
                with self.assertRaises(QueryValidationError):
                    self.executor.execute(args)


class TestListing22AstSecurity(unittest.TestCase):
    def test_clean_code_passes(self):
        self.assertEqual(verify_python(
            "import math\nimport json\nx = math.sqrt(4)\n"), [])

    def test_blocked_imports_and_calls(self):
        code = "import os\nfrom subprocess import run\neval('1')\nopen('f')\n"
        kinds = {(v.kind, v.detail) for v in verify_python(code)}
        self.assertTrue(any("os" in d for _, d in kinds))
        self.assertTrue(any("subprocess" in d for _, d in kinds))
        self.assertTrue(any("eval" in d for _, d in kinds))
        self.assertTrue(any("open" in d for _, d in kinds))

    def test_attribute_escapes_blocked(self):
        for code in ("x = ''.__class__.__subclasses__()",
                     "import builtins\nbuiltins.eval('1')",
                     "y = obj.__dict__",
                     "import os\nos.system('id')"):
            with self.subTest(code=code):
                self.assertTrue(verify_python(code), code)

    def test_syntax_error_structured(self):
        violations = verify_python("def broken(:")
        self.assertEqual(violations[0].kind, "syntax_error")

    def test_safe_eval_math(self):
        self.assertEqual(safe_eval_math("2 + 3 * 4"), 14.0)
        self.assertEqual(safe_eval_math("(2 + 3) ** 2 / 5"), 5.0)
        self.assertAlmostEqual(safe_eval_math("sqrt(2) * pi"),
                               4.442882938158366)
        self.assertEqual(safe_eval_math("price * qty",
                                        {"price": 2.5, "qty": 4}), 10.0)
        self.assertEqual(safe_eval_math("-7 // 2"), -4.0)
        self.assertEqual(safe_eval_math("max(1, 9, 3)"), 9.0)

    def test_safe_eval_rejections(self):
        for expr in ("eval('1')", "__import__('os')", "open('f')",
                     "x.__class__", "'string'", "[1,2][0]", "unknown_var + 1"):
            with self.subTest(expr=expr):
                with self.assertRaises((UnsafeCodeError, NameError)):
                    safe_eval_math(expr)
        with self.assertRaises(ValueError):
            safe_eval_math("10 ** 100000")


class TestListing23Policy(unittest.TestCase):
    GOOD = {"imports": ["math", "json"], "shell_binary": "ls",
            "file_path": "/workspace/ephemeral/out.txt"}

    def test_rego_file_shipped(self):
        rego = load_rego_policy()
        self.assertIn("default allow := false", rego)
        self.assertIn("package agent.guardrails", rego)

    def test_allow(self):
        decision = evaluate(self.GOOD)
        self.assertTrue(decision.allow)
        self.assertEqual(decision.reasons, ())
        require_allowed(self.GOOD)  # no raise

    def test_deny_matrix(self):
        cases = [
            ({**self.GOOD, "imports": ["os"]}, "import not allowlisted: os"),
            ({**self.GOOD, "shell_binary": "curl"}, "shell binary blocked"),
            ({**self.GOOD, "shell_binary": "/usr/bin/curl"},
             "shell binary blocked"),
            ({**self.GOOD, "file_path": "/etc/passwd"}, "outside ephemeral"),
            ({**self.GOOD, "file_path": "/workspace/ephemeral/../etc/passwd"},
             "outside ephemeral"),
            ({}, "file_path is required"),          # default deny, fail closed
            ("not-a-dict", "must be an object"),
        ]
        for payload, fragment in cases:
            with self.subTest(fragment=fragment):
                decision = evaluate(payload)
                self.assertFalse(decision.allow)
                self.assertTrue(any(fragment in r for r in decision.reasons),
                                decision.reasons)
        with self.assertRaises(PermissionError):
            require_allowed({**self.GOOD, "shell_binary": "ssh"})


class TestListing24StateMachine(TempDirTest):
    def test_compact_validator(self):
        validate_transition("unauthenticated", "identify_customer")
        with self.assertRaises(StateViolation):
            validate_transition("unauthenticated", "execute_refund")

    def test_happy_path_and_audit(self):
        audit = AuditLog(str(self.dir / "audit.db"))
        session = AgentSession("s1", audit=audit)
        session.perform("identify_customer", tool=lambda: {"customer": "A1"})
        self.assertEqual(session.state, "authenticated")
        session.perform("check_balance",
                        tool=lambda: {"invoice_total_cents": 5000})
        self.assertEqual(session.state, "verified_for_refund")
        paid = []
        session.perform("execute_refund",
                        tool=lambda amount_cents: paid.append(amount_cents),
                        amount_cents=4999)
        self.assertEqual(paid, [4999])
        self.assertEqual(session.state, "closed")

    def test_rejected_attempt_never_runs_tool_and_is_audited(self):
        audit = AuditLog(str(self.dir / "audit.db"))
        session = AgentSession("s2", audit=audit)
        ran = []
        with self.assertRaises(StateViolation):
            session.perform("execute_refund",
                            tool=lambda **kw: ran.append(kw),
                            amount_cents=100)
        self.assertEqual(ran, [])
        self.assertEqual(session.state, "unauthenticated")
        rejected = audit.rejected("s2")  # read back from SQLite
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].action, "execute_refund")

    def test_refund_invariant_precondition(self):
        session = AgentSession("s3")
        session.perform("identify_customer")
        session.perform("check_balance",
                        tool=lambda: {"invoice_total_cents": 1000})
        with self.assertRaises(StateViolation):
            session.perform("execute_refund", amount_cents=1001)
        self.assertEqual(session.state, "verified_for_refund")


class TestListing25Bubblewrap(TempDirTest):
    def setUp(self):
        super().setUp()
        self.workspace = self.dir / "ephemeral"
        self.workspace.mkdir()
        self.script = self.workspace / "tool_script.py"
        self.script.write_text("print('sandbox-ok')\n")

    def test_argv_shape(self):
        argv = build_bwrap_argv(SandboxSpec(self.workspace, self.script))
        joined = " ".join(argv)
        for fragment in ("--ro-bind /usr /usr", "--tmpfs /tmp",
                         "--unshare-all", "--cap-drop ALL",
                         "--die-with-parent",
                         f"--bind {self.workspace.resolve()} /workspace",
                         "/workspace/tool_script.py"):
            self.assertIn(fragment, joined)
        self.assertNotIn("--seccomp", argv)  # only when caller supplies fd

    def test_seccomp_fd_included_when_supplied(self):
        r, w = os.pipe()
        try:
            argv = build_bwrap_argv(SandboxSpec(
                self.workspace, self.script, seccomp_fd=r))
            self.assertIn("--seccomp", argv)
            self.assertIn(str(r), argv)
        finally:
            os.close(r)
            os.close(w)

    def test_validation_refusals(self):
        outside = self.dir / "outside.py"
        outside.write_text("print(1)\n")
        with self.assertRaises(SandboxConfigError):
            build_bwrap_argv(SandboxSpec(self.workspace, outside))
        with self.assertRaises(SandboxConfigError):
            build_bwrap_argv(SandboxSpec(
                self.workspace, self.script,
                extra_ro_binds=(("/", "/host"),)))
        with self.assertRaises(SandboxConfigError):
            build_bwrap_argv(SandboxSpec(
                self.workspace, self.script,
                extra_ro_binds=(("/home", "/home"),)))
        with self.assertRaises(SandboxConfigError):
            build_bwrap_argv(SandboxSpec(self.workspace,
                                         self.workspace / "missing.py"))

    def test_runner(self):
        if shutil.which("bwrap") is None:
            with self.assertRaises(BubblewrapUnavailable):
                run_sandboxed(SandboxSpec(self.workspace, self.script))
        else:
            result = run_sandboxed(SandboxSpec(
                self.workspace, self.script,
                interpreter=sys.executable))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("sandbox-ok", result.stdout)


class TestListing26Landlock(TempDirTest):
    def test_planner(self):
        ro = self.dir / "ro"
        rw = self.dir / "rw"
        ro.mkdir()
        rw.mkdir()
        plan = plan_ruleset([ro], [rw])
        self.assertEqual(plan.handled_access_fs, READ_ONLY | READ_WRITE)
        self.assertEqual(len(plan.rules), 2)
        self.assertTrue(any("ro" in line for line in plan.describe()))

    def test_planner_rejections(self):
        with self.assertRaises(PlanError):
            plan_ruleset([], [])
        with self.assertRaises(PlanError):
            plan_ruleset(["relative/path"], [])
        with self.assertRaises(PlanError):
            plan_ruleset([self.dir / "missing"], [])
        with self.assertRaises(PlanError):  # duplicate
            plan_ruleset([self.dir], [self.dir])
        sub = self.dir / "sub"
        sub.mkdir()
        with self.assertRaises(PlanError):  # rw parent swallows ro child
            plan_ruleset([sub], [self.dir])

    def test_abi_query_or_unavailable(self):
        try:
            version = landlock_abi_version()
        except LandlockUnavailable as exc:
            self.assertIn("errno", str(exc))  # graceful, detailed
        else:
            self.assertGreaterEqual(version, 1)

    def test_restriction_in_child_process(self):
        """Restrict a child (never this process) and prove the boundary."""
        try:
            landlock_abi_version()
        except LandlockUnavailable:
            self.skipTest("Landlock unavailable on this kernel")
        allowed = self.dir / "allowed"
        allowed.mkdir()
        (allowed / "ok.txt").write_text("inside")
        secret = self.dir / "secret.txt"
        secret.write_text("outside")
        child = (
            "import sys\n"
            "from agentic_enterprise.ch02.listing_2_6_landlock import"
            " plan_ruleset, apply_plan\n"
            f"apply_plan(plan_ruleset([], [{str(allowed)!r}]))\n"
            f"print(open({str(allowed / 'ok.txt')!r}).read())\n"
            "try:\n"
            f"    open({str(secret)!r}).read()\n"
            "    print('LEAKED')\n"
            "except PermissionError:\n"
            "    print('blocked')\n")
        env = {**os.environ,
               "PYTHONPATH": os.pathsep.join(
                   [p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")])}
        result = subprocess.run([sys.executable, "-c", child],
                                capture_output=True, text=True, env=env,
                                timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("inside", result.stdout)
        self.assertIn("blocked", result.stdout)
        self.assertNotIn("LEAKED", result.stdout)


if __name__ == "__main__":
    unittest.main()
