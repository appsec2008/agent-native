"""Listing 2.2 (Chapter 2): AST security visitor + safe arithmetic evaluator.

Chapter intent (Layer 3, code inspection): parsers see structure that
string matching misses. The visitor allowlists imports, blocks dynamic
evaluation and reflection helpers (by bare name AND by attribute access,
so ``builtins.eval`` and ``x.__class__`` are caught), blocks dunder and
dangerous attribute access, and reports structured violations before any
bytecode runs. ``safe_eval_math`` then actually evaluates an arithmetic
expression with its own AST walker after verification -- it never calls
``eval``.
"""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass

ALLOWED_MODULES = frozenset({"math", "statistics", "datetime", "json"})
BLOCKED_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "open", "input", "globals", "locals", "vars", "dir",
    "breakpoint", "memoryview", "help",
})
# Attribute names that reach dangerous machinery even on innocent objects.
BLOCKED_ATTRIBUTES = frozenset({
    "__class__", "__subclasses__", "__bases__", "__mro__", "__dict__",
    "__globals__", "__code__", "__closure__", "__builtins__",
    "__import__", "__loader__", "__spec__", "func_globals",
    "system", "popen", "eval", "exec", "compile", "open",
})


@dataclass(frozen=True)
class Violation:
    kind: str          # blocked_import | blocked_call | blocked_attribute | syntax_error
    detail: str
    lineno: int
    col_offset: int


class SecurityVisitor(ast.NodeVisitor):
    """Collects every violation instead of stopping at the first."""

    def __init__(self) -> None:
        self.violations: list[Violation] = []

    def _add(self, kind: str, detail: str, node: ast.AST) -> None:
        self.violations.append(Violation(
            kind, detail, getattr(node, "lineno", 0),
            getattr(node, "col_offset", 0)))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] not in ALLOWED_MODULES:
                self._add("blocked_import", f"import blocked: {alias.name}", node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
            self._add("blocked_import",
                      f"from-import blocked: {'.' * node.level}{node.module}", node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in BLOCKED_CALLS:
            self._add("blocked_call", f"call blocked: {func.id}", node)
        elif isinstance(func, ast.Attribute) and func.attr in BLOCKED_CALLS:
            self._add("blocked_call", f"call blocked: .{func.attr}()", node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BLOCKED_ATTRIBUTES or (
                node.attr.startswith("__") and node.attr.endswith("__")):
            self._add("blocked_attribute",
                      f"attribute blocked: .{node.attr}", node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in {"__builtins__", "__loader__", "__spec__"}:
            self._add("blocked_attribute", f"name blocked: {node.id}", node)
        self.generic_visit(node)


def verify_python(code: str) -> list[Violation]:
    """Return structured violations; an empty list means the code passes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [Violation("syntax_error", str(exc), exc.lineno or 0,
                          exc.offset or 0)]
    visitor = SecurityVisitor()
    visitor.visit(tree)
    return visitor.violations


class UnsafeCodeError(PermissionError):
    def __init__(self, violations: list[Violation]) -> None:
        super().__init__("; ".join(
            f"line {v.lineno}: {v.detail}" for v in violations))
        self.violations = violations


# --- safe_eval_math: a real evaluator over a verified AST ------------------

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
    "round": round, "floor": math.floor, "ceil": math.ceil,
    "log": math.log, "exp": math.exp, "sin": math.sin, "cos": math.cos,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_EXPONENT = 1000  # refuse 10**10**9-style resource exhaustion


def safe_eval_math(expression: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate an arithmetic expression without eval().

    Supports numbers, + - * / // % **, parentheses, the constants
    pi/e/tau, whitelisted math functions, and caller-supplied variables.
    Anything else (names, attributes, subscripts, strings) is rejected.
    """
    violations = verify_python(expression)
    if violations:
        raise UnsafeCodeError(violations)
    tree = ast.parse(expression, mode="eval")
    env = {**_CONSTANTS, **(variables or {})}
    for name, value in env.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"variable {name!r} must be numeric")
    return float(_eval_node(tree.body, env))


def _eval_node(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeCodeError([Violation(
                "blocked_call", f"non-numeric literal {node.value!r}",
                node.lineno, node.col_offset)])
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise NameError(f"unknown variable {node.id!r}")
        return float(env[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left, env), _eval_node(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"exponent magnitude exceeds {_MAX_EXPONENT}")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand, env)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _MATH_FUNCS and not node.keywords:
        args = [_eval_node(a, env) for a in node.args]
        return float(_MATH_FUNCS[node.func.id](*args))
    raise UnsafeCodeError([Violation(
        "blocked_call", f"expression element not allowed: {type(node).__name__}",
        getattr(node, "lineno", 0), getattr(node, "col_offset", 0))])
