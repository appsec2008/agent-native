"""Listing 2.3 (Chapter 2): Rego default-deny policy + Python engine.

Chapter intent: policy engines let security teams change rules without
redeploying agent code; Open Policy Agent (OPA) evaluates declarative
Rego against metadata inspectors extract from syntax trees. The real
Rego policy ships beside this module as ``policy.rego``.

Substitution note: OPA is not a dependency of this repository, so this
module implements *identical semantics* in Python -- default deny,
import allowlist, blocked shell binaries, ephemeral-workspace path
prefix -- and returns the same decision plus human-readable reasons.
Swap ``evaluate`` for an OPA HTTP/SDK call in production; the input and
decision shapes stay the same.
"""
from __future__ import annotations

import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_IMPORTS = frozenset({"math", "statistics", "datetime", "json"})
BLOCKED_BINARIES = frozenset({"curl", "wget", "nc", "ssh", "scp"})
EPHEMERAL_PREFIX = "/workspace/ephemeral/"

REGO_POLICY_PATH = Path(__file__).with_name("policy.rego")


def load_rego_policy() -> str:
    """Return the shipped Rego source (for OPA deployments and review)."""
    return REGO_POLICY_PATH.read_text(encoding="utf-8")


@dataclass(frozen=True)
class PolicyDecision:
    allow: bool
    reasons: tuple[str, ...]  # empty when allowed; one per failed rule

    def __bool__(self) -> bool:
        return self.allow


def evaluate(tool_call: dict[str, Any]) -> PolicyDecision:
    """Evaluate one tool call exactly as policy.rego does. Default: deny.

    Input: {"imports": [...], "shell_binary": str, "file_path": str}.
    Missing/malformed fields fail closed with an explicit reason.
    """
    if not isinstance(tool_call, dict):
        return PolicyDecision(False, ("tool call metadata must be an object",))
    reasons: list[str] = []

    imports = tool_call.get("imports", [])
    if not isinstance(imports, list) or not all(
            isinstance(i, str) for i in imports):
        reasons.append("imports must be a list of module names")
    else:
        for imp in imports:
            if imp.split(".")[0] not in ALLOWED_IMPORTS:
                reasons.append(f"import not allowlisted: {imp}")

    binary = tool_call.get("shell_binary")
    if binary is not None:
        if not isinstance(binary, str) or not binary:
            reasons.append("shell_binary must be a non-empty string")
        elif posixpath.basename(binary) in BLOCKED_BINARIES:
            # basename check: /usr/bin/curl is still curl (hardening the
            # Rego rule, which compares the raw string, in the same spirit)
            reasons.append(f"shell binary blocked: {binary}")

    file_path = tool_call.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        reasons.append("file_path is required")
    else:
        normalised = posixpath.normpath(file_path)
        if not (normalised + "/").startswith(EPHEMERAL_PREFIX):
            # normpath defeats /workspace/ephemeral/../etc/passwd
            reasons.append(
                f"file path outside ephemeral workspace: {file_path}")

    return PolicyDecision(allow=not reasons, reasons=tuple(reasons))


def require_allowed(tool_call: dict[str, Any]) -> None:
    """Raise PermissionError unless the policy allows the call."""
    decision = evaluate(tool_call)
    if not decision.allow:
        raise PermissionError("policy denied tool call: "
                              + "; ".join(decision.reasons))
