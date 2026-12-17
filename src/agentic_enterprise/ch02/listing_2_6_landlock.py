"""Listing 2.6 (Chapter 2): Landlock self-restriction via ctypes.

Chapter intent (Layer 4, OS sandbox): Landlock lets a running process
restrict its own filesystem rights without administrator privileges.
Developers create a ruleset handling filesystem read/write access, add
path-beneath rules (read-only system paths, read-write only inside the
ephemeral workspace), set PR_SET_NO_NEW_PRIVS, and invoke
landlock_restrict_self; rules become immutable and children inherit
them. Production teams usually call a maintained Landlock library
instead of hand-rolling structures -- this listing shows the real
syscall sequence those libraries wrap.

Two layers: a pure-Python *planner* (validates paths and access masks,
fully testable anywhere) and the ctypes *applier*. On non-Linux hosts
or kernels without Landlock, the applier raises ``LandlockUnavailable``
with errno detail. WARNING: restriction is irreversible for the calling
process -- call ``apply_plan`` in a child process about to run
untrusted code, never in a long-lived parent.
"""
from __future__ import annotations

import ctypes
import errno
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

# landlock_create_ruleset flags
LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

# Filesystem access rights (linux/landlock.h), by ABI version introduced.
ACCESS_FS = {
    "execute": 1 << 0, "write_file": 1 << 1, "read_file": 1 << 2,
    "read_dir": 1 << 3, "remove_dir": 1 << 4, "remove_file": 1 << 5,
    "make_char": 1 << 6, "make_dir": 1 << 7, "make_reg": 1 << 8,
    "make_sock": 1 << 9, "make_fifo": 1 << 10, "make_block": 1 << 11,
    "make_sym": 1 << 12,            # ABI v1
    "refer": 1 << 13,               # ABI v2
    "truncate": 1 << 14,            # ABI v3
    "ioctl_dev": 1 << 15,           # ABI v5
}
_ABI1_MASK = (1 << 13) - 1
READ_ONLY = ACCESS_FS["execute"] | ACCESS_FS["read_file"] | ACCESS_FS["read_dir"]
READ_WRITE = _ABI1_MASK  # every ABI-v1 right; safe on any Landlock kernel


class LandlockUnavailable(RuntimeError):
    """Landlock cannot be used here; message carries the errno detail."""


class PlanError(ValueError):
    """Invalid ruleset plan, caught before any syscall."""


@dataclass(frozen=True)
class PathRule:
    path: Path
    access_mask: int
    read_only: bool


@dataclass(frozen=True)
class RulesetPlan:
    handled_access_fs: int
    rules: tuple[PathRule, ...]

    def describe(self) -> list[str]:
        lines = [f"handled_access_fs=0x{self.handled_access_fs:04x}"]
        for rule in self.rules:
            kind = "ro" if rule.read_only else "rw"
            lines.append(f"{kind} 0x{rule.access_mask:04x} {rule.path}")
        return lines


def plan_ruleset(read_only_dirs: list[str | Path],
                 read_write_dirs: list[str | Path]) -> RulesetPlan:
    """Validate and build a ruleset plan. Pure Python; no syscalls.

    Every path must exist and be absolute (Landlock rules attach to an
    opened directory fd). A read-write rule may not swallow a read-only
    rule's tree, and duplicates are rejected -- ambiguous plans fail
    here, not inside the kernel.
    """
    if not read_write_dirs and not read_only_dirs:
        raise PlanError("at least one path rule is required")
    rules: list[PathRule] = []
    seen: set[Path] = set()
    for dirs, mask, ro in ((read_only_dirs, READ_ONLY, True),
                           (read_write_dirs, READ_WRITE, False)):
        for entry in dirs:
            path = Path(entry)
            if not path.is_absolute():
                raise PlanError(f"path must be absolute: {entry}")
            resolved = path.resolve()
            if not resolved.exists():
                raise PlanError(f"path does not exist: {entry}")
            if resolved in seen:
                raise PlanError(f"duplicate rule for {resolved}")
            seen.add(resolved)
            rules.append(PathRule(resolved, mask, ro))
    for rw in (r for r in rules if not r.read_only):
        for ro in (r for r in rules if r.read_only):
            if ro.path == rw.path or rw.path in ro.path.parents:
                raise PlanError(
                    f"read-write rule {rw.path} would override "
                    f"read-only rule {ro.path}")
    handled = 0
    for rule in rules:
        handled |= rule.access_mask
    return RulesetPlan(handled_access_fs=handled, rules=tuple(rules))


# --- ctypes applier ---------------------------------------------------------

# Generic syscall numbers (x86_64 and aarch64 agree for Landlock).
_SYS_CREATE_RULESET = 444
_SYS_ADD_RULE = 445
_SYS_RESTRICT_SELF = 446


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64),
                ("handled_access_net", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64),
                ("parent_fd", ctypes.c_int32)]


def _libc() -> ctypes.CDLL:
    if sys.platform != "linux":
        raise LandlockUnavailable(
            f"Landlock requires Linux, running on {sys.platform}")
    return ctypes.CDLL(None, use_errno=True)


def _syscall(number: int, *args: int) -> int:
    libc = _libc()
    libc.syscall.restype = ctypes.c_long
    # Wrap every argument as c_long: ctypes would otherwise truncate
    # 64-bit pointers (struct addresses) to 32-bit ints -> EFAULT.
    result = libc.syscall(ctypes.c_long(number),
                          *(ctypes.c_long(a) for a in args))
    if result == -1:
        err = ctypes.get_errno()
        raise LandlockUnavailable(
            f"syscall {number} failed: errno {err} ({errno.errorcode.get(err, '?')}: "
            f"{os.strerror(err)}) on kernel {platform.release()}")
    return int(result)


def landlock_abi_version() -> int:
    """Query the kernel Landlock ABI version (create_ruleset + VERSION)."""
    return _syscall(_SYS_CREATE_RULESET, 0, 0, LANDLOCK_CREATE_RULESET_VERSION)


def apply_plan(plan: RulesetPlan) -> int:
    """Create the ruleset, add path rules, and restrict this process.

    Irreversible. Returns the ABI version used. Raises
    LandlockUnavailable (with errno) when the kernel lacks Landlock.
    """
    abi = landlock_abi_version()
    # Only handle rights the kernel ABI knows: v1 mask always; refer (v2)
    # and truncate (v3) only when supported, else create_ruleset EINVALs.
    handled = plan.handled_access_fs & _ABI1_MASK
    if abi >= 2:
        handled |= plan.handled_access_fs & ACCESS_FS["refer"]
    if abi >= 3:
        handled |= plan.handled_access_fs & ACCESS_FS["truncate"]
    attr = _RulesetAttr(handled_access_fs=handled, handled_access_net=0)
    # ABI v1-3 kernels know only handled_access_fs (8 bytes); v4+ adds net.
    attr_size = ctypes.sizeof(attr) if abi >= 4 else 8
    ruleset_fd = _syscall(_SYS_CREATE_RULESET,
                          ctypes.addressof(attr), attr_size, 0)
    try:
        for rule in plan.rules:
            dir_fd = os.open(rule.path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule_attr = _PathBeneathAttr(
                    allowed_access=rule.access_mask & handled,
                    parent_fd=dir_fd)
                _syscall(_SYS_ADD_RULE, ruleset_fd, LANDLOCK_RULE_PATH_BENEATH,
                         ctypes.addressof(rule_attr), 0)
            finally:
                os.close(dir_fd)
        libc = _libc()
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise LandlockUnavailable(
                f"prctl(PR_SET_NO_NEW_PRIVS) failed: errno {err} "
                f"({os.strerror(err)})")
        _syscall(_SYS_RESTRICT_SELF, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)
    return abi
