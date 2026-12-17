"""Listing 2.5 (Chapter 2): Bubblewrap command builder + runner.

Chapter intent (Layer 4, OS sandbox): Bubblewrap gives unprivileged
sandboxing without a daemon or setuid binary. Operators mount system
directories read-only, mount a tmpfs for scratch, bind only the
ephemeral workspace, unshare every namespace, drop all capabilities,
die with the parent, and apply a seccomp filter.

The builder validates the script path inside the workspace and refuses
dangerous mounts before constructing argv. Seccomp: bwrap reads a BPF
program from a file descriptor (``--seccomp FD``); generating that BPF
needs libseccomp, which is out of scope for a stdlib-only listing, so
the builder accepts a caller-supplied ``seccomp_fd`` and documents that
the caller owns creating/passing the fd (``pass_fds`` in the runner).
The runner executes via subprocess when bwrap exists and raises a clear
``BubblewrapUnavailable`` otherwise -- tests never require bwrap.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# System directories mounted read-only when present on the host.
SYSTEM_RO_DIRS = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc")
# Mount sources that would hand the sandbox the host; always refused.
FORBIDDEN_MOUNT_SOURCES = frozenset({
    "/", "/home", "/root", "/etc/shadow", "/proc", "/sys", "/dev",
    "/var/run/docker.sock", "/run/docker.sock",
})


class BubblewrapUnavailable(RuntimeError):
    """bwrap binary not found on this host."""


class SandboxConfigError(ValueError):
    """Unsafe or invalid sandbox configuration, refused before exec."""


@dataclass(frozen=True)
class SandboxSpec:
    workspace: Path                 # host dir bound to /workspace
    script: Path                    # script inside workspace
    interpreter: str = "/usr/bin/python3"
    extra_ro_binds: tuple[tuple[str, str], ...] = ()
    seccomp_fd: int | None = None   # caller-owned BPF fd, see module doc
    timeout_seconds: float = 30.0


def _validate_spec(spec: SandboxSpec) -> tuple[Path, Path]:
    workspace = spec.workspace.resolve()
    if not workspace.is_dir():
        raise SandboxConfigError(f"workspace is not a directory: {workspace}")
    if str(workspace) in FORBIDDEN_MOUNT_SOURCES:
        raise SandboxConfigError(f"refusing to bind {workspace} as workspace")
    script = spec.script.resolve()
    if not script.is_file():
        raise SandboxConfigError(f"script not found: {script}")
    if workspace not in script.parents:
        raise SandboxConfigError(
            f"script {script} is outside workspace {workspace}")
    if not spec.interpreter.startswith("/"):
        raise SandboxConfigError("interpreter must be an absolute path")
    for source, _dest in spec.extra_ro_binds:
        resolved = str(Path(source).resolve())
        if resolved in FORBIDDEN_MOUNT_SOURCES or source in FORBIDDEN_MOUNT_SOURCES:
            raise SandboxConfigError(f"refusing dangerous mount source: {source}")
        if not Path(source).exists():
            raise SandboxConfigError(f"mount source does not exist: {source}")
    if spec.seccomp_fd is not None and spec.seccomp_fd < 0:
        raise SandboxConfigError("seccomp_fd must be a valid file descriptor")
    if spec.timeout_seconds <= 0:
        raise SandboxConfigError("timeout_seconds must be positive")
    return workspace, script


def build_bwrap_argv(spec: SandboxSpec,
                     system_ro_dirs: tuple[str, ...] = SYSTEM_RO_DIRS) -> list[str]:
    """Build the real bwrap argv for the chapter's production-shaped command."""
    workspace, script = _validate_spec(spec)
    argv = ["bwrap"]
    for directory in system_ro_dirs:
        if Path(directory).exists():
            argv += ["--ro-bind", directory, directory]
    argv += ["--tmpfs", "/tmp",
             "--bind", str(workspace), "/workspace",
             "--chdir", "/workspace"]
    for source, dest in spec.extra_ro_binds:
        argv += ["--ro-bind", source, dest]
    argv += ["--unshare-all",        # mount/pid/net/ipc/uts/user/cgroup
             "--cap-drop", "ALL",
             "--die-with-parent",
             "--new-session"]
    if spec.seccomp_fd is not None:
        argv += ["--seccomp", str(spec.seccomp_fd)]
    argv += ["--", spec.interpreter,
             "/workspace/" + script.relative_to(workspace).as_posix()]
    return argv


def run_sandboxed(spec: SandboxSpec) -> subprocess.CompletedProcess[str]:
    """Execute the script inside Bubblewrap, or raise if bwrap is absent."""
    if shutil.which("bwrap") is None:
        raise BubblewrapUnavailable(
            "bwrap (Bubblewrap) is not installed on this host; install the "
            "'bubblewrap' package or run on a Linux host that provides it")
    argv = build_bwrap_argv(spec)
    pass_fds = (spec.seccomp_fd,) if spec.seccomp_fd is not None else ()
    return subprocess.run(argv, capture_output=True, text=True,
                          timeout=spec.timeout_seconds, pass_fds=pass_fds,
                          check=False)
