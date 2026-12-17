"""Listing 7.2 -- Merkle-tree audit trail over agent state frames.

Each agent step is recorded as a frame (prompt version, retrieved sources,
model settings, proposed tool call, tool result, approver).  Frames are
hashed, combined into a Merkle tree, and the root is signed at seal time.
An auditor can verify one disputed frame with a short sibling-hash proof
without receiving the full frame database, and any tampering with a
historical frame breaks verification against the signed root.

Substitution, documented: the root signature is HMAC-SHA256 with a local
key standing in for a key inside a hardware security module (HSM), and
SQLite triggers stand in for write-once storage.  The hash/proof logic --
the part an auditor checks -- is identical either way.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frame_bytes(frame: dict | bytes | str) -> bytes:
    if isinstance(frame, bytes):
        return frame
    if isinstance(frame, str):
        return frame.encode()
    return json.dumps(frame, sort_keys=True, separators=(",", ":")).encode()


def frame_hash(frame: dict | bytes | str) -> bytes:
    return hashlib.sha256(frame_bytes(frame)).digest()


def merkle_root(frames: list[bytes]) -> bytes:
    """Chapter listing core: pairwise hashing, odd leaf duplicated."""
    level = [hashlib.sha256(f).digest() for f in frames]
    if not level:
        return hashlib.sha256(b"").digest()
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest()
                 for i in range(0, len(level), 2)]
    return level[0]


def _root_from_leaves(leaves: list[bytes]) -> bytes:
    level = list(leaves)
    if not level:
        return hashlib.sha256(b"").digest()
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest()
                 for i in range(0, len(level), 2)]
    return level[0]


@dataclass
class ProofStep:
    sibling_hash: str      # hex
    position: str          # "left" or "right": where the sibling sits


def inclusion_proof(frames: list[bytes], index: int) -> list[ProofStep]:
    """Sibling path proving frames[index] is under the Merkle root."""
    if not 0 <= index < len(frames):
        raise IndexError(f"index {index} out of range for {len(frames)} frames")
    level = [hashlib.sha256(f).digest() for f in frames]
    proof: list[ProofStep] = []
    idx = index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        if idx % 2 == 0:
            proof.append(ProofStep(level[idx + 1].hex(), "right"))
        else:
            proof.append(ProofStep(level[idx - 1].hex(), "left"))
        level = [hashlib.sha256(level[i] + level[i + 1]).digest()
                 for i in range(0, len(level), 2)]
        idx //= 2
    return proof


def verify_proof(frame: bytes, proof: list[ProofStep], root: bytes) -> bool:
    node = hashlib.sha256(frame).digest()
    for step in proof:
        sibling = bytes.fromhex(step.sibling_hash)
        if step.position == "left":
            node = hashlib.sha256(sibling + node).digest()
        elif step.position == "right":
            node = hashlib.sha256(node + sibling).digest()
        else:
            return False
    return hmac.compare_digest(node, root)


@dataclass
class SignedRoot:
    root: str              # hex
    signature: str         # hex HMAC over root + frame count + timestamp
    frame_count: int
    sealed_at: str


def sign_root(root: bytes, key: bytes, frame_count: int,
              sealed_at: str | None = None) -> SignedRoot:
    sealed_at = sealed_at or _now()
    message = f"{root.hex()}|{frame_count}|{sealed_at}".encode()
    signature = hmac.new(key, message, hashlib.sha256).hexdigest()
    return SignedRoot(root.hex(), signature, frame_count, sealed_at)


def verify_signed_root(signed: SignedRoot, key: bytes) -> bool:
    message = f"{signed.root}|{signed.frame_count}|{signed.sealed_at}".encode()
    expected = hmac.new(key, message, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signed.signature)


class AuditStore:
    """Append-only frame store in SQLite with periodic signed seals."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS audit_frames (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame TEXT NOT NULL, leaf_hash TEXT NOT NULL,
                    recorded_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS audit_seals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, root TEXT NOT NULL,
                    signature TEXT NOT NULL, frame_count INTEGER NOT NULL,
                    sealed_at TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS audit_frames_no_update
                    BEFORE UPDATE ON audit_frames
                    BEGIN SELECT RAISE(ABORT, 'audit frames are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS audit_frames_no_delete
                    BEFORE DELETE ON audit_frames
                    BEGIN SELECT RAISE(ABORT, 'audit frames are append-only'); END;""")

    def append(self, frame: dict) -> int:
        """Append one state frame; returns its sequence number (1-based)."""
        raw = frame_bytes(frame)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit_frames(frame,leaf_hash,recorded_at)"
                " VALUES (?,?,?)",
                (raw.decode(), hashlib.sha256(raw).hexdigest(), _now()))
            return cur.lastrowid

    def frames(self) -> list[bytes]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT frame FROM audit_frames ORDER BY seq").fetchall()
        return [r["frame"].encode() for r in rows]

    def frame_count(self) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM audit_frames").fetchone()[0]

    def root(self) -> bytes:
        return merkle_root(self.frames())

    def seal(self, key: bytes) -> SignedRoot:
        frames = self.frames()
        signed = sign_root(merkle_root(frames), key, len(frames))
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO audit_seals(root,signature,frame_count,sealed_at)"
                " VALUES (?,?,?,?)",
                (signed.root, signed.signature, signed.frame_count,
                 signed.sealed_at))
        return signed

    def latest_seal(self) -> SignedRoot | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM audit_seals ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        return SignedRoot(row["root"], row["signature"], row["frame_count"],
                          row["sealed_at"])

    def prove(self, seq: int) -> tuple[bytes, list[ProofStep], bytes]:
        """Return (frame bytes, inclusion proof, root) for one frame."""
        frames = self.frames()
        if not 1 <= seq <= len(frames):
            raise IndexError(f"seq {seq} out of range")
        return frames[seq - 1], inclusion_proof(frames, seq - 1), \
            merkle_root(frames)

    def verify(self, key: bytes) -> dict:
        """Recompute everything and compare with the latest signed seal.

        Detects: a tampered frame (root mismatch), a forged seal
        (signature mismatch), and frames appended after sealing.
        """
        seal = self.latest_seal()
        frames = self.frames()
        current_root = merkle_root(frames).hex()
        # Leaf hashes stored at append time must still match frame bytes.
        with self._lock:
            rows = self._conn.execute(
                "SELECT frame, leaf_hash FROM audit_frames ORDER BY seq").fetchall()
        leaves_ok = all(
            hashlib.sha256(r["frame"].encode()).hexdigest() == r["leaf_hash"]
            for r in rows)
        if seal is None:
            return {"sealed": False, "ok": False, "root": current_root,
                    "frame_count": len(frames), "leaves_ok": leaves_ok,
                    "reason": "no seal recorded"}
        signature_ok = verify_signed_root(seal, key)
        root_ok = hmac.compare_digest(current_root, seal.root)
        count_ok = len(frames) == seal.frame_count
        ok = signature_ok and root_ok and count_ok and leaves_ok
        reason = "verified against signed root" if ok else "; ".join(
            part for part, good in [
                ("seal signature invalid", signature_ok),
                ("root mismatch: frames changed since sealing", root_ok),
                ("frame count changed since sealing", count_ok),
                ("stored leaf hash does not match frame bytes", leaves_ok),
            ] if not good)
        return {"sealed": True, "ok": ok, "root": current_root,
                "sealed_root": seal.root, "frame_count": len(frames),
                "leaves_ok": leaves_ok, "reason": reason}

    def close(self) -> None:
        self._conn.close()
