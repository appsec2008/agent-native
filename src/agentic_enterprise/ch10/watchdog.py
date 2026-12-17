"""Listing 10.4 -- Hardware watchdog heartbeat supervisor.

Edge software toggles a heartbeat to an independent watchdog (in the
chapter's worked design every 20 ms; two missed pulses, a 40 ms
window, de-energise safety relays).  This supervisor is the software
side of that contract: before each pulse it validates the candidate
output -- absolute range, rate of change, freshness of the underlying
data, monotonic sequence number, and a CRC32 checksum over the
candidate -- and it *stops pulsing* the moment validation fails or the
loop misses its time budget.  Silence is the safe signal: the watchdog
hardware, not this code, opens the relays and returns the PLC to
conservative local control.

Pulses and trip events are recorded in SQLite and can also be mirrored
to a file sink or a UDP sink (a stand-in for a GPIO toggle / watchdog
microcontroller link).  The clock is injectable for deterministic
tests; a thread-based real-time mode drives pulses from a provider
callable.  Recovery is deliberate: after a trip the supervisor stays
silent until ``recover()`` sees a configurable number of consecutive
valid candidates, so a flapping model cannot re-energise the plant.
"""
from __future__ import annotations

import socket
import sqlite3
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path


def candidate_checksum(value: float, sequence: int, data_ts: float) -> int:
    """CRC32 over the canonical byte form of a candidate."""
    return zlib.crc32(struct.pack(">dqd", value, sequence, data_ts)) & 0xFFFFFFFF


@dataclass(frozen=True)
class Candidate:
    value: float
    sequence: int
    data_ts: float      # when the input data behind this value was sampled
    checksum: int

    @classmethod
    def make(cls, value: float, sequence: int, data_ts: float) -> "Candidate":
        return cls(value, sequence, data_ts,
                   candidate_checksum(value, sequence, data_ts))

    def checksum_ok(self) -> bool:
        return self.checksum == candidate_checksum(self.value, self.sequence,
                                                   self.data_ts)


@dataclass(frozen=True)
class WatchdogConfig:
    low: float
    high: float
    max_rate_per_second: float
    pulse_interval: float = 0.020     # 20 ms, per the worked design
    missed_pulse_budget: int = 2      # trip after 2 missed pulses (40 ms)
    max_data_age: float = 0.100       # candidate data older than this is stale
    recovery_valid_needed: int = 3    # consecutive valid candidates to recover

    @property
    def time_budget(self) -> float:
        return self.pulse_interval * self.missed_pulse_budget


@dataclass(frozen=True)
class PulseResult:
    pulsed: bool
    state: str          # "running" | "tripped" | "recovering"
    reason: str
    sequence: int


# ----------------------------------------------------------------------
# Sinks: where a heartbeat pulse physically goes
# ----------------------------------------------------------------------
class SqliteSink:
    """Records every pulse and trip event (the audit trail)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        conn.executescript(
            """CREATE TABLE IF NOT EXISTS heartbeats (
                   id INTEGER PRIMARY KEY, ts REAL NOT NULL,
                   sequence INTEGER NOT NULL, value REAL NOT NULL);
               CREATE TABLE IF NOT EXISTS watchdog_events (
                   id INTEGER PRIMARY KEY, ts REAL NOT NULL,
                   event TEXT NOT NULL, reason TEXT NOT NULL);""")
        conn.commit()
        self._lock = threading.Lock()

    def pulse(self, ts: float, candidate: Candidate) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO heartbeats(ts, sequence, value) VALUES (?,?,?)",
                (ts, candidate.sequence, candidate.value))
            self.conn.commit()

    def event(self, ts: float, event: str, reason: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO watchdog_events(ts, event, reason) VALUES (?,?,?)",
                (ts, event, reason))
            self.conn.commit()


class FileSink:
    """Appends one line per pulse -- e.g. a file a watchdog daemon tails,
    or a /dev/watchdog-style device node in deployment."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def pulse(self, ts: float, candidate: Candidate) -> None:
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"{ts:.6f} seq={candidate.sequence} value={candidate.value}\n")

    def event(self, ts: float, event: str, reason: str) -> None:
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"{ts:.6f} EVENT {event}: {reason}\n")


class UdpSink:
    """Sends each pulse as a UDP datagram to the watchdog controller."""

    def __init__(self, host: str, port: int, sock=None) -> None:
        self.addr = (host, port)
        # sock is injectable for tests / restricted sandboxes that
        # forbid UDP; production use gets a real UDP socket.
        self._sock = sock if sock is not None else socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM)

    def pulse(self, ts: float, candidate: Candidate) -> None:
        payload = struct.pack(">dqdI", ts, candidate.sequence,
                              candidate.value, candidate.checksum)
        self._sock.sendto(payload, self.addr)

    def event(self, ts: float, event: str, reason: str) -> None:
        # Trips are signalled by silence, not by a datagram; nothing to send.
        return None

    def close(self) -> None:
        self._sock.close()


# ----------------------------------------------------------------------
# Supervisor
# ----------------------------------------------------------------------
class HeartbeatSupervisor:
    def __init__(self, config: WatchdogConfig, sinks: list,
                 clock=time.monotonic) -> None:
        if not sinks:
            raise ValueError("at least one sink is required")
        self.config, self.sinks, self.clock = config, sinks, clock
        self.state = "running"
        self.pulses_sent = 0
        self.trips = 0
        self._last_pulse_ts: float | None = None
        self._last_value: float | None = None
        self._last_value_ts: float | None = None
        self._last_sequence: int | None = None
        self._recovery_streak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- validation ------------------------------------------------------
    def validate(self, candidate: Candidate, now: float) -> str | None:
        """Return a failure reason, or None if the candidate is sound."""
        cfg = self.config
        if not candidate.checksum_ok():
            return "checksum mismatch (corrupted candidate)"
        if candidate.value != candidate.value or abs(candidate.value) == float("inf"):
            return "candidate is NaN or infinite"
        if not cfg.low <= candidate.value <= cfg.high:
            return (f"value {candidate.value} outside "
                    f"[{cfg.low}, {cfg.high}]")
        age = now - candidate.data_ts
        if age > cfg.max_data_age:
            return f"stale data: age {age:.3f}s exceeds {cfg.max_data_age:.3f}s"
        if age < -cfg.max_data_age:
            return f"data timestamp {age:.3f}s in the future"
        if self._last_sequence is not None and candidate.sequence <= self._last_sequence:
            return (f"sequence {candidate.sequence} not after "
                    f"{self._last_sequence} (replay or stall)")
        if self._last_value is not None and self._last_value_ts is not None:
            dt = now - self._last_value_ts
            if dt > 0:
                rate = abs(candidate.value - self._last_value) / dt
                if rate > cfg.max_rate_per_second:
                    return (f"rate of change {rate:.3f}/s exceeds "
                            f"{cfg.max_rate_per_second}/s")
        return None

    def _emit_event(self, ts: float, event: str, reason: str) -> None:
        for sink in self.sinks:
            sink.event(ts, event, reason)

    def _trip(self, now: float, reason: str) -> None:
        if self.state != "tripped":
            self.state = "tripped"
            self.trips += 1
            self._recovery_streak = 0
            self._emit_event(now, "trip", reason)

    # -- core pulse path ---------------------------------------------------
    def pulse(self, candidate: Candidate, now: float | None = None) -> PulseResult:
        """Validate, then pulse.  Any failure stops pulses (trip)."""
        ts = self.clock() if now is None else now
        if self.state == "tripped":
            return PulseResult(False, self.state,
                               "tripped: pulses stopped until recover()",
                               candidate.sequence)
        # Missed time budget: even a valid candidate arrives too late --
        # the watchdog hardware has already (correctly) given up on us.
        if (self._last_pulse_ts is not None
                and ts - self._last_pulse_ts > self.config.time_budget):
            reason = (f"missed time budget: {ts - self._last_pulse_ts:.3f}s "
                      f"since last pulse exceeds {self.config.time_budget:.3f}s")
            self._trip(ts, reason)
            return PulseResult(False, self.state, reason, candidate.sequence)
        failure = self.validate(candidate, ts)
        if failure is not None:
            self._trip(ts, failure)
            return PulseResult(False, self.state, failure, candidate.sequence)
        for sink in self.sinks:
            sink.pulse(ts, candidate)
        self.pulses_sent += 1
        self._last_pulse_ts = ts
        self._last_value, self._last_value_ts = candidate.value, ts
        self._last_sequence = candidate.sequence
        return PulseResult(True, self.state, "ok", candidate.sequence)

    def check_deadline(self, now: float | None = None) -> bool:
        """Watchdog-side check: has the pulse stream gone silent too long?
        Returns True (and trips) if the budget is exceeded."""
        ts = self.clock() if now is None else now
        if (self.state == "running" and self._last_pulse_ts is not None
                and ts - self._last_pulse_ts > self.config.time_budget):
            self._trip(ts, f"no pulse for {ts - self._last_pulse_ts:.3f}s "
                           f"(budget {self.config.time_budget:.3f}s)")
            return True
        return self.state == "tripped"

    def recover(self, candidate: Candidate,
                now: float | None = None) -> PulseResult:
        """Feed shadow candidates after a trip; resume pulsing only after
        ``recovery_valid_needed`` consecutive valid ones.  The candidate
        that completes recovery is pulsed."""
        ts = self.clock() if now is None else now
        if self.state != "tripped":
            return self.pulse(candidate, now=ts)
        failure = self.validate(candidate, ts)
        if failure is not None:
            self._recovery_streak = 0
            self._emit_event(ts, "recovery_rejected", failure)
            return PulseResult(False, self.state, failure, candidate.sequence)
        self._recovery_streak += 1
        needed = self.config.recovery_valid_needed
        if self._recovery_streak < needed:
            # Track sequence/value so validation stays meaningful, but
            # do not pulse yet: silence continues until recovery completes.
            self._last_sequence = candidate.sequence
            self._last_value, self._last_value_ts = candidate.value, ts
            return PulseResult(False, "recovering",
                               f"valid {self._recovery_streak}/{needed}",
                               candidate.sequence)
        self.state = "running"
        self._recovery_streak = 0
        self._last_pulse_ts = None  # fresh budget from the recovery pulse
        self._emit_event(ts, "recovered", f"{needed} consecutive valid candidates")
        return self.pulse(candidate, now=ts)

    # -- real-time threaded mode ------------------------------------------
    def run_threaded(self, provider, interval: float | None = None) -> None:
        """Drive pulses from ``provider() -> Candidate`` on a thread.

        Stops pulsing (and exits) on the first validation failure or
        missed budget, exactly as the deterministic path does.
        """
        period = self.config.pulse_interval if interval is None else interval
        self._stop.clear()

        def loop() -> None:
            next_tick = self.clock()
            while not self._stop.is_set():
                result = self.pulse(provider())
                if not result.pulsed:
                    return
                next_tick += period
                delay = next_tick - self.clock()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_tick = self.clock()  # fell behind; budget check will judge

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="watchdog-supervisor")
        self._thread.start()

    def stop_threaded(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
