"""Listing 10.1 -- Read-only Modbus TCP telemetry bridge.

A real Modbus TCP client implemented directly on sockets: MBAP header,
function code 3 (Read Holding Registers), incrementing transaction ids,
and Modbus exception-response decoding.  32-bit IEEE-754 floats are
decoded from register pairs in either word order.  Polling runs on a
background thread with exponential backoff after errors, and every
decoded value is emitted as a structured record into a SQLite
``telemetry`` table.

The bridge is strictly read-only by construction: the only function
code the client will ever put on the wire is 3.  Any attempt to issue a
write (or any other) function code raises :class:`PermissionError`
before a byte is sent, so a bridge failure can stop telemetry but can
never send a command to a controller.

A minimal Modbus TCP server is included so tests and the demo can run
end to end over localhost; it likewise only serves function code 3 and
answers everything else with an Illegal Function exception.
"""
from __future__ import annotations

import socket
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from enum import Enum

READ_HOLDING_REGISTERS = 0x03
WRITE_FUNCTION_CODES = frozenset({0x05, 0x06, 0x0F, 0x10, 0x16, 0x17})

EXCEPTION_NAMES = {
    0x01: "Illegal Function",
    0x02: "Illegal Data Address",
    0x03: "Illegal Data Value",
    0x04: "Server Device Failure",
    0x06: "Server Device Busy",
}


class ModbusError(Exception):
    """Protocol-level failure (framing, mismatch, short read)."""


class ModbusExceptionResponse(ModbusError):
    """The server returned a Modbus exception response."""

    def __init__(self, function_code: int, exception_code: int) -> None:
        self.function_code = function_code
        self.exception_code = exception_code
        name = EXCEPTION_NAMES.get(exception_code, "Unknown")
        super().__init__(
            f"Modbus exception {exception_code:#04x} ({name}) "
            f"for function code {function_code:#04x}"
        )


class WordOrder(Enum):
    """Order of the two 16-bit registers holding a 32-bit float."""

    BIG = "big"            # ABCD: high word first (most PLCs)
    LITTLE_WORD = "little_word"  # CDAB: low word first (word-swapped)


def float_to_registers(value: float, order: WordOrder = WordOrder.BIG) -> tuple[int, int]:
    """Encode a float32 as a register pair (used by the server/tests)."""
    hi, lo = struct.unpack(">HH", struct.pack(">f", value))
    return (hi, lo) if order is WordOrder.BIG else (lo, hi)


def registers_to_float(regs: tuple[int, int] | list[int],
                       order: WordOrder = WordOrder.BIG) -> float:
    """Decode a register pair back to the float32 it carries."""
    if len(regs) != 2:
        raise ValueError("a 32-bit float needs exactly two registers")
    first, second = regs
    hi, lo = (first, second) if order is WordOrder.BIG else (second, first)
    return struct.unpack(">f", struct.pack(">HH", hi & 0xFFFF, lo & 0xFFFF))[0]


def _recv_exactly(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ModbusError("connection closed by peer mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class ModbusTCPClient:
    """Synchronous read-only Modbus TCP client (function code 3 only)."""

    def __init__(self, host: str, port: int = 502, unit_id: int = 1,
                 timeout: float = 2.0) -> None:
        self.host, self.port, self.unit_id, self.timeout = host, port, unit_id, timeout
        self._sock: socket.socket | None = None
        self._txn = 0
        self._lock = threading.Lock()

    def connect(self) -> None:
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port),
                                                  timeout=self.timeout)
            self._sock.settimeout(self.timeout)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> "ModbusTCPClient":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- the single choke point every request passes through ----------
    def _request(self, function_code: int, pdu_payload: bytes) -> bytes:
        """Send one request PDU and return the response PDU.

        Read-only enforcement lives here: anything other than function
        code 3 is refused before connecting or sending.
        """
        if function_code != READ_HOLDING_REGISTERS:
            kind = "write" if function_code in WRITE_FUNCTION_CODES else "non-read"
            raise PermissionError(
                f"read-only bridge refuses {kind} function code "
                f"{function_code:#04x}; only 0x03 (Read Holding Registers) "
                f"is implemented"
            )
        with self._lock:
            self.connect()
            assert self._sock is not None
            self._txn = (self._txn + 1) & 0xFFFF
            txn = self._txn
            pdu = bytes([function_code]) + pdu_payload
            # MBAP: transaction id, protocol id (0), length, unit id.
            frame = struct.pack(">HHHB", txn, 0, len(pdu) + 1, self.unit_id) + pdu
            try:
                self._sock.sendall(frame)
                header = _recv_exactly(self._sock, 7)
                r_txn, r_proto, r_len, r_unit = struct.unpack(">HHHB", header)
                if r_proto != 0:
                    raise ModbusError(f"bad protocol id {r_proto}")
                if r_txn != txn:
                    raise ModbusError(f"transaction id mismatch: sent {txn}, got {r_txn}")
                if r_unit != self.unit_id:
                    raise ModbusError(f"unit id mismatch: sent {self.unit_id}, got {r_unit}")
                if r_len < 2:
                    raise ModbusError(f"implausible MBAP length {r_len}")
                body = _recv_exactly(self._sock, r_len - 1)
            except (OSError, ModbusError):
                self.close()  # never reuse a desynchronised stream
                raise
        r_fc = body[0]
        if r_fc == (function_code | 0x80):
            if len(body) < 2:
                raise ModbusError("truncated exception response")
            raise ModbusExceptionResponse(function_code, body[1])
        if r_fc != function_code:
            raise ModbusError(f"function code mismatch: sent {function_code:#x}, got {r_fc:#x}")
        return body[1:]

    def read_holding_registers(self, address: int, count: int) -> list[int]:
        if not 0 <= address <= 0xFFFF:
            raise ValueError("address out of range")
        if not 1 <= count <= 125:  # protocol limit for FC3
            raise ValueError("count must be 1..125")
        payload = self._request(READ_HOLDING_REGISTERS,
                                struct.pack(">HH", address, count))
        if not payload:
            raise ModbusError("empty FC3 response")
        byte_count = payload[0]
        if byte_count != 2 * count or len(payload) - 1 < byte_count:
            raise ModbusError(
                f"byte count {byte_count} does not match {count} registers")
        return list(struct.unpack(f">{count}H", payload[1:1 + byte_count]))

    def read_float32(self, address: int,
                     order: WordOrder = WordOrder.BIG) -> float:
        regs = self.read_holding_registers(address, 2)
        return registers_to_float((regs[0], regs[1]), order)

    # Explicit write API surface that always refuses, so callers get a
    # clear error instead of an AttributeError hunt.
    def write_register(self, address: int, value: int) -> None:
        self._request(0x06, struct.pack(">HH", address, value))

    def write_registers(self, address: int, values: list[int]) -> None:
        payload = struct.pack(">HHB", address, len(values), 2 * len(values))
        payload += struct.pack(f">{len(values)}H", *values)
        self._request(0x10, payload)

    def write_coil(self, address: int, on: bool) -> None:
        self._request(0x05, struct.pack(">HH", address, 0xFF00 if on else 0x0000))


@dataclass(frozen=True)
class Tag:
    """One named float32 telemetry point in the register map."""
    name: str
    address: int
    order: WordOrder = WordOrder.BIG
    scale: float = 1.0
    unit: str = ""


@dataclass(frozen=True)
class TelemetryRecord:
    ts: float
    tag: str
    value: float
    unit: str
    raw_registers: tuple[int, int]
    quality: str = "good"


def init_telemetry_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS telemetry (
               id INTEGER PRIMARY KEY,
               ts REAL NOT NULL,
               tag TEXT NOT NULL,
               value REAL NOT NULL,
               unit TEXT NOT NULL DEFAULT '',
               raw_hi INTEGER NOT NULL,
               raw_lo INTEGER NOT NULL,
               quality TEXT NOT NULL DEFAULT 'good')""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_tag_ts "
                 "ON telemetry(tag, ts)")
    conn.commit()


class TelemetryBridge:
    """Polls a contiguous register block and stores decoded records."""

    def __init__(self, client: ModbusTCPClient, tags: list[Tag],
                 conn: sqlite3.Connection, clock=time.time) -> None:
        if not tags:
            raise ValueError("at least one tag is required")
        self.client, self.tags, self.conn, self.clock = client, tags, conn, clock
        init_telemetry_db(conn)
        self._start = min(t.address for t in tags)
        self._span = max(t.address for t in tags) + 2 - self._start
        if self._span > 125:
            raise ValueError("tag map spans more than one FC3 transaction (125 regs)")
        self.errors = 0
        self.polls = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> list[TelemetryRecord]:
        """One contiguous read -> one structured record per tag, stored."""
        regs = self.client.read_holding_registers(self._start, self._span)
        ts = self.clock()
        records = []
        for tag in self.tags:
            off = tag.address - self._start
            pair = (regs[off], regs[off + 1])
            value = registers_to_float(pair, tag.order) * tag.scale
            quality = "good" if value == value and abs(value) != float("inf") else "bad"
            records.append(TelemetryRecord(ts, tag.name, value, tag.unit, pair, quality))
        self.conn.executemany(
            "INSERT INTO telemetry(ts, tag, value, unit, raw_hi, raw_lo, quality) "
            "VALUES (?,?,?,?,?,?,?)",
            [(r.ts, r.tag, r.value, r.unit, r.raw_registers[0],
              r.raw_registers[1], r.quality) for r in records])
        self.conn.commit()
        self.polls += 1
        return records

    def run(self, interval: float = 1.0, max_polls: int | None = None,
            max_backoff: float = 30.0) -> int:
        """Polling loop with exponential backoff; returns successful polls."""
        backoff = interval
        done = 0
        while not self._stop.is_set():
            try:
                self.poll_once()
                done += 1
                backoff = interval
                if max_polls is not None and done >= max_polls:
                    break
                self._stop.wait(interval)
            except (OSError, ModbusError):
                self.errors += 1
                self._stop.wait(backoff)
                backoff = min(backoff * 2, max_backoff)
        return done

    def start(self, interval: float = 1.0) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, args=(interval,),
                                        name="modbus-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class ModbusTCPServer:
    """Minimal Modbus TCP server for tests/demo (FC3 only, like a PLC
    register bank).  Threaded; bind port 0 for an ephemeral port."""

    def __init__(self, registers: dict[int, int] | None = None,
                 host: str = "127.0.0.1", port: int = 0, unit_id: int = 1) -> None:
        self.registers: dict[int, int] = dict(registers or {})
        self.host, self.port, self.unit_id = host, port, unit_id
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.requests_seen: list[int] = []  # function codes received

    def set_float32(self, address: int, value: float,
                    order: WordOrder = WordOrder.BIG) -> None:
        a, b = float_to_registers(value, order)
        self.registers[address], self.registers[address + 1] = a, b

    def start(self) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True,
                                        name="modbus-server")
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "ModbusTCPServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5)
            while not self._stop.is_set():
                try:
                    header = _recv_exactly(conn, 7)
                except (OSError, ModbusError):
                    return
                txn, _proto, length, unit = struct.unpack(">HHHB", header)
                try:
                    pdu = _recv_exactly(conn, length - 1)
                except (OSError, ModbusError):
                    return
                fc = pdu[0]
                self.requests_seen.append(fc)
                if fc != READ_HOLDING_REGISTERS:
                    resp_pdu = bytes([fc | 0x80, 0x01])  # Illegal Function
                else:
                    address, count = struct.unpack(">HH", pdu[1:5])
                    if count < 1 or count > 125:
                        resp_pdu = bytes([fc | 0x80, 0x03])
                    elif any((address + i) not in self.registers
                             for i in range(count)):
                        resp_pdu = bytes([fc | 0x80, 0x02])  # Illegal Address
                    else:
                        data = struct.pack(
                            f">{count}H",
                            *[self.registers[address + i] & 0xFFFF
                              for i in range(count)])
                        resp_pdu = bytes([fc, len(data)]) + data
                frame = struct.pack(">HHHB", txn, 0, len(resp_pdu) + 1, unit) + resp_pdu
                try:
                    conn.sendall(frame)
                except OSError:
                    return
