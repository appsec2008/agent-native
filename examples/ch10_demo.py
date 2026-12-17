"""Chapter 10 demo: Modbus bridge -> edge inference -> auction -> watchdog.

Run:  PYTHONPATH=src python3 examples/ch10_demo.py
Everything is local and deterministic except the localhost Modbus
server (implemented in agentic_enterprise.ch10.modbus_bridge) that
stands in for a PLC register bank.
"""
import sqlite3
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_enterprise.ch10 import (  # noqa: E402
    Bid, Candidate, EdgeInferenceLoop, HeartbeatSupervisor,
    ModbusTCPClient, ModbusTCPServer, ReferenceSpec, SetpointLimits,
    SqliteSink, Tag, TelemetryBridge, WatchdogConfig, WordOrder,
    insert_bid, rank_stored_bids, sensitivity,
)


def main() -> None:
    conn = sqlite3.connect(":memory:", check_same_thread=False)

    print("== 10.1 Read-only Modbus TCP telemetry bridge ==")
    server = ModbusTCPServer()
    server.set_float32(0, 1150.5, WordOrder.BIG)         # blast temperature
    server.set_float32(2, 3.75, WordOrder.LITTLE_WORD)   # oxygen share
    server.set_float32(4, 1420.0, WordOrder.BIG)         # hot-metal temp
    port = server.start()
    print(f"local Modbus TCP server on 127.0.0.1:{port}")
    client = ModbusTCPClient("127.0.0.1", port, timeout=2.0)
    bridge = TelemetryBridge(client, [
        Tag("blast_temp_c", 0, WordOrder.BIG, unit="C"),
        Tag("o2_share_pct", 2, WordOrder.LITTLE_WORD, unit="%"),
        Tag("hot_metal_temp_c", 4, WordOrder.BIG, unit="C"),
    ], conn)
    for record in bridge.poll_once():
        print(f"  {record.tag:18s} {record.value:9.2f} {record.unit}  "
              f"raw={record.raw_registers} quality={record.quality}")
    try:
        client.write_register(0, 999)
    except PermissionError as exc:
        print(f"  write attempt refused: {exc}")
    print(f"  function codes seen by server: {server.requests_seen} (0x03 = read only)")
    client.close()
    server.stop()

    print("\n== 10.2 Edge inference with deterministic clamping ==")
    limits = SetpointLimits(low=1050.0, high=1250.0,
                            max_rate_per_second=5.0 / 60.0)  # 5 C/min
    loop = EdgeInferenceLoop(conn, limits, initial_setpoint=1150.0, lam=0.01)
    # Stored operating history: setpoint that worked = 1100 + 2*f1 - 5*f2.
    for i in range(120):
        f1, f2 = (i % 12) - 5.5, ((i * 7) % 9) - 4.0
        loop.record_history([f1, f2],
                            1100.0 + 2.0 * f1 - 5.0 * f2 + ((i * 13) % 5 - 2) * 0.01,
                            ts=float(i))
    stats = loop.train()
    print(f"  ridge trained on {stats['rows']} history rows, "
          f"train RMSE {stats['train_rmse']:.4f} C")
    loop.dispatch_candidate(1150.0, now=1000.0)
    d = loop.step([5.0, -4.0], now=1060.0)   # model wants ~1130 after 60 s
    print(f"  candidate {d.candidate:.2f} C -> dispatched {d.dispatched:.2f} C "
          f"[{d.status}: {d.reason}]")
    d = loop.dispatch_candidate(float("nan"), now=1120.0)
    print(f"  NaN candidate -> [{d.status}: {d.reason}]")
    d = loop.dispatch_candidate(5000.0, now=1180.0)
    print(f"  5000 C candidate -> [{d.status}: {d.reason}]")
    rows = conn.execute("SELECT ts, value, status FROM setpoints").fetchall()
    print(f"  setpoints table (only validated values): {rows}")

    print("\n== 10.3 Quality-adjusted reverse auction ==")
    spec = ReferenceSpec(required_date=date(2027, 1, 15))
    for bid in [
        Bid("CheapOre", 90.0, 58.0, 12.0, 2.5, date(2027, 1, 25), 0.80),
        Bid("QualityOre", 105.0, 62.5, 7.0, 1.2, date(2027, 1, 14), 0.98),
        Bid("MidOre", 98.0, 61.0, 9.0, 1.8, date(2027, 1, 16), 0.92),
    ]:
        insert_bid(conn, bid)
    for scored in rank_stored_bids(conn, spec):
        parts = " ".join(f"{k}={v:+.2f}" for k, v in scored.breakdown.items())
        print(f"  #{scored.rank} {scored.bid.supplier:11s} "
              f"adjusted {scored.adjusted_cost:7.2f}/t  ({parts})")
    sens = sensitivity([Bid("CheapOre", 90.0, 58.0, 12.0, 2.5, date(2027, 1, 25), 0.80),
                        Bid("QualityOre", 105.0, 62.5, 7.0, 1.2, date(2027, 1, 14), 0.98),
                        Bid("MidOre", 98.0, 61.0, 9.0, 1.8, date(2027, 1, 16), 0.92)], spec)
    print("  sensitivity (winner when each penalty is doubled): "
          + ", ".join(f"{k}={v[2.0]['winner']}" for k, v in sens.items()))

    print("\n== 10.4 Watchdog heartbeat supervisor ==")
    cfg = WatchdogConfig(low=1050.0, high=1250.0, max_rate_per_second=100.0,
                         pulse_interval=0.020, missed_pulse_budget=2,
                         max_data_age=0.100, recovery_valid_needed=3)
    sup = HeartbeatSupervisor(cfg, [SqliteSink(conn)], clock=lambda: 0.0)
    for i in range(3):
        t = i * 0.020
        r = sup.pulse(Candidate.make(1150.0 + i * 0.1, i + 1, t), now=t)
        print(f"  t={t:.3f}s pulse seq={r.sequence}: pulsed={r.pulsed} ({r.reason})")
    r = sup.pulse(Candidate.make(2000.0, 4, 0.060), now=0.060)
    print(f"  t=0.060s out-of-range candidate: pulsed={r.pulsed} "
          f"state={r.state} ({r.reason}) -- pulses stop, relays would open")
    for j, seq in enumerate((5, 6, 7)):
        t = 0.080 + j * 0.020
        r = sup.recover(Candidate.make(1150.0, seq, t), now=t)
        print(f"  t={t:.3f}s recovery candidate seq={seq}: "
              f"pulsed={r.pulsed} state={r.state} ({r.reason})")
    beats = conn.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0]
    events = conn.execute("SELECT event, reason FROM watchdog_events").fetchall()
    print(f"  heartbeats recorded: {beats}; events: {events}")


if __name__ == "__main__":
    main()
