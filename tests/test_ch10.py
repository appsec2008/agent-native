"""Tests for Chapter 10 listings (stdlib unittest, localhost sockets)."""
import math
import sqlite3
import struct
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path

from agentic_enterprise.ch10 import (
    Bid, Candidate, EdgeInferenceLoop, FileSink, HeartbeatSupervisor,
    ModbusExceptionResponse, ModbusTCPClient, ModbusTCPServer,
    PenaltyWeights, ReferenceSpec, RidgeRegressor, SetpointLimits,
    SqliteSink, Tag, TelemetryBridge, UdpSink, WatchdogConfig, WordOrder,
    float_to_registers, insert_bid, rank_bids, rank_stored_bids,
    registers_to_float, score_bid, sensitivity,
)


class TestModbusCodec(unittest.TestCase):
    def test_float_round_trip_both_word_orders(self):
        for order in WordOrder:
            for value in (0.0, 1150.5, -3.25, 1e6):
                regs = float_to_registers(value, order)
                self.assertAlmostEqual(registers_to_float(regs, order),
                                       struct.unpack(">f", struct.pack(">f", value))[0],
                                       places=4)

    def test_word_orders_are_swaps(self):
        big = float_to_registers(1150.5, WordOrder.BIG)
        little = float_to_registers(1150.5, WordOrder.LITTLE_WORD)
        self.assertEqual(big, (little[1], little[0]))
        # Decoding with the wrong order gives a different (wrong) value.
        self.assertNotAlmostEqual(registers_to_float(big, WordOrder.LITTLE_WORD),
                                  1150.5, places=1)


class TestModbusEndToEnd(unittest.TestCase):
    def setUp(self):
        self.server = ModbusTCPServer()
        self.server.set_float32(0, 1150.5, WordOrder.BIG)       # blast temp
        self.server.set_float32(2, 3.75, WordOrder.LITTLE_WORD)  # O2 share
        self.server.registers[4] = 4242
        self.port = self.server.start()
        self.client = ModbusTCPClient("127.0.0.1", self.port, timeout=2.0)

    def tearDown(self):
        self.client.close()
        self.server.stop()

    def test_read_registers_and_floats(self):
        self.assertEqual(self.client.read_holding_registers(4, 1), [4242])
        self.assertAlmostEqual(self.client.read_float32(0), 1150.5, places=3)
        self.assertAlmostEqual(
            self.client.read_float32(2, WordOrder.LITTLE_WORD), 3.75, places=5)

    def test_transaction_ids_increment_and_stay_in_sync(self):
        for _ in range(5):
            self.assertEqual(self.client.read_holding_registers(4, 1), [4242])
        self.assertEqual(self.client._txn, 5)

    def test_illegal_address_exception_response(self):
        with self.assertRaises(ModbusExceptionResponse) as ctx:
            self.client.read_holding_registers(100, 2)
        self.assertEqual(ctx.exception.exception_code, 0x02)
        # Client recovers on a fresh connection after an exception.
        self.assertEqual(self.client.read_holding_registers(4, 1), [4242])

    def test_client_refuses_all_writes_and_sends_nothing(self):
        self.client.read_holding_registers(4, 1)  # establish connection
        seen_before = list(self.server.requests_seen)
        for attempt in (lambda: self.client.write_register(4, 1),
                        lambda: self.client.write_registers(4, [1, 2]),
                        lambda: self.client.write_coil(4, True),
                        lambda: self.client._request(0x10, b"\x00\x04")):
            with self.assertRaises(PermissionError):
                attempt()
        self.assertEqual(self.server.requests_seen, seen_before)
        self.assertTrue(all(fc == 0x03 for fc in self.server.requests_seen))
        self.assertEqual(self.server.registers[4], 4242)  # untouched

    def test_bridge_polls_into_sqlite(self):
        conn = sqlite3.connect(":memory:")
        bridge = TelemetryBridge(self.client, [
            Tag("blast_temp_c", 0, WordOrder.BIG, unit="C"),
            Tag("o2_share_pct", 2, WordOrder.LITTLE_WORD, unit="%"),
        ], conn, clock=lambda: 1000.0)
        records = bridge.poll_once()
        self.assertEqual([r.tag for r in records], ["blast_temp_c", "o2_share_pct"])
        self.assertAlmostEqual(records[0].value, 1150.5, places=3)
        self.assertAlmostEqual(records[1].value, 3.75, places=5)
        rows = conn.execute(
            "SELECT tag, value, quality FROM telemetry ORDER BY id").fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][2], "good")

    def test_bridge_threaded_polling_and_backoff_counter(self):
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        bridge = TelemetryBridge(self.client, [Tag("blast_temp_c", 0)], conn)
        done = bridge.run(interval=0.01, max_polls=3)
        self.assertEqual(done, 3)
        self.assertEqual(bridge.errors, 0)
        count = conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
        self.assertEqual(count, 3)

    def test_bridge_survives_server_restart_via_backoff(self):
        conn = sqlite3.connect(":memory:")
        bridge = TelemetryBridge(self.client, [Tag("blast_temp_c", 0)], conn)
        bridge.poll_once()
        self.server.stop()
        self.client.close()
        # Polling a dead gateway raises (and run() would back off), it
        # never fabricates telemetry.
        with self.assertRaises((OSError, Exception)):
            bridge.poll_once()
        self.assertEqual(
            conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0], 1)


def seeded_loop():
    """History where target = 1100 + 2*f1 - 5*f2 (+ tiny deterministic noise)."""
    conn = sqlite3.connect(":memory:")
    limits = SetpointLimits(low=1050.0, high=1250.0,
                            max_rate_per_second=5.0 / 60.0)  # 5 C/min
    loop = EdgeInferenceLoop(conn, limits, initial_setpoint=1150.0, lam=0.01)
    for i in range(120):
        f1 = (i % 12) - 5.5
        f2 = ((i * 7) % 9) - 4.0
        noise = ((i * 13) % 5 - 2) * 0.01
        loop.record_history([f1, f2], 1100.0 + 2.0 * f1 - 5.0 * f2 + noise,
                            ts=float(i))
    return conn, loop


class TestEdgeInference(unittest.TestCase):
    def test_ridge_recovers_known_relationship(self):
        model = RidgeRegressor(lam=1e-6).fit(
            [[float(x)] for x in range(20)], [3.0 + 2.0 * x for x in range(20)])
        self.assertAlmostEqual(model.predict([10.0]), 23.0, places=4)

    def test_train_and_step_predicts_and_dispatches(self):
        conn, loop = seeded_loop()
        stats = loop.train()
        self.assertEqual(stats["rows"], 120)
        self.assertLess(stats["train_rmse"], 0.5)
        # Prime the rate clock at t=1000 with the current setpoint.
        loop.dispatch_candidate(1150.0, now=1000.0)
        # Features implying ~1100+2*5-5*(-4)=1130; 10 min later the rate
        # budget is 50 C, so the full move is allowed.
        decision = loop.step([5.0, -4.0], now=1600.0)
        self.assertEqual(decision.status, "accepted")
        self.assertAlmostEqual(decision.candidate, 1130.0, delta=1.0)
        row = conn.execute("SELECT value FROM setpoints ORDER BY id DESC").fetchone()
        self.assertAlmostEqual(row[0], decision.dispatched, places=9)

    def test_rate_clamp_limits_step_by_elapsed_time(self):
        conn, loop = seeded_loop()
        loop.train()
        loop.dispatch_candidate(1150.0, now=0.0)
        # 60 s later: at most 5 C of movement toward a 1200 candidate.
        decision = loop.dispatch_candidate(1200.0, now=60.0)
        self.assertEqual(decision.status, "clamped")
        self.assertAlmostEqual(decision.dispatched, 1155.0, places=9)
        self.assertIn("rate-clamped", decision.reason)

    def test_absolute_bounds_clamp(self):
        conn, loop = seeded_loop()
        loop.train()
        loop.dispatch_candidate(1150.0, now=0.0)
        # Long elapsed time, candidate inside reject band but above high.
        decision = loop.dispatch_candidate(1280.0, now=100000.0)
        self.assertEqual(decision.status, "clamped")
        self.assertEqual(decision.dispatched, 1250.0)

    def test_nan_and_gross_out_of_range_rejected_not_dispatched(self):
        conn, loop = seeded_loop()
        loop.train()
        loop.dispatch_candidate(1150.0, now=0.0)
        before = conn.execute("SELECT COUNT(*) FROM setpoints").fetchone()[0]
        for bad in (float("nan"), float("inf"), 5000.0, 100.0):
            decision = loop.dispatch_candidate(bad, now=60.0)
            self.assertEqual(decision.status, "rejected")
            self.assertIsNone(decision.dispatched)
        after = conn.execute("SELECT COUNT(*) FROM setpoints").fetchone()[0]
        self.assertEqual(before, after)
        self.assertEqual(loop.current, 1150.0)
        logged = conn.execute(
            "SELECT COUNT(*) FROM inference_log WHERE status='rejected'"
        ).fetchone()[0]
        self.assertEqual(logged, 4)

    def test_non_finite_features_rejected(self):
        conn, loop = seeded_loop()
        loop.train()
        decision = loop.step([math.nan, 1.0], now=10.0)
        self.assertEqual(decision.status, "rejected")

    def test_normaliser_uses_history_statistics(self):
        conn, loop = seeded_loop()
        loop.train()
        # f1 values cycle -5.5..5.5, mean 0; normalising the mean gives 0.
        self.assertAlmostEqual(loop.normaliser.means[0], 0.0, places=9)
        self.assertAlmostEqual(loop.normaliser.transform([0.0, 0.0])[0], 0.0,
                               places=9)


SPEC = ReferenceSpec(required_date=date(2027, 1, 15))


def sample_bids():
    return [
        # Cheap sticker, poor quality: low grade, wet, high alumina, late.
        Bid("CheapOre", 90.0, 58.0, 12.0, 2.5, date(2027, 1, 25), 0.80),
        # Pricier sticker, on-spec and reliable.
        Bid("QualityOre", 105.0, 62.5, 7.0, 1.2, date(2027, 1, 14), 0.98),
        Bid("MidOre", 98.0, 61.0, 9.0, 1.8, date(2027, 1, 16), 0.92),
    ]


class TestAuction(unittest.TestCase):
    def test_breakdown_components_hand_checked(self):
        scored = score_bid(sample_bids()[0], SPEC)
        b = scored.breakdown
        self.assertEqual(b["price"], 90.0)
        self.assertAlmostEqual(b["grade"], 4.0 * 2.50)              # 62-58
        self.assertAlmostEqual(b["moisture_freight"],
                               4.0 * 0.90 / 0.88)                   # excess/dry
        self.assertAlmostEqual(b["alumina_slag_fuel"], 1.0 * 4.00)  # 2.5-1.5
        self.assertAlmostEqual(b["late_delivery_risk"],
                               10 * 1.20 * (2.0 - 0.80))            # 10 days late
        self.assertAlmostEqual(b["reliability_risk"], 0.20 * 12.00)
        self.assertAlmostEqual(scored.adjusted_cost, sum(b.values()))

    def test_quality_beats_cheap_sticker_price(self):
        ranked = rank_bids(sample_bids(), SPEC)
        self.assertEqual(ranked[0].bid.supplier, "QualityOre")
        self.assertEqual(ranked[-1].bid.supplier, "CheapOre")
        self.assertEqual([s.rank for s in ranked], [1, 2, 3])
        # The winner is not the cheapest sticker price.
        cheapest = min(sample_bids(), key=lambda b: b.price_per_tonne)
        self.assertNotEqual(ranked[0].bid.supplier, cheapest.supplier)

    def test_on_spec_bid_has_no_penalties(self):
        scored = score_bid(sample_bids()[1], SPEC)
        self.assertEqual(scored.breakdown["moisture_freight"], 0.0)
        self.assertEqual(scored.breakdown["alumina_slag_fuel"], 0.0)
        self.assertEqual(scored.breakdown["late_delivery_risk"], 0.0)
        self.assertLess(scored.breakdown["grade"], 0.0)  # surplus credit

    def test_sqlite_round_trip_ranking(self):
        conn = sqlite3.connect(":memory:")
        for bid in sample_bids():
            insert_bid(conn, bid)
        ranked = rank_stored_bids(conn, SPEC)
        self.assertEqual(ranked[0].bid.supplier, "QualityOre")
        self.assertAlmostEqual(ranked[0].total_contract_cost,
                               ranked[0].adjusted_cost * 1000.0)

    def test_sensitivity_shows_weight_that_flips_winner(self):
        result = sensitivity(sample_bids(), SPEC,
                             multipliers=(0.0, 1.0, 2.0))
        # Zeroing the grade penalty flips the winner to MidOre: the
        # sensitivity helper surfaces exactly that assumption.
        self.assertEqual(result["grade_shortfall_per_point"][0.0]["winner"],
                         "MidOre")
        self.assertEqual(result["grade_shortfall_per_point"][1.0]["winner"],
                         "QualityOre")
        # ...and doubling penalties keeps the quality bid ahead, with
        # CheapOre's rank never improving under heavier penalties.
        for field, by_mult in result.items():
            self.assertEqual(by_mult[2.0]["winner"], "QualityOre", field)
            self.assertGreaterEqual(by_mult[2.0]["ranks"]["CheapOre"],
                                    by_mult[0.0]["ranks"]["CheapOre"], field)
        # With ALL penalties zeroed the ranking is pure sticker price.
        zero = PenaltyWeights(grade_shortfall_per_point=0,
                              grade_surplus_credit_per_point=0,
                              moisture_freight_per_point=0, alumina_per_point=0,
                              stockout_per_day_late=0, failure_cost=0)
        self.assertEqual(rank_bids(sample_bids(), SPEC, zero)[0].bid.supplier,
                         "CheapOre")

    def test_invalid_bid_rejected(self):
        with self.assertRaises(ValueError):
            Bid("Bad", 10.0, 62.0, 8.0, 1.0, date(2027, 1, 1), 1.5)


def make_supervisor(clock_cell=None):
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cfg = WatchdogConfig(low=1050.0, high=1250.0,
                         max_rate_per_second=100.0,  # 2 C per 20 ms pulse
                         pulse_interval=0.020, missed_pulse_budget=2,
                         max_data_age=0.100, recovery_valid_needed=3)
    clock = (lambda: clock_cell[0]) if clock_cell is not None else time.monotonic
    return conn, HeartbeatSupervisor(cfg, [SqliteSink(conn)], clock=clock)


class TestWatchdog(unittest.TestCase):
    def test_valid_pulses_recorded(self):
        conn, sup = make_supervisor([0.0])
        for i in range(5):
            t = i * 0.020
            result = sup.pulse(Candidate.make(1150.0 + i * 0.1, i + 1, t), now=t)
            self.assertTrue(result.pulsed, result.reason)
        self.assertEqual(sup.pulses_sent, 5)
        self.assertEqual(
            conn.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0], 5)

    def test_out_of_range_trips_and_stops_pulses(self):
        conn, sup = make_supervisor([0.0])
        self.assertTrue(sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0).pulsed)
        bad = sup.pulse(Candidate.make(2000.0, 2, 0.020), now=0.020)
        self.assertFalse(bad.pulsed)
        self.assertEqual(sup.state, "tripped")
        # Even a now-valid candidate gets no pulse while tripped.
        after = sup.pulse(Candidate.make(1150.0, 3, 0.040), now=0.040)
        self.assertFalse(after.pulsed)
        self.assertEqual(
            conn.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0], 1)
        events = conn.execute(
            "SELECT event FROM watchdog_events").fetchall()
        self.assertEqual(events, [("trip",)])

    def test_checksum_sequence_staleness_and_rate_each_trip(self):
        cases = []
        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0)
        forged = Candidate(1150.0, 2, 0.020, checksum=12345)
        cases.append(("checksum", sup, forged, 0.020))

        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 5, 0.0), now=0.0)
        cases.append(("sequence", sup, Candidate.make(1150.0, 5, 0.020), 0.020))

        conn, sup = make_supervisor([0.0])
        cases.append(("stale", sup, Candidate.make(1150.0, 1, -1.0), 0.0))

        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0)
        # 50 C in 20 ms = 2500 C/s, far over the 100 C/s limit.
        cases.append(("rate of change", sup,
                      Candidate.make(1200.0, 2, 0.020), 0.020))

        for name, supervisor, candidate, now in cases:
            with self.subTest(name=name):
                result = supervisor.pulse(candidate, now=now)
                self.assertFalse(result.pulsed)
                self.assertIn(name.split()[0], result.reason)
                self.assertEqual(supervisor.state, "tripped")

    def test_missed_time_budget_trips(self):
        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0)
        # 41 ms later: beyond the two-missed-pulse (40 ms) budget.
        late = sup.pulse(Candidate.make(1150.0, 2, 0.041), now=0.041)
        self.assertFalse(late.pulsed)
        self.assertIn("missed time budget", late.reason)

    def test_check_deadline_detects_silence(self):
        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0)
        self.assertFalse(sup.check_deadline(now=0.030))
        self.assertTrue(sup.check_deadline(now=0.050))
        self.assertEqual(sup.state, "tripped")

    def test_recovery_needs_consecutive_valid_candidates(self):
        conn, sup = make_supervisor([0.0])
        sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0)
        sup.pulse(Candidate.make(2000.0, 2, 0.020), now=0.020)  # trip
        # Two valid, then an invalid resets the streak.
        self.assertFalse(sup.recover(Candidate.make(1150.0, 3, 0.040), now=0.040).pulsed)
        self.assertFalse(sup.recover(Candidate.make(1150.0, 4, 0.060), now=0.060).pulsed)
        self.assertFalse(sup.recover(Candidate.make(2000.0, 5, 0.080), now=0.080).pulsed)
        self.assertEqual(sup.state, "tripped")
        # Three consecutive valid candidates recover; the third pulses.
        sup.recover(Candidate.make(1150.0, 6, 0.100), now=0.100)
        sup.recover(Candidate.make(1150.0, 7, 0.120), now=0.120)
        result = sup.recover(Candidate.make(1150.0, 8, 0.140), now=0.140)
        self.assertTrue(result.pulsed)
        self.assertEqual(sup.state, "running")
        # Normal pulsing resumes.
        self.assertTrue(sup.pulse(Candidate.make(1150.0, 9, 0.160), now=0.160).pulsed)

    def test_file_and_udp_sinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heartbeat.log"
            sent = []

            class CapturingSocket:
                def sendto(self, payload, addr):
                    sent.append((payload, addr))
                    return len(payload)

                def close(self):
                    pass

            udp = UdpSink("127.0.0.1", 9999, sock=CapturingSocket())
            conn = sqlite3.connect(":memory:")
            cfg = WatchdogConfig(low=0.0, high=2000.0, max_rate_per_second=1e9)
            sup = HeartbeatSupervisor(cfg, [SqliteSink(conn), FileSink(path), udp],
                                      clock=lambda: 0.0)
            self.assertTrue(sup.pulse(Candidate.make(1150.0, 1, 0.0), now=0.0).pulsed)
            self.assertEqual(len(sent), 1)
            data, addr = sent[0]
            self.assertEqual(addr, ("127.0.0.1", 9999))
            ts, seq, value, _crc = struct.unpack(">dqdI", data)
            self.assertEqual((seq, value), (1, 1150.0))
            self.assertIn("seq=1", path.read_text())
            udp.close()

    def test_threaded_real_time_mode(self):
        # Generous timing budget: this test checks threaded operation, not
        # deadline enforcement (covered deterministically with a fake clock),
        # so scheduler jitter on a loaded machine must not trip the watchdog.
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        cfg = WatchdogConfig(low=1050.0, high=1250.0,
                             max_rate_per_second=100.0,
                             pulse_interval=0.050, missed_pulse_budget=20,
                             max_data_age=1.0, recovery_valid_needed=3)
        sup = HeartbeatSupervisor(cfg, [SqliteSink(conn)])
        seq = [0]

        def provider():
            seq[0] += 1
            return Candidate.make(1150.0, seq[0], time.monotonic())

        sup.run_threaded(provider, interval=0.005)
        deadline = time.monotonic() + 2.0
        while sup.pulses_sent < 5 and time.monotonic() < deadline:
            time.sleep(0.005)
        sup.stop_threaded()
        self.assertGreaterEqual(sup.pulses_sent, 5)
        self.assertEqual(sup.state, "running")

    def test_threaded_mode_stops_on_bad_candidate(self):
        conn, sup = make_supervisor()
        seq = [0]

        def provider():
            seq[0] += 1
            value = 1150.0 if seq[0] < 3 else 9999.0
            return Candidate.make(value, seq[0], time.monotonic())

        sup.run_threaded(provider, interval=0.005)
        deadline = time.monotonic() + 2.0
        while sup.state != "tripped" and time.monotonic() < deadline:
            time.sleep(0.005)
        sup.stop_threaded()
        self.assertEqual(sup.state, "tripped")
        pulses_at_trip = sup.pulses_sent
        time.sleep(0.05)
        self.assertEqual(sup.pulses_sent, pulses_at_trip)  # silence after trip


if __name__ == "__main__":
    unittest.main()
