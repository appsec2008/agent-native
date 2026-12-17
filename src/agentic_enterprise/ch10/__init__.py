"""Chapter 10 listings: cyber-physical manufacturing.

10.1 modbus_bridge   -- read-only Modbus TCP telemetry bridge
10.2 edge_inference  -- edge inference with deterministic clamping
10.3 auction         -- quality-adjusted reverse auction scoring
10.4 watchdog        -- hardware watchdog heartbeat supervisor
"""
from .auction import (Bid, PenaltyWeights, ReferenceSpec, ScoredBid,
                      insert_bid, load_bids, rank_bids, rank_stored_bids,
                      score_bid, sensitivity)
from .edge_inference import (Decision, EdgeInferenceLoop, Normaliser,
                             RidgeRegressor, SetpointLimits)
from .modbus_bridge import (ModbusError, ModbusExceptionResponse,
                            ModbusTCPClient, ModbusTCPServer, Tag,
                            TelemetryBridge, TelemetryRecord, WordOrder,
                            float_to_registers, registers_to_float)
from .watchdog import (Candidate, FileSink, HeartbeatSupervisor,
                       PulseResult, SqliteSink, UdpSink, WatchdogConfig)

__all__ = [
    "Bid", "PenaltyWeights", "ReferenceSpec", "ScoredBid", "insert_bid",
    "load_bids", "rank_bids", "rank_stored_bids", "score_bid", "sensitivity",
    "Decision", "EdgeInferenceLoop", "Normaliser", "RidgeRegressor",
    "SetpointLimits",
    "ModbusError", "ModbusExceptionResponse", "ModbusTCPClient",
    "ModbusTCPServer", "Tag", "TelemetryBridge", "TelemetryRecord",
    "WordOrder", "float_to_registers", "registers_to_float",
    "Candidate", "FileSink", "HeartbeatSupervisor", "PulseResult",
    "SqliteSink", "UdpSink", "WatchdogConfig",
]
