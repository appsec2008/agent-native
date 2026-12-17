"""Listing 1.1 (Chapter 1): AWU calculation function.

Chapter intent: define the Agentic Work Unit (AWU) as a deterministic
composite of weighted input/output tokens, runtime-normalised latency,
tool invocations weighted by complexity class, and a state-mutation risk
multiplier (read-only work is cheap; a financial write is expensive).
All arithmetic is integer milli-AWU (1 AWU = 1000 milli-AWU) so billing
never drifts through binary floating point; Decimal is used only at the
tariff-pricing boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum

MILLI_PER_AWU = 1000

# Milli-AWU charged per token. Output tokens cost more hardware time than
# input tokens (autoregressive decode vs. parallel prefill).
INPUT_TOKEN_MILLI = 1        # 1000 input tokens = 1 AWU
OUTPUT_TOKEN_MILLI = 4       # 250 output tokens = 1 AWU
# Runtime normalised against a reference second of wall-clock execution.
RUNTIME_MILLI_PER_SECOND = 500   # 2 s of runtime = 1 AWU
MAX_RUNTIME_MS = 3_600_000       # sanity bound: one hour per unit of work
MAX_TOKENS = 10_000_000


class ToolComplexity(Enum):
    """Complexity class of a tool invocation, with its milli-AWU weight."""

    LOOKUP = 50            # cache / key-value read
    QUERY = 250            # database or vector-index retrieval
    INTEGRATION = 1_000    # third-party API call
    TRANSACTION = 2_500    # ERP / system-of-record change

    @property
    def milli_awu(self) -> int:
        return self.value


class StateMutation(Enum):
    """Risk multiplier (per-mille) for the effect on a system of record."""

    READ_ONLY = 1_000        # x1.0  knowledge query, no writes
    DRAFT_WRITE = 1_500      # x1.5  reversible write (draft, note)
    RECORD_WRITE = 2_500     # x2.5  persistent record change
    FINANCIAL_WRITE = 5_000  # x5.0  balance change, contract cancel, dispatch

    @property
    def per_mille(self) -> int:
        return self.value


@dataclass(frozen=True)
class ToolCall:
    complexity: ToolComplexity
    count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.complexity, ToolComplexity):
            raise TypeError("complexity must be a ToolComplexity")
        _validate_count("tool call count", self.count)


@dataclass(frozen=True)
class Workload:
    input_tokens: int
    output_tokens: int
    runtime_ms: int
    mutation: StateMutation = StateMutation.READ_ONLY
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _validate_count("input_tokens", self.input_tokens, MAX_TOKENS)
        _validate_count("output_tokens", self.output_tokens, MAX_TOKENS)
        _validate_count("runtime_ms", self.runtime_ms, MAX_RUNTIME_MS)
        if not isinstance(self.mutation, StateMutation):
            raise TypeError("mutation must be a StateMutation")
        for call in self.tool_calls:
            if not isinstance(call, ToolCall):
                raise TypeError("tool_calls must contain ToolCall values")


def _validate_count(name: str, value: int, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")


@dataclass(frozen=True)
class AwuBreakdown:
    """Itemised milli-AWU so finance can audit every component."""

    token_milli: int
    runtime_milli: int
    tool_milli: int
    subtotal_milli: int
    mutation: StateMutation
    total_milli: int

    @property
    def total_awu(self) -> Decimal:
        return (Decimal(self.total_milli) / MILLI_PER_AWU).quantize(Decimal("0.001"))


def calculate_awu(workload: Workload) -> AwuBreakdown:
    """Return the deterministic AWU breakdown for one unit of agent work.

    Integer arithmetic throughout; the risk multiplier is applied last,
    rounded half-up to the nearest milli-AWU.
    """
    if not isinstance(workload, Workload):
        raise TypeError("workload must be a Workload")
    token_milli = (
        workload.input_tokens * INPUT_TOKEN_MILLI
        + workload.output_tokens * OUTPUT_TOKEN_MILLI
    )
    # Ceiling division: any started millisecond of runtime is billed.
    runtime_milli = -(-workload.runtime_ms * RUNTIME_MILLI_PER_SECOND // 1000)
    tool_milli = sum(c.complexity.milli_awu * c.count for c in workload.tool_calls)
    subtotal = token_milli + runtime_milli + tool_milli
    total = (subtotal * workload.mutation.per_mille + 500) // 1000
    return AwuBreakdown(token_milli, runtime_milli, tool_milli, subtotal,
                        workload.mutation, total)


@dataclass(frozen=True)
class Tariff:
    """Price per AWU in a currency, e.g. Decimal('0.02') USD per AWU."""

    price_per_awu: Decimal
    currency: str = "USD"

    def __post_init__(self) -> None:
        if not isinstance(self.price_per_awu, Decimal):
            raise TypeError("price_per_awu must be Decimal (never float money)")
        if self.price_per_awu < 0:
            raise ValueError("price_per_awu must be >= 0")
        if len(self.currency) != 3 or not self.currency.isalpha():
            raise ValueError("currency must be a 3-letter ISO code")


def price_milli_awu(total_milli: int, tariff: Tariff) -> Decimal:
    """Price milli-AWU under a tariff, rounded half-up to whole cents."""
    _validate_count("total_milli", total_milli)
    amount = Decimal(total_milli) / MILLI_PER_AWU * tariff.price_per_awu
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def price_workload(workload: Workload, tariff: Tariff) -> Decimal:
    return price_milli_awu(calculate_awu(workload).total_milli, tariff)
