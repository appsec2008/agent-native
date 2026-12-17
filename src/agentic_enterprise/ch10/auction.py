"""Listing 10.3 -- Quality-adjusted reverse auction scoring.

Suppliers bid to sell iron ore (a reverse auction: the buyer ranks by
lowest true cost, not lowest sticker price).  Bids live in SQLite with
iron grade, moisture, alumina, price, delivery date, and reliability
history.  Each bid is scored by quality-adjusted landed cost per tonne:

    price
  + grade-shortfall penalty   (less iron per tonne charged)
  - grade-surplus credit      (capped, so rich ore is rewarded a little)
  + excess-moisture freight   (paying freight on water, per dry tonne)
  + excess-alumina cost       (extra slag volume and fuel)
  + late-delivery stockout risk (days late x daily stockout exposure,
                                 scaled by the supplier's unreliability)
  + reliability risk premium  ((1 - reliability) x failure cost)

Every score carries a full per-component breakdown so buyers and
auditors can reconstruct the ranking, and a sensitivity helper re-ranks
under varied penalty weights to show which assumptions actually move
the winner.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import date


@dataclass(frozen=True)
class Bid:
    supplier: str
    price_per_tonne: float      # delivered price, currency/tonne as-received
    iron_grade_pct: float       # Fe %
    moisture_pct: float         # % water by mass
    alumina_pct: float          # Al2O3 %
    delivery_date: date
    reliability: float          # historical on-time/in-spec fraction, 0..1
    tonnes: float = 1000.0

    def __post_init__(self) -> None:
        if self.price_per_tonne < 0 or self.tonnes <= 0:
            raise ValueError("price must be >= 0 and tonnes > 0")
        for name in ("iron_grade_pct", "moisture_pct", "alumina_pct"):
            v = getattr(self, name)
            if not 0 <= v <= 100:
                raise ValueError(f"{name} must be a percentage 0..100")
        if not 0.0 <= self.reliability <= 1.0:
            raise ValueError("reliability must be in [0, 1]")


@dataclass(frozen=True)
class ReferenceSpec:
    """What the plant actually wants; penalties price deviations from it."""
    target_grade_pct: float = 62.0
    baseline_moisture_pct: float = 8.0
    baseline_alumina_pct: float = 1.5
    required_date: date = date(2027, 1, 15)


@dataclass(frozen=True)
class PenaltyWeights:
    """Currency-per-tonne penalty rates (the assumptions to stress-test)."""
    grade_shortfall_per_point: float = 2.50    # per Fe % point below target
    grade_surplus_credit_per_point: float = 1.00
    grade_surplus_credit_cap: float = 3.00     # max credit, per tonne
    moisture_freight_per_point: float = 0.90   # freight on water, per % point
    alumina_per_point: float = 4.00            # slag + fuel, per % point
    stockout_per_day_late: float = 1.20        # per tonne per day late
    failure_cost: float = 12.00                # cost if supplier fails, /tonne


@dataclass(frozen=True)
class ScoredBid:
    bid: Bid
    breakdown: dict[str, float]   # component -> currency/tonne
    adjusted_cost: float          # sum of breakdown
    rank: int = 0

    @property
    def total_contract_cost(self) -> float:
        return self.adjusted_cost * self.bid.tonnes


def score_bid(bid: Bid, spec: ReferenceSpec = ReferenceSpec(),
              weights: PenaltyWeights = PenaltyWeights()) -> ScoredBid:
    grade_delta = spec.target_grade_pct - bid.iron_grade_pct
    if grade_delta > 0:
        grade_term = grade_delta * weights.grade_shortfall_per_point
    else:
        grade_term = -min(-grade_delta * weights.grade_surplus_credit_per_point,
                          weights.grade_surplus_credit_cap)
    excess_moisture = max(0.0, bid.moisture_pct - spec.baseline_moisture_pct)
    # Freight is paid on wet tonnes; express the waste per dry tonne of
    # ore actually received: extra water fraction / dry fraction.
    dry_fraction = max(0.01, 1.0 - bid.moisture_pct / 100.0)
    moisture_term = (excess_moisture * weights.moisture_freight_per_point
                     / dry_fraction)
    alumina_term = (max(0.0, bid.alumina_pct - spec.baseline_alumina_pct)
                    * weights.alumina_per_point)
    days_late = max(0, (bid.delivery_date - spec.required_date).days)
    # A late date from an unreliable supplier is riskier than the same
    # date from a dependable one: scale exposure by (2 - reliability),
    # i.e. a perfectly reliable supplier pays the plain daily rate and
    # a coin-flip supplier pays 1.5x.
    late_term = days_late * weights.stockout_per_day_late * (2.0 - bid.reliability)
    reliability_term = (1.0 - bid.reliability) * weights.failure_cost
    breakdown = {
        "price": bid.price_per_tonne,
        "grade": grade_term,
        "moisture_freight": moisture_term,
        "alumina_slag_fuel": alumina_term,
        "late_delivery_risk": late_term,
        "reliability_risk": reliability_term,
    }
    return ScoredBid(bid=bid, breakdown=breakdown,
                     adjusted_cost=sum(breakdown.values()))


def rank_bids(bids: list[Bid], spec: ReferenceSpec = ReferenceSpec(),
              weights: PenaltyWeights = PenaltyWeights()) -> list[ScoredBid]:
    """Lowest quality-adjusted cost wins; ties break on reliability,
    then earlier delivery, then supplier name (fully deterministic)."""
    scored = [score_bid(b, spec, weights) for b in bids]
    scored.sort(key=lambda s: (round(s.adjusted_cost, 9),
                               -s.bid.reliability,
                               s.bid.delivery_date,
                               s.bid.supplier))
    return [replace(s, rank=i + 1) for i, s in enumerate(scored)]


def sensitivity(bids: list[Bid], spec: ReferenceSpec = ReferenceSpec(),
                base: PenaltyWeights = PenaltyWeights(),
                multipliers: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
                ) -> dict[str, dict[float, dict]]:
    """Re-rank while scaling one penalty weight at a time.

    Returns {weight_name: {multiplier: {"winner": supplier,
    "ranks": {supplier: rank}, "winner_cost": cost}}}.
    """
    fields = ("grade_shortfall_per_point", "moisture_freight_per_point",
              "alumina_per_point", "stockout_per_day_late", "failure_cost")
    out: dict[str, dict[float, dict]] = {}
    for field in fields:
        out[field] = {}
        for mult in multipliers:
            varied = replace(base, **{field: getattr(base, field) * mult})
            ranked = rank_bids(bids, spec, varied)
            out[field][mult] = {
                "winner": ranked[0].bid.supplier if ranked else None,
                "winner_cost": ranked[0].adjusted_cost if ranked else None,
                "ranks": {s.bid.supplier: s.rank for s in ranked},
            }
    return out


# ----------------------------------------------------------------------
# SQLite persistence
# ----------------------------------------------------------------------
def init_auction_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS bids (
               id INTEGER PRIMARY KEY, supplier TEXT NOT NULL,
               price_per_tonne REAL NOT NULL, iron_grade_pct REAL NOT NULL,
               moisture_pct REAL NOT NULL, alumina_pct REAL NOT NULL,
               delivery_date TEXT NOT NULL, reliability REAL NOT NULL,
               tonnes REAL NOT NULL DEFAULT 1000)""")
    conn.commit()


def insert_bid(conn: sqlite3.Connection, bid: Bid) -> int:
    init_auction_db(conn)
    cur = conn.execute(
        "INSERT INTO bids(supplier, price_per_tonne, iron_grade_pct, "
        "moisture_pct, alumina_pct, delivery_date, reliability, tonnes) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (bid.supplier, bid.price_per_tonne, bid.iron_grade_pct,
         bid.moisture_pct, bid.alumina_pct, bid.delivery_date.isoformat(),
         bid.reliability, bid.tonnes))
    conn.commit()
    return int(cur.lastrowid)


def load_bids(conn: sqlite3.Connection) -> list[Bid]:
    init_auction_db(conn)
    rows = conn.execute(
        "SELECT supplier, price_per_tonne, iron_grade_pct, moisture_pct, "
        "alumina_pct, delivery_date, reliability, tonnes FROM bids "
        "ORDER BY id").fetchall()
    return [Bid(supplier=r[0], price_per_tonne=r[1], iron_grade_pct=r[2],
                moisture_pct=r[3], alumina_pct=r[4],
                delivery_date=date.fromisoformat(r[5]),
                reliability=r[6], tonnes=r[7]) for r in rows]


def rank_stored_bids(conn: sqlite3.Connection,
                     spec: ReferenceSpec = ReferenceSpec(),
                     weights: PenaltyWeights = PenaltyWeights()
                     ) -> list[ScoredBid]:
    return rank_bids(load_bids(conn), spec, weights)
