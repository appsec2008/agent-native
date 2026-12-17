"""Listing 10.2 -- Edge inference loop with deterministic setpoint clamping.

Features are normalised with rolling mean/std computed from history
stored in SQLite.  The candidate setpoint comes from a real local
model: ridge regression trained on that stored history by solving the
normal equations (Gaussian elimination with partial pivoting), all in
pure Python.  No candidate reaches the setpoint table directly:

* NaN / infinite candidates are rejected outright;
* candidates beyond a hard reject band around the absolute bounds are
  rejected (a model that far out is broken, not merely eager);
* surviving candidates are clamped so the change from the current
  setpoint never exceeds ``max_rate_per_second * elapsed`` and never
  leaves the absolute bounds;
* only the validated, clamped result is dispatched to the ``setpoints``
  table.  Every decision (accepted, clamped, rejected) is logged with
  its reason, candidate, and dispatched value for audit.
"""
from __future__ import annotations

import json
import math
import sqlite3
import statistics
import time
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Linear algebra: solve A x = b by Gaussian elimination, partial pivoting
# ----------------------------------------------------------------------
def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular system; increase ridge lambda")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


class RidgeRegressor:
    """Ridge regression via the normal equations (X^T X + lam I) w = X^T y.

    The intercept is fitted but not penalised.
    """

    def __init__(self, lam: float = 1.0) -> None:
        if lam < 0:
            raise ValueError("lambda must be >= 0")
        self.lam = lam
        self.weights: list[float] | None = None  # weights[0] = intercept

    def fit(self, x_rows: list[list[float]], y: list[float]) -> "RidgeRegressor":
        if len(x_rows) != len(y) or not x_rows:
            raise ValueError("need matching, non-empty X and y")
        d = len(x_rows[0])
        if any(len(r) != d for r in x_rows):
            raise ValueError("ragged feature rows")
        # Design matrix with intercept column.
        xtx = [[0.0] * (d + 1) for _ in range(d + 1)]
        xty = [0.0] * (d + 1)
        for row, target in zip(x_rows, y):
            aug = [1.0] + list(row)
            for i in range(d + 1):
                xty[i] += aug[i] * target
                for j in range(d + 1):
                    xtx[i][j] += aug[i] * aug[j]
        for i in range(1, d + 1):  # do not penalise the intercept
            xtx[i][i] += self.lam
        self.weights = solve_linear(xtx, xty)
        return self

    def predict(self, features: list[float]) -> float:
        if self.weights is None:
            raise RuntimeError("model is not fitted")
        if len(features) != len(self.weights) - 1:
            raise ValueError("feature count does not match training data")
        return self.weights[0] + sum(w * f for w, f in zip(self.weights[1:], features))


@dataclass(frozen=True)
class Normaliser:
    """Rolling mean/std per feature, computed from stored history."""
    means: tuple[float, ...]
    stds: tuple[float, ...]

    @classmethod
    def from_rows(cls, rows: list[list[float]]) -> "Normaliser":
        if len(rows) < 2:
            raise ValueError("need at least 2 history rows to normalise")
        d = len(rows[0])
        means, stds = [], []
        for j in range(d):
            col = [r[j] for r in rows]
            means.append(statistics.fmean(col))
            sd = statistics.pstdev(col)
            stds.append(sd if sd > 1e-12 else 1.0)  # constant feature: pass through
        return cls(tuple(means), tuple(stds))

    def transform(self, features: list[float]) -> list[float]:
        if len(features) != len(self.means):
            raise ValueError("feature count mismatch")
        return [(f - m) / s for f, m, s in zip(features, self.means, self.stds)]


@dataclass(frozen=True)
class SetpointLimits:
    """Deterministic envelope, encoded outside the model (Ch. 10.3.3).

    Worked example from the chapter: blast temperature 1050-1250 C,
    at most 5 C per minute.
    """
    low: float
    high: float
    max_rate_per_second: float
    # Candidates further than this fraction of the span outside the
    # bounds are rejected as model failures rather than clamped.
    reject_margin_fraction: float = 0.25

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError("low must be below high")
        if self.max_rate_per_second <= 0:
            raise ValueError("rate limit must be positive")


@dataclass(frozen=True)
class Decision:
    ts: float
    candidate: float
    dispatched: float | None   # None when rejected
    status: str                # "accepted" | "clamped" | "rejected"
    reason: str


def init_edge_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """CREATE TABLE IF NOT EXISTS feature_history (
               id INTEGER PRIMARY KEY, ts REAL NOT NULL,
               features TEXT NOT NULL, target REAL NOT NULL);
           CREATE TABLE IF NOT EXISTS setpoints (
               id INTEGER PRIMARY KEY, ts REAL NOT NULL,
               value REAL NOT NULL, candidate REAL NOT NULL,
               status TEXT NOT NULL, model_version TEXT NOT NULL);
           CREATE TABLE IF NOT EXISTS inference_log (
               id INTEGER PRIMARY KEY, ts REAL NOT NULL,
               candidate REAL, dispatched REAL,
               status TEXT NOT NULL, reason TEXT NOT NULL);""")
    conn.commit()


class EdgeInferenceLoop:
    """Train on SQLite history; propose, validate, clamp, dispatch."""

    def __init__(self, conn: sqlite3.Connection, limits: SetpointLimits,
                 initial_setpoint: float, lam: float = 1.0,
                 model_version: str = "ridge-v1", clock=time.time) -> None:
        if not limits.low <= initial_setpoint <= limits.high:
            raise ValueError("initial setpoint outside absolute bounds")
        self.conn, self.limits = conn, limits
        self.current = initial_setpoint
        self.model_version, self.clock = model_version, clock
        self.model = RidgeRegressor(lam=lam)
        self.normaliser: Normaliser | None = None
        self._last_ts: float | None = None
        init_edge_db(conn)

    # -- history --------------------------------------------------------
    def record_history(self, features: list[float], target: float,
                       ts: float | None = None) -> None:
        if not all(math.isfinite(f) for f in features) or not math.isfinite(target):
            raise ValueError("history must be finite")
        self.conn.execute(
            "INSERT INTO feature_history(ts, features, target) VALUES (?,?,?)",
            (self.clock() if ts is None else ts, json.dumps(features), target))
        self.conn.commit()

    def _load_history(self, window: int) -> tuple[list[list[float]], list[float]]:
        rows = self.conn.execute(
            "SELECT features, target FROM feature_history ORDER BY ts DESC, id DESC "
            "LIMIT ?", (window,)).fetchall()
        rows.reverse()
        return [json.loads(r[0]) for r in rows], [r[1] for r in rows]

    def train(self, window: int = 500) -> dict:
        """Fit normaliser + ridge model on the most recent history."""
        x_rows, y = self._load_history(window)
        if len(x_rows) < 3:
            raise ValueError("need at least 3 history rows to train")
        self.normaliser = Normaliser.from_rows(x_rows)
        normalised = [self.normaliser.transform(r) for r in x_rows]
        self.model.fit(normalised, y)
        preds = [self.model.predict(r) for r in normalised]
        rmse = math.sqrt(statistics.fmean([(p - t) ** 2 for p, t in zip(preds, y)]))
        return {"rows": len(x_rows), "train_rmse": rmse,
                "weights": list(self.model.weights or [])}

    # -- validation / clamping ------------------------------------------
    def validate_and_clamp(self, candidate: float, now: float) -> Decision:
        lim = self.limits
        if not math.isfinite(candidate):
            return Decision(now, candidate, None, "rejected",
                            "candidate is NaN or infinite")
        span = lim.high - lim.low
        margin = lim.reject_margin_fraction * span
        if candidate < lim.low - margin or candidate > lim.high + margin:
            return Decision(now, candidate, None, "rejected",
                            f"candidate {candidate:.3f} beyond reject band "
                            f"[{lim.low - margin:.3f}, {lim.high + margin:.3f}]")
        elapsed = 0.0 if self._last_ts is None else max(0.0, now - self._last_ts)
        max_step = lim.max_rate_per_second * elapsed
        reasons = []
        value = candidate
        # Rate clamp first (relative to current), then absolute bounds.
        if value > self.current + max_step:
            value = self.current + max_step
            reasons.append(f"rate-clamped to +{max_step:.4f} over {elapsed:.3f}s")
        elif value < self.current - max_step:
            value = self.current - max_step
            reasons.append(f"rate-clamped to -{max_step:.4f} over {elapsed:.3f}s")
        if value > lim.high:
            value = lim.high
            reasons.append(f"clamped to absolute high {lim.high}")
        elif value < lim.low:
            value = lim.low
            reasons.append(f"clamped to absolute low {lim.low}")
        status = "clamped" if reasons else "accepted"
        return Decision(now, candidate, value, status,
                        "; ".join(reasons) or "within rate and bounds")

    def dispatch_candidate(self, candidate: float,
                           now: float | None = None) -> Decision:
        """Validate an externally supplied candidate; dispatch if valid."""
        ts = self.clock() if now is None else now
        decision = self.validate_and_clamp(candidate, ts)
        # SQLite cannot store NaN usefully; log NULL for non-finite.
        logged = candidate if math.isfinite(candidate) else None
        self.conn.execute(
            "INSERT INTO inference_log(ts, candidate, dispatched, status, reason) "
            "VALUES (?,?,?,?,?)",
            (ts, logged, decision.dispatched, decision.status, decision.reason))
        if decision.dispatched is not None:
            self.conn.execute(
                "INSERT INTO setpoints(ts, value, candidate, status, model_version) "
                "VALUES (?,?,?,?,?)",
                (ts, decision.dispatched, candidate, decision.status,
                 self.model_version))
            self.current = decision.dispatched
            self._last_ts = ts
        self.conn.commit()
        return decision

    def step(self, features: list[float], now: float | None = None) -> Decision:
        """Normalise -> model candidate -> validate/clamp -> dispatch."""
        if self.normaliser is None or self.model.weights is None:
            raise RuntimeError("call train() before step()")
        if not all(math.isfinite(f) for f in features):
            ts = self.clock() if now is None else now
            return self.dispatch_candidate(float("nan"), now=ts)
        candidate = self.model.predict(self.normaliser.transform(features))
        return self.dispatch_candidate(candidate, now=now)
