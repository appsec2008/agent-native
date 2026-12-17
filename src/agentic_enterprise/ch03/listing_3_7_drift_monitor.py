"""Listing 3.7 -- Semantic drift monitor: centroid shift, KS, and PSI.

Chapter context (section 3.7): vocabulary change moves embedding
distributions away from the distribution evaluation suites measured.
Monitoring teams compare a current window with a baseline window using
cosine centroid shift, ``1 - (mu_R . mu_W) / (||mu_R|| ||mu_W||)``,
population stability index over binned frequencies, and dimension-wise
distribution tests; operators set alert thresholds from their own baseline
variation, because a threshold copied from another corpus has no standing in
a different vocabulary.

This module implements all three statistics from scratch (no numpy/scipy):
centroid cosine shift, the two-sample Kolmogorov-Smirnov statistic per
dimension (maximum ECDF gap), and PSI per dimension over baseline-quantile
bins. ``DriftMonitor.calibrate`` derives thresholds from the baseline itself
by splitting it into two halves and measuring how much the statistics move
when nothing has drifted, then applying a safety multiplier with floors so a
degenerate baseline cannot produce a zero threshold.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Sequence

Vector = Sequence[float]


def centroid(vectors: Sequence[Vector]) -> list[float]:
    if not vectors:
        raise ValueError("centroid of an empty window is undefined")
    dims = len(vectors[0])
    if any(len(v) != dims for v in vectors):
        raise ValueError("all vectors must share one dimensionality")
    return [statistics.fmean(v[d] for v in vectors) for d in range(dims)]


def cosine_centroid_shift(baseline: Sequence[Vector],
                          current: Sequence[Vector]) -> float:
    """Delta-mu from the chapter: 1 - cosine similarity of the centroids."""
    mu_r, mu_w = centroid(baseline), centroid(current)
    norm_r = math.sqrt(sum(x * x for x in mu_r))
    norm_w = math.sqrt(sum(x * x for x in mu_w))
    if norm_r == 0.0 or norm_w == 0.0:
        raise ValueError("centroid shift undefined for a zero centroid")
    cosine = sum(a * b for a, b in zip(mu_r, mu_w)) / (norm_r * norm_w)
    return 1.0 - max(-1.0, min(1.0, cosine))


def ks_statistic(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D: max gap between the two ECDFs."""
    if not sample_a or not sample_b:
        raise ValueError("KS statistic needs two non-empty samples")
    a, b = sorted(sample_a), sorted(sample_b)
    i = j = 0
    d_max = 0.0
    # Walk the pooled order statistics, advancing both ECDFs past ties
    # together so D is evaluated at the right-continuous step points.
    while i < len(a) or j < len(b):
        pivot = min(a[i] if i < len(a) else math.inf,
                    b[j] if j < len(b) else math.inf)
        while i < len(a) and a[i] <= pivot:
            i += 1
        while j < len(b) and b[j] <= pivot:
            j += 1
        d_max = max(d_max, abs(i / len(a) - j / len(b)))
    return d_max


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_values[int(pos)]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def population_stability_index(baseline: Sequence[float],
                               current: Sequence[float],
                               bins: int = 10) -> float:
    """PSI of ``current`` against ``baseline`` over baseline-quantile bins.

    PSI = sum_bins (actual% - expected%) * ln(actual% / expected%), with a
    small floor on bin shares so empty bins stay finite instead of
    exploding the logarithm.
    """
    if not baseline or not current:
        raise ValueError("PSI needs two non-empty samples")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    ordered = sorted(baseline)
    edges = sorted({_quantile(ordered, i / bins) for i in range(1, bins)})

    def shares(sample: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for value in sample:
            bucket = 0
            while bucket < len(edges) and value > edges[bucket]:
                bucket += 1
            counts[bucket] += 1
        return [max(c / len(sample), 1e-4) for c in counts]

    expected, actual = shares(baseline), shares(current)
    return sum((a - e) * math.log(a / e) for e, a in zip(expected, actual))


@dataclass(frozen=True)
class DriftReport:
    centroid_shift: float
    max_ks: float
    mean_ks: float
    max_psi: float
    mean_psi: float
    alert: bool
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DriftThresholds:
    centroid_shift: float
    max_ks: float
    max_psi: float


class DriftMonitor:
    """Compare embedding windows against a fixed baseline window."""

    def __init__(self, baseline: Sequence[Vector],
                 thresholds: DriftThresholds | None = None) -> None:
        if len(baseline) < 4:
            raise ValueError("baseline window needs at least 4 vectors")
        self._baseline = [list(v) for v in baseline]
        self._dims = len(self._baseline[0])
        centroid(self._baseline)  # validates uniform dimensionality
        self.thresholds = thresholds or self.calibrate()

    def calibrate(self, multiplier: float = 3.0) -> DriftThresholds:
        """Thresholds from baseline self-variation (even/odd split halves).

        Measuring the statistics between two halves of the baseline gives
        the no-drift scale for THIS corpus; floors keep thresholds usable
        when the baseline halves happen to agree almost perfectly.
        """
        half_a = self._baseline[0::2]
        half_b = self._baseline[1::2]
        shift = cosine_centroid_shift(half_a, half_b)
        ks = max(
            ks_statistic([v[d] for v in half_a], [v[d] for v in half_b])
            for d in range(self._dims)
        )
        psi = max(
            population_stability_index([v[d] for v in half_a],
                                       [v[d] for v in half_b])
            for d in range(self._dims)
        )
        return DriftThresholds(
            centroid_shift=max(shift * multiplier, 0.01),
            max_ks=max(ks * multiplier, 0.20),
            max_psi=max(psi * multiplier, 0.10),
        )

    def evaluate(self, current: Sequence[Vector]) -> DriftReport:
        if not current:
            raise ValueError("current window is empty")
        if any(len(v) != self._dims for v in current):
            raise ValueError("current vectors must match baseline dimensionality")
        shift = cosine_centroid_shift(self._baseline, current)
        ks_values = [
            ks_statistic([v[d] for v in self._baseline], [v[d] for v in current])
            for d in range(self._dims)
        ]
        psi_values = [
            population_stability_index([v[d] for v in self._baseline],
                                       [v[d] for v in current])
            for d in range(self._dims)
        ]
        reasons = []
        if shift > self.thresholds.centroid_shift:
            reasons.append(
                f"centroid shift {shift:.4f} > {self.thresholds.centroid_shift:.4f}")
        if max(ks_values) > self.thresholds.max_ks:
            reasons.append(
                f"max KS {max(ks_values):.3f} > {self.thresholds.max_ks:.3f}")
        if max(psi_values) > self.thresholds.max_psi:
            reasons.append(
                f"max PSI {max(psi_values):.3f} > {self.thresholds.max_psi:.3f}")
        return DriftReport(
            centroid_shift=shift,
            max_ks=max(ks_values),
            mean_ks=statistics.fmean(ks_values),
            max_psi=max(psi_values),
            mean_psi=statistics.fmean(psi_values),
            alert=bool(reasons),
            reasons=reasons,
        )
