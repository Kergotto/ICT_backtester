# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Difference of average R between groups of trades, with an honest standard error.

A trading day is the unit: ES and NQ move together, and two versions of a strategy share most of
their trades. Each day's influence on the difference is added up first, so trades that are the same
in both groups cancel out and trades of one day do not count as independent.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, Sequence, Tuple

import numpy as np

ALPHA = 0.05
POWER = 0.80
Trades = Sequence[Dict]                    # needs "entry_time" and "r_multiple"
_N = NormalDist()
Z_CI = _N.inv_cdf(1 - ALPHA / 2)
Z_POWER = _N.inv_cdf(POWER)
Z_ONE_SIDED = _N.inv_cdf(1 - ALPHA)

NAN = float("nan")


@dataclass(frozen=True)
class Difference:
    value: float = NAN                     # average R, first group minus second
    se: float = NAN

    @property
    def known(self) -> bool:
        return math.isfinite(self.value) and math.isfinite(self.se) and self.se > 0

    @property
    def lo(self) -> float:
        return self.value - Z_CI * self.se

    @property
    def hi(self) -> float:
        return self.value + Z_CI * self.se

    @property
    def p(self) -> float:
        """Two-sided p-value (normal approximation)."""
        return math.erfc(abs(self.value) / self.se / math.sqrt(2)) if self.known else 1.0

    @property
    def detectable(self) -> float:
        """Smallest true difference the two-sided 5% test finds with 80% probability."""
        return (Z_CI + Z_POWER) * self.se


def day(t: Dict) -> str:
    return t["entry_time"][:10]            # saved times are New York times


def contrast(parts: Sequence[Tuple[float, Trades]]) -> Difference:
    """Sum of coefficient x average R over the groups, with a day-clustered standard error."""
    if any(len(trades) == 0 for _, trades in parts):
        return Difference()
    value, days, influence = 0.0, [], []
    for coef, trades in parts:
        r = np.fromiter((t["r_multiple"] for t in trades), float, len(trades))
        mean = float(r.mean())
        value += coef * mean
        days.extend(map(day, trades))
        influence.append(coef * (r - mean) / len(r))
    codes: Dict[str, int] = {}
    index = np.fromiter((codes.setdefault(d, len(codes)) for d in days), int, len(days))
    n = len(codes)
    if n < 2:
        return Difference(value)
    per_day = np.bincount(index, weights=np.concatenate(influence), minlength=n)
    return Difference(value, math.sqrt(float(per_day @ per_day) * n / (n - 1)))


def difference(a: Trades, b: Trades) -> Difference:
    return contrast([(1.0, a), (-1.0, b)])


def years_needed(d: Difference, years_of_data: float) -> float:
    """Years of new data for a one-sided 5% test to confirm this difference with 80% probability,
    if the true size is the one measured. The size of a hand-picked finding is usually too
    optimistic, so this is a lower bound."""
    if not d.known or d.value == 0:
        return float("inf")
    return years_of_data * ((Z_ONE_SIDED + Z_POWER) * d.se / abs(d.value)) ** 2
