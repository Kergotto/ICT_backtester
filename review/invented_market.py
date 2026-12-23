# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Invented mechanical trades with every entry fact, to check the search for new rules before real trades are used.

Facts are related to each other as in a real market (both indices share the day, volatility and distance from the
high drift slowly). Results have no link to any fact unless one is planted.
"""

from typing import Dict

import numpy as np

from review.entry_facts import FACTS
from review.finder import Table
from review.invented import DAYS, N_PURE, SAME_DAY_SAME_RESULT, _draw

PLANTS = ("none", "one", "two", "changing")
_C = {f.id: k for k, f in enumerate(FACTS)}


def _slow(rng: np.random.Generator, n: int, memory: float) -> np.ndarray:
    x, e = np.empty(n), rng.normal(size=n) * np.sqrt(1 - memory ** 2)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = memory * x[i - 1] + e[i]
    return x


def market(seed: int, plant: str = "none", effect: float = 0.0) -> Table:
    """effect: R per trade by which the planted trades are worse than the others (the overall average stays 0).

    one: a late run ("already ran the trade's way in the last 30 minutes"), all years.
    two: a large range since the open and a gap in the trade's direction, all years.
    changing: a late run until the end of 2024, a far target since then (the market changed)."""
    if plant not in PLANTS:
        raise ValueError(plant)
    rng = np.random.default_rng(seed)
    n_days = len(DAYS)
    slots = np.sort(rng.choice(2 * n_days, N_PURE, replace=False))
    d, nq = slots // 2, slots % 2 == 1
    n = len(slots)
    sign = np.where(rng.random(n) < 0.55, 1.0, -1.0)
    vol, high = _slow(rng, n_days, 0.99), _slow(rng, n_days, 0.99)
    trend, gap, move, run = _slow(rng, n_days, 0.95), rng.normal(size=n_days), rng.normal(size=n_days), rng.normal(size=n_days)
    own = lambda: rng.normal(size=n)  # noqa: E731
    yes = lambda p: (rng.random(n) < p).astype(float)  # noqa: E731
    liq = rng.integers(0, 3, n)
    moved = sign * move[d] + 0.4 * own()
    v: Dict[str, np.ndarray] = {
        "typical_range_bp": np.exp(0.4 * vol[d]) * np.where(nq, 85.0, 60.0),
        "stop_in_typical": np.exp(-0.4 * vol[d] + 0.1 * own()),
        "move_since_open": moved, "other_index_move": sign * move[d] + 0.4 * own(),
        "last_30m_move": 0.6 * moved + 0.8 * (sign * run[d] + 0.4 * own()),
        "range_since_open": np.abs(moved) + np.exp(0.3 * own()),
        "overnight_gap": sign * gap[d], "trend_20": sign * trend[d], "below_high": np.exp(high[d]),
        "minutes_from_open": rng.integers(10, 61, n).astype(float), "planned_rr": rng.uniform(1.4, 4.0, n),
        "is_nq": nq.astype(float), "is_long": (sign > 0).astype(float), "setup_smt_reversal_model": yes(0.4),
        "liq_high": (liq == 2).astype(float), "liq_low": (liq == 0).astype(float),
        "sweep_with": yes(0.5), "sweep_against": yes(0.4), "smt_with": yes(0.5), "smt_against": yes(0.2),
        "prev_day_with": yes(0.35), "prev_day_against": yes(0.45), "news_today": (rng.random(n_days) < 0.35)[d].astype(float),
    }
    facts = np.column_stack([v[f.id] for f in FACTS])
    same = (rng.random(n_days) < SAME_DAY_SAME_RESULT)[d]
    r = np.where(same, _draw(rng, n_days)[d], _draw(rng, n))
    days = np.array(DAYS)[d]
    if plant != "none":
        def top(fact: str, share: float = 1 / 3) -> np.ndarray:
            x = facts[:, _C[fact]]
            return x > np.where(nq, np.quantile(x[nq], 1 - share), np.quantile(x[~nq], 1 - share))
        if plant == "one":
            bad = top("last_30m_move")
        elif plant == "two":
            bad = top("range_since_open", 0.5) & top("overnight_gap", 0.5)
        else:
            bad = np.where(days < "2025-01-01", top("last_30m_move"), top("planned_rr"))
        r = r - effect * bad + effect * bad.mean()
    return Table(days, nq, r, facts)
