# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Split trades in two groups by one fact known at entry.

Numeric facts are cut at the median of EARLIER days' trades of the same index, so a trade never
helps to choose its own side, and "high volatility" does not simply mean "NQ". The facts come from
tools/ml_filter.py (`feature_table`), which reads only bars before the entry bar.
"""

import math
from bisect import bisect_left, insort
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from review.findings import Comparison
from review.stats import day

MIN_HISTORY = 60                           # earlier trades of the index needed before a median is used
WINDOW_MIDDLE = 35.0                       # minutes from 09:30: the middle of the 09:40-10:30 entry window
LIQ_HIGH = 2.0

Row = Dict[str, Any]                       # entry_time, symbol, r_multiple and the facts


@dataclass(frozen=True)
class Condition:
    id: str
    fact: str
    first: Optional[Callable[[float], bool]] = None    # True -> first group; None -> cut at the earlier median
    low_first: bool = False                            # median cut: the first group is the low side


CONDITIONS: Tuple[Condition, ...] = (
    Condition("nq_or_es", "is_nq", lambda v: v == 1),
    Condition("long_or_short", "is_long", lambda v: v == 1),
    Condition("reversal_or_continuation", "setup_smt_reversal_model", lambda v: v == 1),
    Condition("with_or_against_trend", "trend_20", lambda v: v > 0),
    Condition("high_or_low_volatility", "typical_range_bp"),
    Condition("near_or_far_from_high", "below_high", low_first=True),
    Condition("gap_for_or_against", "overnight_gap", lambda v: v > 0),
    Condition("liquidity_taken_high_or_not", "liq_taken", lambda v: v == LIQ_HIGH),
    Condition("early_or_late_entry", "minutes_from_open", lambda v: v < WINDOW_MIDDLE),
    Condition("high_or_low_planned_rr", "planned_rr"),
)


def _known(v: Any) -> bool:
    return v is not None and math.isfinite(v)


def earlier_median(rows: Sequence[Row], fact: str) -> Callable[[str, str], Optional[float]]:
    """(index, day) -> median of the fact over that index's trades on earlier days, or None if too few."""
    days: Dict[str, List[str]] = {}
    medians: Dict[str, List[Optional[float]]] = {}     # medians[s][n]: median of the first n trades
    seen: Dict[str, List[float]] = {}
    for r in sorted(rows, key=day):
        if not _known(r[fact]):
            continue
        s = r["symbol"]
        values = seen.setdefault(s, [])
        days.setdefault(s, []).append(day(r))
        insort(values, r[fact])
        n = len(values)
        middle = (values[(n - 1) // 2] + values[n // 2]) / 2
        medians.setdefault(s, [None]).append(middle if n >= MIN_HISTORY else None)

    def cut(symbol: str, d: str) -> Optional[float]:
        return medians[symbol][bisect_left(days[symbol], d)] if symbol in days else None
    return cut


def split(rows: Sequence[Row], c: Condition, cut_from: Optional[Sequence[Row]] = None) -> Tuple[List[Row], List[Row]]:
    """The two groups. Trades whose fact (or median) is unknown, or equal to the cut, are left out.
    `cut_from`: the trades that set the medians (default: the same trades)."""
    cut = earlier_median(rows if cut_from is None else cut_from, c.fact) if c.first is None else None
    a: List[Row] = []
    b: List[Row] = []
    for r in rows:
        v = r[c.fact]
        if not _known(v):
            continue
        if cut is None:
            side = c.first(v)
        else:
            m = cut(r["symbol"], day(r))
            if m is None or v == m:
                continue
            side = (v < m) if c.low_first else (v > m)
        (a if side else b).append(r)
    return a, b


def comparisons(rows: Sequence[Row], cut_from: Optional[Sequence[Row]] = None) -> List[Comparison]:
    return [Comparison(c.id, "condition", *split(rows, c, cut_from)) for c in CONDITIONS]


def ml_result_opened(marker: Path) -> bool:
    """The conditions use the same facts as the ML filter, whose result is still sealed. The marker file
    is made by hand once that result has been opened."""
    return marker.exists()
