# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""How much the session usually moves: the typical NY first-hour range, from earlier days only.

Used by the volatility-scaled strategy variant: the strategy's fixed point values (stop cap,
minimum stop, exhaustion leg, ATH distance) were tuned in one month; scaling them by
"typical range now / typical range in that month" keeps their meaning when the market moves
more or less. Zero lookahead: the value for a day uses only days strictly before it.
"""
from __future__ import annotations

from datetime import time
from typing import Optional

import numpy as np
import pandas as pd

FIRST_HOUR_START = time(9, 30)
FIRST_HOUR_LAST_BAR = time(10, 29)   # 1m bars are labelled by their open: 10:29 covers 10:29-10:30


def first_hour_ranges(df_1m: pd.DataFrame) -> pd.Series:
    """High - low of the 09:30-10:30 NY bars, one value per day (naive date index)."""
    if df_1m is None or df_1m.empty:
        return pd.Series(dtype=float)
    idx = df_1m.index
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York")
    local = idx.tz_localize(None) if idx.tz is not None else idx
    tod = local.time
    mask = (tod >= FIRST_HOUR_START) & (tod <= FIRST_HOUR_LAST_BAR)
    if not mask.any():
        return pd.Series(dtype=float)
    hi = pd.Series(df_1m["high"].to_numpy()[mask], index=local[mask].normalize())
    lo = pd.Series(df_1m["low"].to_numpy()[mask], index=local[mask].normalize())
    return (hi.groupby(level=0).max() - lo.groupby(level=0).min()).astype(float)


def typical_first_hour_range(df_1m: pd.DataFrame, days: int, min_days: Optional[int] = None) -> pd.Series:
    """Median first-hour range of the previous `days` sessions, indexed by the day it is used on.

    The value for day D is the median over the `days` sessions strictly before D, so it is known
    before D's open. Days with fewer than `min_days` earlier sessions get NaN.
    """
    if days < 1:
        raise ValueError("days must be >= 1")
    min_days = min(days, 20) if min_days is None else int(min_days)
    rng = first_hour_ranges(df_1m)
    return rng.rolling(days, min_periods=min_days).median().shift(1)


def per_bar_typical_range(df_primary: pd.DataFrame, history_1m: Optional[pd.DataFrame], days: int) -> np.ndarray:
    """The typical first-hour range for every bar of `df_primary` (NaN where unknown).

    `history_1m` is the 1m data including the look-back before the run (the engine's
    `_htf_lookback_df`); each bar gets the value of its own NY calendar day, built from
    earlier days only.
    """
    src = history_1m if history_1m is not None and not history_1m.empty else df_primary
    typical = typical_first_hour_range(src, days)
    idx = df_primary.index
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return typical.reindex(idx.normalize()).to_numpy(dtype=float)
