# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The facts new rules may be built from: known before the entry bar, each with a trading idea behind it.

The ideas come from the trader's own rules (how far price already ran, liquidity taken, agreement of ES and NQ,
trend, volatility, target distance, time, news). The strategy's own grade is left out, because it already mixes
several of them, and so is the weekday, because no idea stands behind it.
Most facts come from tools/ml_filter.py (`feature_table`); `extra_facts` adds a few it does not have.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

NAN = float("nan")
RUN_MINUTES = 30


@dataclass(frozen=True)
class Fact:
    id: str
    low: str                               # words for the low side of a number, or for "no"
    high: str                              # words for the high side, or for "yes"
    number: bool = False
    read: Optional[Callable[[Dict[str, Any]], float]] = None

    def value(self, row: Dict[str, Any]) -> float:
        v = self.read(row) if self.read else row[self.id]
        return NAN if v is None else float(v)


def _is(column: str, wanted: float) -> Callable[[Dict[str, Any]], float]:
    def read(row: Dict[str, Any]) -> float:
        v = row[column]
        return NAN if v is None or v != v else float(v == wanted)
    return read


FACTS: Tuple[Fact, ...] = (
    Fact("typical_range_bp", "the market has been quiet", "the market has been volatile", True),
    Fact("stop_in_typical", "the stop is tight for this market", "the stop is wide for this market", True),
    Fact("move_since_open", "price has moved against the trade since the open", "price has already run the trade's way since the open", True),
    Fact("last_30m_move", "the last 30 minutes went against the trade", "the last 30 minutes already ran the trade's way", True),
    Fact("range_since_open", "the range since the open is small", "the range since the open is large", True),
    Fact("other_index_move", "the other index has moved against the trade since the open", "the other index has moved the trade's way since the open", True),
    Fact("overnight_gap", "the overnight gap is against the trade", "the overnight gap is in the trade's direction", True),
    Fact("trend_20", "the 20-session trend is against the trade", "the 20-session trend is in the trade's direction", True),
    Fact("below_high", "price is close to its highest level", "price is far below its highest level", True),
    Fact("minutes_from_open", "the entry is early", "the entry is late", True),
    Fact("planned_rr", "the target is close", "the target is far", True),
    Fact("is_nq", "it is an ES trade", "it is an NQ trade"),
    Fact("is_long", "it is a short", "it is a long"),
    Fact("setup_smt_reversal_model", "it is a continuation entry", "it is an SMT reversal entry"),
    Fact("liq_high", "the liquidity already taken is not high", "the liquidity already taken is high", read=_is("liq_taken", 2.0)),
    Fact("liq_low", "the liquidity already taken is not low", "the liquidity already taken is low", read=_is("liq_taken", 0.0)),
    Fact("sweep_with", "no sweep supports the trade", "a sweep supports the trade"),
    Fact("sweep_against", "no sweep speaks against the trade", "a sweep speaks against the trade"),
    Fact("smt_with", "no SMT supports the trade", "an SMT supports the trade"),
    Fact("smt_against", "no SMT speaks against the trade", "an SMT speaks against the trade"),
    Fact("prev_day_with", "yesterday's low (long) or high (short) has not been taken", "yesterday's low (long) or high (short) has been taken"),
    Fact("prev_day_against", "yesterday's high (long) or low (short) has not been taken", "yesterday's high (long) or low (short) has been taken"),
    Fact("news_today", "no high-impact news is scheduled today", "high-impact news is scheduled today"),
)
EXTRA = ("last_30m_move", "other_index_move", "prev_day_with", "prev_day_against", "news_today")


def _news_today(day: str) -> float:
    """Scheduled high-impact news only. Speeches added on the day itself were not known in advance."""
    from strategies.news_calendar import news_on

    return float(any(e.impact == "High" and e.category != "TRUMP_SPEECH" for e in news_on(day)))


def extra_facts(entry_time: str, direction: str, own: Any, other: Any) -> Dict[str, float]:
    """`own` and `other` are tools.ml_filter.MarketBars of the traded index and of the other one.
    Only bars that opened before the entry bar are read."""
    et = pd.Timestamp(entry_time).tz_convert(own.tz)
    sign = 1.0 if direction == "LONG" else -1.0
    midnight = et.normalize()
    day = et.tz_localize(None).normalize()
    out = {k: NAN for k in EXTRA}
    out["news_today"] = _news_today(et.strftime("%Y-%m-%d"))
    open_ns = (midnight + pd.Timedelta(hours=9, minutes=30)).value

    if day in other.day_pos:
        typical = float(other.days.at[day, "typical"])
        i, j = (int(np.searchsorted(other.ns, t)) for t in (et.value, open_ns))
        if j < i and np.isfinite(typical) and typical > 0:
            out["other_index_move"] = sign * (other.close[i - 1] - other.open[j]) / typical

    if day not in own.day_pos:
        return out
    i = int(np.searchsorted(own.ns, et.value))
    j = int(np.searchsorted(own.ns, (et - pd.Timedelta(minutes=RUN_MINUTES)).value))
    typical = float(own.days.at[day, "typical"])
    if j < i and np.isfinite(typical) and typical > 0:
        out["last_30m_move"] = sign * (own.close[i - 1] - own.open[j]) / typical
    pos = own.day_pos[day]
    if pos >= 1:
        prev = own.day_list[pos - 1].tz_localize(own.tz)
        a, b = (int(np.searchsorted(own.ns, (prev + pd.Timedelta(hours=h, minutes=m)).value)) for h, m in ((9, 30), (16, 0)))
        if a < b < i:
            low_taken = float(own.low[b:i].min() < own.low[a:b].min())
            high_taken = float(own.high[b:i].max() > own.high[a:b].max())
            out["prev_day_with"], out["prev_day_against"] = (low_taken, high_taken) if sign > 0 else (high_taken, low_taken)
    return out
