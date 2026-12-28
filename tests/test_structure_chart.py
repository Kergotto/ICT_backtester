# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Market structure marks on the candles. Invented prices only."""

import numpy as np
import pandas as pd
import pytest

from tools.structure_chart import LOOK_BACK, check_marks, draw_structure, structure
from tools.trade_chart import MINUTE, DoesNotFit

START = pd.Timestamp("2025-03-03 18:00", tz="America/New_York")
ENTRY = pd.Timestamp("2025-03-04 09:46", tz="America/New_York")


def _bars(seed=3):
    """A random walk in quarter points from the evening before to an hour after the entry."""
    index = pd.date_range(START, ENTRY + pd.Timedelta(hours=1), freq="min")
    rng = np.random.default_rng(seed)
    close = 5000 + np.cumsum(rng.integers(-6, 7, len(index))) * 0.25
    open_ = np.r_[5000.0, close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.25, "low": np.minimum(open_, close) - 0.25, "close": close, "volume": 1.0}, index=index)


BARS = _bars()


def _trade(**meta):
    close = float(BARS.at[ENTRY, "close"])
    return {"symbol": "ES", "variant_name": "Test", "direction": "LONG", "entry_time": ENTRY.isoformat(), "entry_price": close + 0.25,
            "stop_loss": close - 8, "take_profit": close + 16, "meta": meta}


def _gap_text(gap):
    return f"5m BISI [{gap[1]:.2f}-{gap[2]:.2f}] (formed {gap[0]:%H:%M})"


def test_candles_after_the_entry_change_nothing():
    later = BARS.copy()
    later.loc[later.index > ENTRY] += 500.0
    full = structure(BARS, ENTRY)
    assert full == structure(later, ENTRY) == structure(BARS[BARS.index <= ENTRY], ENTRY)
    assert full.swings and full.gaps and len(full.sessions) == 4


def test_an_unfinished_five_minute_candle_is_not_read():
    """At 09:46 the candle of 09:45 is still open: a jump inside it must not make a swing or a gap."""
    jump = BARS.copy()
    jump.loc[ENTRY, ["high", "close"]] += 300.0
    assert structure(jump, ENTRY).swings == structure(BARS, ENTRY).swings
    assert structure(jump, ENTRY).gaps == structure(BARS, ENTRY).gaps


def test_swings_sit_on_real_extremes():
    for at, price, high in structure(BARS, ENTRY).swings:
        assert BARS.at[at, "high" if high else "low"] == price and at + 9 * MINUTE <= ENTRY


def test_a_session_level_ends_where_price_first_goes_through_it():
    for session, high, at, price, taken in structure(BARS, ENTRY).sessions:
        assert BARS.at[at, "high" if high else "low"] == price
        after = BARS[(BARS.index >= ENTRY.replace(hour=3 if session == "Asia" else 9, minute=0)) & (BARS.index <= ENTRY)]
        through = after.index[after["high"] > price] if high else after.index[after["low"] < price]
        assert taken == (through[0] if len(through) else None)


def test_the_engines_gap_and_break_must_be_found():
    marks = structure(BARS, ENTRY)
    gap, close = marks.gaps[-1], float(BARS.at[ENTRY, "close"])
    check_marks(_trade(retracement_detail=_gap_text(gap), entry_trigger_detail=f"1m Bullish IFVG_BOS (> {close - 1:.2f}) at 09:46"), marks, BARS)
    assert marks.used_gap == gap and marks.trigger == ("BOS (IFVG)", close - 1, ENTRY)

    with pytest.raises(DoesNotFit, match="was not found"):
        check_marks(_trade(retracement_detail=_gap_text((gap[0], gap[1] + 1, gap[2] + 1))), structure(BARS, ENTRY), BARS)
    for detail in (f"1m Bullish CHoCH (> {close + 1:.2f}) at 09:46", f"1m Bullish CHoCH (> {close - 1:.2f}) at 09:50"):    # not broken; after the entry
        with pytest.raises(DoesNotFit, match="not on the candles"):
            check_marks(_trade(entry_trigger_detail=detail), structure(BARS, ENTRY), BARS)


@pytest.mark.parametrize("lang", ["uk", "en"])
def test_a_picture_is_saved(tmp_path, lang):
    pytest.importorskip("matplotlib")
    close = float(BARS.at[ENTRY, "close"])
    draw_structure(_trade(entry_trigger_detail=f"1m Bullish CHoCH (> {close - 1:.2f}) at 09:46"), BARS, lang, tmp_path / "x.png")
    assert (tmp_path / "x.png").stat().st_size > 20_000
    assert LOOK_BACK >= pd.Timedelta(days=45)
