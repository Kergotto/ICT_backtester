# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Trades on candles. Invented prices only."""

import copy

import pandas as pd
import pytest

from tools import trade_chart as tc

T0 = pd.Timestamp("2025-03-04 09:00", tz="America/New_York")


def _at(minute):
    return T0 + pd.Timedelta(minutes=minute)


def _bars(closes):
    """One candle a minute from 09:00, each opening at the previous close, with wicks of half a point."""
    c = pd.Series(closes, index=pd.date_range(T0, periods=len(closes), freq="min"), dtype=float)
    o = c.shift(fill_value=closes[0])
    both = pd.concat([o, c], axis=1)
    return pd.DataFrame({"open": o, "high": both.max(axis=1) + 0.5, "low": both.min(axis=1) - 0.5, "close": c})


BARS = _bars([100.0] * 50 + [102, 104, 106, 108, 110, 108, 106] + [106.0] * 30)     # minute 50 = 09:50, the top is 09:54
LONG = {
    "variant": "x", "variant_name": "Test", "symbol": "ES", "direction": "LONG", "entry_time": _at(49).isoformat(),
    "exit_time": _at(56).isoformat(), "entry_price": 100.25, "exit_price": 106.75, "stop_loss": 96.0, "final_stop_loss": 107.0,
    "take_profit": 120.0, "partial_targets": [{"price": 105.0, "weight": 0.5, "label": "TP1"}], "exit_reason": "BE_TRAILED_SL",
    "r_multiple": 1.32,
    "meta": {"management_summary": "TP1 hit @ 105.00 at 09:52 (cut 50%, +1.12R) -> Changed SL 96.00 -> 103.00 [below 09:51 low @ 103.50] at 09:53 "
                                   "-> Changed SL 103.00 -> 107.00 at 09:54 -> Stopped out (50% rem) at changed SL @ 106.75 at 09:56 -> BE (made $1 / +1.32R)"},
}


def _changed(**kw):
    t = copy.deepcopy(LONG)
    t.update(kw)
    return t


def test_steps_are_read_with_their_times():
    ev = tc.events(LONG, BARS)
    assert ev.partials == [(_at(52), 105.0)]
    assert ev.stops == [(_at(53), 103.0), (_at(54), 107.0)]
    tc.check(LONG, BARS, ev)


def test_a_trade_without_steps():
    t = _changed(exit_time=_at(54).isoformat(), exit_price=110.0, take_profit=110.0, exit_reason="TAKE_PROFIT", final_stop_loss=96.0, meta={})
    ev = tc.events(t, BARS)
    assert ev == tc.Events([], [])
    tc.check(t, BARS, ev)


@pytest.mark.parametrize("change, message", [
    ({"entry_price": 101.0}, "one tick"),
    ({"entry_time": "2025-03-05T09:49:00-05:00"}, "missing"),
    ({"exit_price": 107.0}, "another time or price"),
    ({"take_profit": 109.0}, "another time or price"),                         # reached at 09:54, two minutes before the saved exit
    ({"final_stop_loss": 108.0}, "last stop"),
])
def test_a_trade_that_does_not_fit_the_candles_is_refused(change, message):
    t = _changed(**change)
    with pytest.raises(tc.DoesNotFit, match=message):
        tc.check(t, BARS, tc.events(LONG, BARS))


def test_a_target_reached_earlier_than_saved_is_refused():
    with pytest.raises(tc.DoesNotFit, match="first reached"):
        tc.check(LONG, BARS, tc.Events([(_at(53), 105.0)], []))


def test_the_day_of_a_partial_exit_in_a_trade_held_for_days():
    flat, day = [100.0] * 1440, 1440
    bars = _bars(flat + flat[:52] + [96.0] + [96.0] * 20)                       # 09:52 comes twice, only the second reaches 97
    t = _changed(direction="SHORT", exit_time=_at(day + 60).isoformat(), meta={"management_summary": "TP1 hit @ 97.00 at 09:52 (cut 50%, +1R)"})
    assert tc.events(t, bars).partials == [(_at(day + 52), 97.0)]


def test_long_trades_get_larger_candles():
    bars = _bars([100.0] * 700)
    assert tc.candle_minutes(_changed(exit_time=_at(100).isoformat()), bars) == 1
    assert tc.candle_minutes(_changed(exit_time=_at(300).isoformat()), bars) == 5
    big = tc.candles(BARS, 5)
    assert big.loc[_at(50)].tolist() == [100.0, 110.5, 99.5, 110.0]


def test_places_on_the_axis():
    big = tc.candles(BARS, 5)
    assert tc.place(BARS, 1, _at(49), 1) == pytest.approx(49.5)                 # an entry sits at the close of its candle
    assert tc.place(BARS, 1, _at(56), 0.5) == pytest.approx(56)
    assert tc.place(big, 5, _at(54), 1) == pytest.approx(10.5)


def test_labels_keep_their_order_and_distance():
    at = tc.spread([10.0, 10.0, 10.5, 30.0], 2.0)
    assert at[3] == 30.0
    ordered = sorted(at[:3])
    assert at[:3] == ordered and [b - a for a, b in zip(ordered, ordered[1:])] == pytest.approx([2.0, 2.0])
    assert sum(at[:3]) == pytest.approx(30.5)


@pytest.mark.parametrize("lang", ["uk", "en"])
def test_draws_a_picture(tmp_path, lang):
    assert tc.WORDS["uk"].keys() == tc.WORDS["en"].keys()
    tc.draw(LONG, BARS, lang, tmp_path / "x.png")
    assert (tmp_path / "x.png").read_bytes()[:4] == b"\x89PNG"


def test_nothing_is_drawn_for_a_trade_that_does_not_fit(tmp_path):
    with pytest.raises(tc.DoesNotFit):
        tc.draw(_changed(entry_price=101.0), BARS, "uk", tmp_path / "x.png")
    assert not (tmp_path / "x.png").exists()
