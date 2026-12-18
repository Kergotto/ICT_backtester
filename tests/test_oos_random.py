# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The matched random-entry simulator follows the broker's fill rules."""

import numpy as np
import pandas as pd
import pytest

from tools.oos_random_test import Bars, simulate, window_bars_by_day

TICK = 0.25


def _bars(rows):
    idx = pd.date_range("2024-03-04 09:40", periods=len(rows), freq="1min", tz="America/New_York")
    return Bars(pd.DataFrame(rows, columns=["high", "low", "close"], index=idx), TICK)


def _one(bars, long=True, risk=4.0, partials=(), tp=8.0, entry=0):
    k = max(1, len(partials))
    pd_ = np.full((1, k), np.inf)
    pw = np.zeros((1, k))
    for q, (d, w) in enumerate(partials):
        pd_[0, q], pw[0, q] = d, w
    return float(simulate(bars, np.array([entry]), np.array([long]), np.array([risk]), pd_, pw, np.array([tp]))[0])


def test_long_target():
    # fill = 100.25; TP = 108.25. The entry bar's own range never counts.
    b = _bars([(200, 0, 100), (105, 99, 104), (109, 103, 108)])
    assert _one(b) == pytest.approx(8.0 / 4.0)


def test_stop_checked_first_and_slipped():
    b = _bars([(100, 100, 100), (110, 95, 100)])
    assert _one(b) == pytest.approx(-(4.0 + TICK) / 4.0)


def test_partial_then_stop():
    b = _bars([(100, 100, 100), (103, 99, 102), (102, 95, 96)])
    r = _one(b, partials=[(2.0, 0.5)])
    assert r == pytest.approx((0.5 * 2.0 + 0.5 * -(4.0 + TICK)) / 4.0)


def test_partial_on_the_stop_bar_is_not_taken():
    b = _bars([(100, 100, 100), (103, 95, 100)])
    assert _one(b, partials=[(2.0, 0.5)]) == pytest.approx(-(4.0 + TICK) / 4.0)


def test_partial_and_target_same_bar():
    b = _bars([(100, 100, 100), (109, 99, 108)])
    assert _one(b, partials=[(2.0, 0.3), (5.0, 0.3)]) == pytest.approx((0.3 * 2 + 0.3 * 5 + 0.4 * 8) / 4.0)


def test_short_and_end_of_data():
    b = _bars([(100, 100, 100), (101, 98, 99), (100, 97, 98)])
    # short fill = 99.75, no stop (103.75) or target (91.75) -> closed at the last close 98
    assert _one(b, long=False) == pytest.approx((99.75 - 98.0) / 4.0)


def test_window_bars_by_day():
    idx = pd.date_range("2024-03-04 09:00", "2024-03-04 11:00", freq="1min", tz="America/New_York")
    b = Bars(pd.DataFrame({"high": 1.0, "low": 1.0, "close": 1.0}, index=idx), TICK)
    import datetime as dt
    win = window_bars_by_day(b, dt.time(9, 40), dt.time(10, 30))
    first, count = win["2024-03-04"]
    assert b.ts[first].strftime("%H:%M") == "09:40" and count == 51
