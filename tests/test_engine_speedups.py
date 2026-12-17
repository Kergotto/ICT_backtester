# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The Stage 3 speed-up helpers must return exactly what the code they replaced returned."""
import numpy as np
import pandas as pd
import pytest

from engine.event_bus import (
    BacktestEngine,
    BarContext,
    _HistoryPrefix,
    _ListPrefix,
    _index_to_ns,
    history_rows,
    swings_since,
)

NY = "America/New_York"


def _swings(n: int = 40):
    t0 = pd.Timestamp("2026-10-01 09:00", tz=NY)
    return [
        {"type": "SwingHigh" if k % 2 else "SwingLow", "time": t0 + pd.Timedelta(minutes=3 * k), "price": 100.0 + k}
        for k in range(n)
    ]


def _ctx(df: pd.DataFrame, end: int, sorted_flag: bool) -> BarContext:
    row = df.iloc[end - 1]
    ctx = BarContext(
        symbol="ES", timestamp=df.index[end - 1], bar_index=end - 1,
        open=row["open"], high=row["high"], low=row["low"], close=row["close"], volume=0.0,
        history_df=_HistoryPrefix(df, end),
    )
    ctx.history_sorted = sorted_flag
    return ctx


def test_list_prefix_behaves_like_list_prefix():
    items = _swings()
    for end in (0, 1, 5, 40):
        view, ref = _ListPrefix(items, end), items[:end]
        assert len(view) == len(ref) and bool(view) == bool(ref)
        assert list(view) == ref
        for sl in (slice(-4, None), slice(None, 3), slice(2, -1), slice(None, None, 2), slice(-100, 100), slice(5, 2)):
            assert view[sl] == ref[sl]
        for k in range(-end, end):
            assert view[k] is ref[k]
        with pytest.raises(IndexError):
            view[end]
        with pytest.raises(IndexError):
            view[-end - 1]


def test_swings_since_keeps_every_match():
    items = _swings()
    times_ns = [s["time"].value for s in items]
    for end in (0, 7, 40):
        view = _ListPrefix(items, end, times_ns)
        for t_lo in (items[0]["time"] - pd.Timedelta(hours=1), items[10]["time"], items[10]["time"] + pd.Timedelta(seconds=30),
                     items[-1]["time"] + pd.Timedelta(hours=1)):
            want_ge = [s for s in items[:end] if s["time"] >= t_lo]
            want_gt = [s for s in items[:end] if s["time"] > t_lo]
            assert [s for s in swings_since(view, t_lo) if s["time"] >= t_lo] == want_ge
            assert [s for s in swings_since(view, t_lo) if s["time"] > t_lo] == want_gt
            # Plain lists (hand-built contexts) are returned unchanged.
            assert swings_since(items[:end], t_lo) == items[:end]


def test_history_rows_matches_boolean_masks():
    idx = pd.date_range("2026-10-01 09:00", periods=120, freq="1min", tz=NY)
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}, index=idx)
    ctx_fast, ctx_mask = _ctx(df, 100, True), _ctx(df, 100, False)
    hist = df.iloc[:100]
    probes = [None, idx[0] - pd.Timedelta(minutes=5), idx[10], idx[10] + pd.Timedelta(seconds=20), idx[99], idx[110]]
    for lo in probes:
        for hi in probes:
            for lo_inc in (True, False):
                for hi_inc in (True, False):
                    mask = np.ones(len(hist), dtype=bool)
                    if lo is not None:
                        mask &= (hist.index >= lo) if lo_inc else (hist.index > lo)
                    if hi is not None:
                        mask &= (hist.index <= hi) if hi_inc else (hist.index < hi)
                    want = hist[mask]
                    for ctx in (ctx_fast, ctx_mask):
                        got = history_rows(ctx, lo=lo, hi=hi, lo_inclusive=lo_inc, hi_inclusive=hi_inc)
                        pd.testing.assert_frame_equal(got, want)


def _resolution_full_mask(pool_type, price, start_idx, times, highs, lows, closes):
    if start_idx >= len(times):
        return None, None
    if pool_type == "BSL":
        mask = (highs[start_idx:] > price) | (closes[start_idx:] > price)
        if not mask.any():
            return None, None
        k = start_idx + int(np.argmax(mask))
        return ("BREAK" if closes[k] > price else "SWEEP"), times[k]
    mask = (lows[start_idx:] < price) | (closes[start_idx:] < price)
    if not mask.any():
        return None, None
    k = start_idx + int(np.argmax(mask))
    return ("BREAK" if closes[k] < price else "SWEEP"), times[k]


def test_chunked_pool_resolution_matches_full_mask():
    rng = np.random.default_rng(7)
    n = 20_000  # several 2048/8192 chunks
    times = pd.date_range("2026-01-01", periods=n, freq="1min", tz=NY)
    closes = 5000 + np.cumsum(rng.normal(0, 1.0, n))
    highs = closes + rng.uniform(0, 2, n)
    lows = closes - rng.uniform(0, 2, n)
    times_ns = _index_to_ns(times)  # as the engine passes it (date_range may be in microseconds)
    for _ in range(300):
        start = int(rng.integers(0, n))
        p_type = "BSL" if rng.random() < 0.5 else "SSL"
        price = float(closes[start] + rng.normal(0, 40))
        want = _resolution_full_mask(p_type, price, start + 1, times, highs, lows, closes)
        got = BacktestEngine._compute_1m_pool_resolution(
            p_type, price, times[start], times, highs, lows, closes, times_1m_ns=times_ns
        )
        assert got == want
