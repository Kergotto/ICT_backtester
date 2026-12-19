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


def _filled_portfolio(with_ns: bool):
    from engine.portfolio import Portfolio

    pf = Portfolio(100_000.0)
    # Crosses the 2026-11-01 DST change in New York, so the ns -> tz conversion is tested.
    times = pd.date_range("2026-10-31 23:00", periods=50, freq="7min", tz="UTC").tz_convert(NY)
    for k, t in enumerate(times):
        pf.cash += 1.5 * k
        pf.update_mark_to_market(t, {}, t.value if with_ns else None)
    return pf


@pytest.mark.parametrize("with_ns", [True, False])
def test_equity_frame_matches_old_dict_frame(with_ns):
    pf = _filled_portfolio(with_ns)
    pf.set_last_equity_to_cash()
    old = pd.DataFrame(pf.equity_curve).set_index("timestamp")
    new = pf.equity_frame()
    pd.testing.assert_frame_equal(new, old)
    assert str(new.index.tz) == NY
    assert new.index.name == "timestamp"


def test_set_last_equity_to_cash_only_touches_last_point():
    pf = _filled_portfolio(True)
    before = pf.equity_curve
    pf.cash += 123.0
    pf.set_last_equity_to_cash()
    after = pf.equity_curve
    assert after[:-1] == before[:-1]
    assert after[-1] == {"timestamp": before[-1]["timestamp"], "cash": pf.cash, "unrealized_pnl": 0.0, "equity": pf.cash}


def test_times_list_reuses_identical_index_only():
    from domain import smt

    idx = pd.date_range("2026-10-01 09:30", periods=30, freq="1min", tz=NY)
    same_values = pd.DatetimeIndex(list(idx))
    first = smt._times_list(idx)
    assert first == list(idx)
    assert smt._times_list(idx) is first            # same object -> cached list
    other = smt._times_list(same_values)
    assert other == first and other is not first     # equal content, different object -> own list
    for k in range(smt._TIMES_LIST_CACHE_SIZE + 1):  # bounded cache: old entries are evicted
        smt._times_list(pd.date_range("2026-01-01", periods=3, freq="1D", tz=NY) + pd.Timedelta(minutes=k))
    assert len(smt._TIMES_LIST_CACHE) == smt._TIMES_LIST_CACHE_SIZE
    assert all(cached is not idx for cached, _ in smt._TIMES_LIST_CACHE)


def test_equity_frame_keeps_nanosecond_data_unit():
    # Real runs use datetime64[ns] parquet data; the fast path must give the same [ns] index.
    from engine.portfolio import Portfolio

    pf = Portfolio(50_000.0)
    idx = pd.date_range("2026-03-07 09:30", periods=20, freq="1h", tz=NY).as_unit("ns")
    for t in idx:
        pf.update_mark_to_market(t, {}, t.value)
    new = pf.equity_frame()
    pd.testing.assert_frame_equal(new, pd.DataFrame(pf.equity_curve).set_index("timestamp"))
    assert new.index.unit == "ns"


def _random_minutes(seed: int, start: str, days: int) -> pd.DataFrame:
    """1m OHLC with missing minutes and multi-hour gaps, in New York time."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 1440, freq="1min", tz=NY).as_unit("ns")
    keep = rng.random(len(idx)) > 0.15
    keep[(idx.hour >= 17) & (idx.hour < 18)] = False      # daily maintenance gap
    idx = idx[keep]
    close = 5000 + np.cumsum(rng.normal(0, 1, len(idx)))
    open_ = close + rng.normal(0, 0.5, len(idx))
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) + 0.25, "low": np.minimum(open_, close) - 0.25,
         "close": close, "volume": rng.integers(1, 100, len(idx)).astype(float)},
        index=idx,
    )


@pytest.mark.parametrize("start", ["2026-03-06 15:00", "2026-10-30 15:00", "2026-07-01 00:00"])
def test_resample_ohlc_left_matches_pandas(start):
    # Covers both DST changes (Mar 8 and Nov 1 2026) and ordinary days.
    from strategies.ict_multi_tf import _resample_ohlc_pandas, resample_ohlc_left

    df = _random_minutes(7, start, 4)
    rng = np.random.default_rng(3)
    for _ in range(60):
        a = int(rng.integers(0, len(df) - 10))
        b = int(rng.integers(a + 1, min(len(df), a + 3000)))
        sub = df.iloc[a:b]
        for tf in (5, 15, 60):
            pd.testing.assert_frame_equal(resample_ohlc_left(sub, tf), _resample_ohlc_pandas(sub, tf), check_freq=False)


def test_resample_ohlc_left_falls_back_on_nan():
    from strategies.ict_multi_tf import _resample_ohlc_pandas, resample_ohlc_left

    df = _random_minutes(11, "2026-10-01 09:00", 1).iloc[:200].copy()
    df.iloc[17, df.columns.get_loc("high")] = np.nan
    pd.testing.assert_frame_equal(resample_ohlc_left(df, 5), _resample_ohlc_pandas(df, 5))


def test_history_len_tail_rows_match_materialised_prefix():
    from engine.event_bus import history_len, history_tail

    df = _random_minutes(5, "2026-10-01 00:00", 1).iloc[:400]
    for end in (1, 3, 6, 25, 200, 400, 450):
        lazy = _ctx(df, min(end, len(df)), sorted_flag=True)
        lazy.__dict__["_history_df"] = _HistoryPrefix(df, end)
        eager = df.iloc[:end]
        assert history_len(lazy) == len(eager)
        for n in (1, 6, 30, 1000):
            pd.testing.assert_frame_equal(history_tail(lazy, n), eager.iloc[-n:])
        assert isinstance(lazy.__dict__["_history_df"], _HistoryPrefix)   # nothing materialised yet
        t = df.index
        bounds = [None, t[0] - pd.Timedelta(minutes=5), t[min(end, len(t)) - 1], t[len(t) // 2], t[-1] + pd.Timedelta(minutes=1)]
        for lo in bounds:
            for hi in bounds:
                for lo_inc in (True, False):
                    for hi_inc in (True, False):
                        mask = np.ones(len(eager), dtype=bool)
                        if lo is not None:
                            mask &= (eager.index >= lo) if lo_inc else (eager.index > lo)
                        if hi is not None:
                            mask &= (eager.index <= hi) if hi_inc else (eager.index < hi)
                        pd.testing.assert_frame_equal(history_rows(lazy, lo, hi, lo_inc, hi_inc), eager[mask])


def test_ts_to_ns_every_unit():
    from engine.event_bus import _ts_to_ns

    base = pd.Timestamp("2026-11-01 00:30:00.123456789", tz=NY)
    for unit in ("s", "ms", "us", "ns"):
        ts = base.as_unit(unit)
        assert _ts_to_ns(ts) == int(ts.as_unit("ns").value)
    assert _ts_to_ns(pd.Timestamp("2026-10-01 09:30")) == pd.Timestamp("2026-10-01 09:30").as_unit("ns").value


def test_gap_engine_open_gaps_match_full_scan():
    from domain.liquidity import GapEngine

    rng = np.random.default_rng(1)
    fast = GapEngine()
    times = pd.date_range("2026-01-02 16:00", periods=60 * 24 * 7 * 6, freq="10min", tz=NY)
    times = times[(times.dayofweek != 5)]          # no Saturday bars: Friday -> Sunday makes a gap
    price = 5000.0
    for t in times:
        price += rng.normal(0, 3)
        fast.process_candle(t, price, price + rng.normal(0, 1), price + 2, price - 2)
        assert fast.open_gaps == [g for g in fast.active_gaps if not g.is_filled]
    assert len(fast.active_gaps) >= 5 and any(g.is_filled for g in fast.active_gaps)
