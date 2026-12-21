# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for tools/ml_filter.py: entry-time features (no lookahead), folds, random filters, pre-registration."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools import ml_filter as ml

ROOT = Path(__file__).resolve().parents[1]


def _bars(n_days: int = 70, seed: int = 0) -> pd.DataFrame:
    """Random-walk 1m bars 08:00-16:59 NY on weekdays."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days)
    idx = []
    for d in days:
        idx.extend(pd.date_range(d + pd.Timedelta(hours=8), d + pd.Timedelta(hours=16, minutes=59), freq="1min"))
    idx = pd.DatetimeIndex(idx).tz_localize("America/New_York")
    close = 5000 + np.cumsum(rng.normal(0, 1, len(idx)))
    open_ = np.r_[close[0], close[:-1]]
    hi = np.maximum(open_, close) + rng.random(len(idx))
    lo = np.minimum(open_, close) - rng.random(len(idx))
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": 1.0}, index=idx)


def _entry(df: pd.DataFrame, day_offset: int = -5, hhmm: str = "10:05") -> pd.Timestamp:
    day = df.index.normalize().unique()[day_offset]
    h, m = map(int, hhmm.split(":"))
    return day + pd.Timedelta(hours=h, minutes=m)


def test_market_features_ignore_entry_bar_and_future():
    df = _bars()
    et = _entry(df)
    base = ml.MarketBars(df).features(et.isoformat(), "LONG", 5000.0, 4990.0)
    assert all(np.isfinite(v) for v in base.values())
    future = df.index >= et
    df2 = df.copy()
    df2.loc[future, ["open", "high", "low", "close"]] *= 3.0     # wreck the entry bar and everything after
    again = ml.MarketBars(df2).features(et.isoformat(), "LONG", 5000.0, 4990.0)
    assert again == pytest.approx(base, nan_ok=True)


def test_market_features_values():
    df = _bars()
    et = _entry(df)
    mb = ml.MarketBars(df)
    f = mb.features(et.isoformat(), "LONG", 5000.0, 4990.0)
    day = et.tz_localize(None).normalize()
    typ = mb.days.at[day, "typical"]
    before = df[df.index < et]
    today = before[before.index >= et.normalize() + pd.Timedelta(hours=9, minutes=30)]
    assert f["move_since_open"] == pytest.approx((today["close"].iloc[-1] - today["open"].iloc[0]) / typ)
    assert f["range_since_open"] == pytest.approx((today["high"].max() - today["low"].min()) / typ)
    assert f["stop_in_typical"] == pytest.approx(10.0 / typ)
    assert f["below_high"] == pytest.approx((before["high"].max() - before["close"].iloc[-1]) / typ)
    assert f["minutes_from_open"] == 35
    short = mb.features(et.isoformat(), "SHORT", 5000.0, 5010.0)
    assert short["move_since_open"] == pytest.approx(-f["move_since_open"])
    assert short["overnight_gap"] == pytest.approx(-f["overnight_gap"])
    assert short["trend_20"] == pytest.approx(-f["trend_20"])


def test_typical_range_uses_earlier_days_only():
    df = _bars()
    et = _entry(df)
    day = et.tz_localize(None).normalize()
    today = (df.index.tz_localize(None).normalize() == day)
    df2 = df.copy()
    df2.loc[today, ["high"]] += 500.0                         # a huge first hour today
    assert ml.MarketBars(df2).days.at[day, "typical"] == ml.MarketBars(df).days.at[day, "typical"]


def test_plan_features_direction_aware():
    meta = {"grade": "A+", "score": 9, "target_tier": 2, "planned_rr": 2.5, "retracement_type": "5M_FVG_RETRACE",
            "liquidity_already_taken": "MEDIUM", "ssl_swept": True, "bsl_swept": False,
            "bullish_smt": True, "bearish_smt": False, "bisi_fvg_count": 2, "sibi_fvg_count": 0}
    long = ml.plan_features({"symbol": "NQ", "direction": "LONG", "meta": meta, "partial_targets": [{}]})
    short = ml.plan_features({"symbol": "ES", "direction": "SHORT", "meta": meta, "partial_targets": []})
    assert long["sweep_with"] == 1 and long["smt_with"] == 1 and long["fvg_with"] == 2
    assert short["sweep_against"] == 1 and short["smt_against"] == 1 and short["fvg_against"] == 2
    assert long["grade"] == 3 and long["liq_taken"] == 1 and long["n_partials"] == 1 and long["is_nq"] == 1
    assert long["setup_5m_fvg_retrace"] == 1 and sum(long[f"setup_{s.lower()}"] for s in ml.SETUP_TYPES) == 1
    assert set(long) == set(ml.PLAN_COLS)


def test_cv_folds_expanding_and_ordered():
    folds = ml.cv_folds(60, 6)
    assert len(folds) == 5
    for k, (tr, va) in enumerate(folds, start=1):
        assert tr[0] == 0 and tr[-1] + 1 == va[0]           # validation always after training
        assert len(tr) == 10 * k and len(va) == 10


def test_random_filter_p():
    r = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert ml.random_filter_p(r, 2, 5.5, runs=2000) < 0.1      # best pair of 15 -> about 1/15
    assert ml.random_filter_p(np.ones(10), 5, 1.0, runs=500) == 1.0
    assert ml.random_filter_p(r, 0, 0.0) is None
    assert ml.random_filter_p(r, 3, 4.0, runs=1000) == ml.random_filter_p(r, 3, 4.0, runs=1000)


def test_choose_param_prefers_simpler_on_ties(monkeypatch):
    X = np.zeros((60, 2))
    y = np.r_[np.zeros(30, int), np.ones(30, int)][np.random.default_rng(1).permutation(60)]
    param, scores = ml.choose_param("logistic", X, y)        # constant features: every C scores the same
    assert param == ml.C_GRID[0] and len(scores) == len(ml.C_GRID)


def test_prereg_document_matches_code():
    text = (ROOT / "docs" / "ml_filter_prereg.md").read_text(encoding="utf-8")
    rule = re.search(r"\*\*PASS only if (.+?)\*\*", text, re.S).group(1)
    assert ml.TEST[0] in rule and ml.TEST[1] in rule and "p < 0.05" in rule and "10,000" in rule
    assert f"{ml.TRAIN[0]} to {ml.TRAIN[1]}" in text
    assert "{" + ", ".join(str(c) for c in ml.C_GRID) + "}" in text
    assert "{" + ", ".join(str(t) for t in ml.TREES_GRID) + "}" in text
    assert f"{ml.CV_BLOCKS} equal blocks" in text and ml.PASS_P == 0.05 and ml.RANDOM_FILTERS == 10_000
    assert ml.PRIMARY == ("pure", "logistic")
