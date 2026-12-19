# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Volatility scaling: the typical first-hour range (no lookahead) and the scaled point values."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.session_stats import first_hour_ranges, per_bar_typical_range, typical_first_hour_range
from run_config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from strategies.experience import ExperienceConfig
from strategies.ict_multi_tf import ICTMultiTimeframeStrategy


def _days(ranges, start="2026-03-02"):
    """1m bars 09:00-11:00 NY on consecutive weekdays; day k's 09:30-10:30 range = ranges[k]."""
    frames = []
    for day, rng in zip(pd.bdate_range(start, periods=len(ranges)), ranges):
        idx = pd.date_range(day + pd.Timedelta(hours=9), day + pd.Timedelta(hours=11), freq="1min",
                            inclusive="left", tz="America/New_York")
        high = np.full(len(idx), 100.0 + rng / 2)
        low = np.full(len(idx), 100.0 - rng / 2)
        outside = (idx.time < pd.Timestamp("09:30").time()) | (idx.time > pd.Timestamp("10:29").time())
        high[outside] = 100.0 + 5 * rng      # wider moves outside the first hour must not count
        low[outside] = 100.0 - 5 * rng
        frames.append(pd.DataFrame({"open": 100.0, "high": high, "low": low, "close": 100.0}, index=idx))
    return pd.concat(frames)


def test_first_hour_range_uses_only_0930_to_1030():
    r = first_hour_ranges(_days([10.0, 20.0, 30.0]))
    assert list(r) == [10.0, 20.0, 30.0]


def test_typical_range_is_the_median_of_earlier_days_only():
    df = _days([10.0, 20.0, 30.0, 40.0, 50.0])
    t = typical_first_hour_range(df, days=3, min_days=1)
    assert np.isnan(t.iloc[0])                 # nothing before the first day
    assert t.iloc[1] == 10.0
    assert t.iloc[3] == 20.0                   # median of 10, 20, 30
    assert t.iloc[4] == 30.0                   # median of 20, 30, 40 (day 0 dropped)


def test_today_cannot_change_todays_value():
    a = typical_first_hour_range(_days([10.0, 20.0, 30.0, 40.0]), days=3, min_days=1)
    b = typical_first_hour_range(_days([10.0, 20.0, 30.0, 400.0]), days=3, min_days=1)
    assert a.iloc[3] == b.iloc[3]


def test_per_bar_values_come_from_the_lookback_and_need_min_days():
    full = _days([10.0] * 25 + [30.0, 30.0])
    run = full[full.index >= full.index[-1].normalize()]            # the run is only the last day
    per_bar = per_bar_typical_range(run, full, days=60)
    assert len(per_bar) == len(run) and np.all(per_bar == 10.0)     # median of 25 x 10 and 1 x 30
    short = per_bar_typical_range(run, full.iloc[-3 * 120:], days=60)
    assert np.all(np.isnan(short))                                  # fewer than 20 earlier days


def _strategy(days=60, ref=30.62):
    return ICTMultiTimeframeStrategy(stop_loss_points=5.5, vol_scaling_days=days, vol_reference_range=ref,
                                     experience_config=ExperienceConfig.full())


def test_point_scale_follows_the_typical_range():
    s = _strategy()
    assert s.apply_point_scale(15.31) == pytest.approx(0.5)
    assert s.stop_loss_points == pytest.approx(2.75)
    assert s.experience.point_scale == pytest.approx(0.5)
    assert s.apply_point_scale(None) == 1.0 and s.stop_loss_points == 5.5


def test_off_means_exactly_unchanged():
    s = ICTMultiTimeframeStrategy(stop_loss_points=5.5)
    assert s.typical_first_hour_range_days is None
    assert s.apply_point_scale(15.31) == 1.0
    assert s.stop_loss_points == 5.5 and s.experience.point_scale == 1.0


def test_nq_stop_cap_scales():
    s = ICTMultiTimeframeStrategy(stop_loss_points=42.0, vol_scaling_days=60, vol_reference_range=212.62)
    s.apply_point_scale(106.31)
    p = s.experience.get_stop_loss_parameters("NQ", "LONG", "FVG", 3, s.stop_loss_points, 0.5)
    assert p["max_valid_sl"] == pytest.approx(51.0)                 # max(21 x 1.6, 102 x 0.5)


def test_scaling_needs_a_reference():
    with pytest.raises(ValueError):
        ICTMultiTimeframeStrategy(vol_scaling_days=60)
    with pytest.raises(ValueError):
        ICTMultiTimeframeStrategy(vol_scaling_days=0, vol_reference_range=30.0)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "cfg.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_config_rejects_bad_vol_settings(tmp_path):
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    for bad in ("0", "1.5", "true"):
        with pytest.raises(ConfigError, match="vol_scaling_days"):
            load_config(_write(tmp_path, text.replace("vol_scaling_days = 60", f"vol_scaling_days = {bad}")))
    no_ref = text.replace("first_hour_reference_range = 212.62\n", "").replace("first_hour_reference_range = 212.62\r\n", "")
    with pytest.raises(ConfigError, match="first_hour_reference_range"):
        load_config(_write(tmp_path, no_ref))
    with pytest.raises(ConfigError, match="first_hour_reference_range"):
        load_config(_write(tmp_path, text.replace("first_hour_reference_range = 212.62", "first_hour_reference_range = -1")))
