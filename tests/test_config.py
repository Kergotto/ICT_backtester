# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for run_config.py and config/default.toml (the golden-baseline settings)."""

from datetime import time
from pathlib import Path

import pandas as pd
import pytest

from run_config import (
    DEFAULT_CONFIG_PATH,
    VARIANT_KEYS,
    ConfigError,
    build_baselines,
    build_engine,
    build_experience_config,
    build_strategy,
    drop_bad_ticks,
    load_config,
)
from strategies.base import BuyAndHoldStrategy, RandomEntryStrategy
from strategies.experience import ExperienceConfig

DEFAULT_TEXT = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_default_config_matches_the_golden_baseline_settings():
    """The values main.py hardcoded before the config file existed (do not change casually:
    the golden snapshot was recorded with exactly these)."""
    cfg = load_config()
    assert cfg.start_date == "2026-09-29"
    assert cfg.end_date == "2026-10-27 17:00:00"
    assert cfg.focus_dates == (
        "2026-10-01", "2026-10-02", "2026-10-06", "2026-10-08", "2026-10-13",
        "2026-10-14", "2026-10-16", "2026-10-21", "2026-10-26",
    )
    assert dict(cfg.engine) == {
        "initial_capital": 100000.0, "commission_per_contract": 2.0,
        "slippage_ticks": 1, "swing_confirmation_bars": 2,
    }
    assert cfg.symbols["ES"].default_sl_points == 5.5 and cfg.symbols["ES"].bad_tick_range == 40.0
    assert cfg.symbols["NQ"].default_sl_points == 42.0 and cfg.symbols["NQ"].bad_tick_range == 150.0

    expected_grades = {"pure": ("B", False, False), "exp_fixed_sl": ("A", True, False),
                       "exp_single_tp": ("A", True, False), "exp_vol_scaled": ("A", True, False),
                       "allow_grade_b": ("B", True, True), "grade_a_only": ("A", True, True)}
    for key in VARIANT_KEYS:
        for sym, sl in (("ES", 5.5), ("NQ", 42.0)):
            s = build_strategy(cfg, key, sym)
            grade, partials, trailing = expected_grades[key]
            assert (s.min_grade, s.enable_partials, s.enable_trailing_sl) == (grade, partials, trailing)
            assert s.stop_loss_points == sl
            assert (s.reward_risk_ratio, s.min_rr, s.min_tp1_rr, s.max_rr) == (2.0, 1.65, 0.80, 3.85)
            assert (s.partial_cut_pct, s.risk_per_trade_pct, s.use_dynamic_sizing) == (0.30, 0.01, True)
            assert (s.sl_mode, s.require_killzone, s.max_trades_per_day) == ("tight_1m", True, 1)
            assert (s.entry_start_time, s.entry_end_time) == (time(9, 40), time(10, 30))
            assert s.single_tp_min_rr == (1.1 if key == "exp_single_tp" else None)
            assert s.typical_first_hour_range_days == (60 if key == "exp_vol_scaled" else None)
            assert s.vol_reference_range == {"ES": 30.62, "NQ": 212.62}[sym]
            assert s.point_scale == 1.0

    assert build_strategy(cfg, "pure", "ES").experience_config == ExperienceConfig.pure_strategy()
    for key in ("exp_fixed_sl", "exp_single_tp", "exp_vol_scaled", "allow_grade_b", "grade_a_only"):
        assert build_strategy(cfg, key, "NQ").experience_config == ExperienceConfig.full()

    names = [cfg.variants[k].name for k in VARIANT_KEYS]
    assert names == ["ICT_PureStrategy (Fixed SL)", "ICT_Strategy+Exp (Fixed SL)",
                     "ICT_Strategy+Exp (Single TP1)", "ICT_Strategy+Exp (Vol-Scaled)",
                     "ICT_Strategy (Allow Grade B)", "ICT_Strategy (Grade A/A+ Only)"]


def test_single_tp_min_rr_must_be_positive(tmp_path):
    for bad in ("0", "-1.1", "true", '"1.1"'):
        text = DEFAULT_TEXT.replace("single_tp_min_rr = 1.1", f"single_tp_min_rr = {bad}")
        with pytest.raises(ConfigError, match="single_tp_min_rr"):
            load_config(_write(tmp_path, text))


def test_variant_legend_names_every_row_with_real_values():
    import main

    cfg = load_config()
    names = ["BuyAndHoldBaseline", "RandomEntryBaseline"] + [cfg.variants[k].name for k in VARIANT_KEYS]
    legend = dict(main.variant_legend(cfg, names + names))  # duplicates (ES + NQ rows) listed once
    assert len(main.variant_legend(cfg, names + names)) == len(names)
    assert "5% chance per bar, seed 42" in legend["RandomEntryBaseline"]
    assert "between 1.65R and 3.85R" in legend["ICT_PureStrategy (Fixed SL)"]
    assert "under 1.1R" in legend["ICT_Strategy+Exp (Single TP1)"]
    assert "previous 60 sessions" in legend["ICT_Strategy+Exp (Vol-Scaled)"]
    assert all("{" not in d and d != "(no description)" for d in legend.values())


def test_baselines_and_engine_from_config():
    cfg = load_config()
    bh, rnd = build_baselines(cfg, "NQ")
    assert isinstance(bh, BuyAndHoldStrategy) and bh.quantity == 1
    assert isinstance(rnd, RandomEntryStrategy)
    assert (rnd.stop_loss_points, rnd.take_profit_points, rnd.entry_probability, rnd.quantity) == (42.0, 84.0, 0.05, 1)
    eng = build_engine(cfg, "ES")
    assert eng.symbol == "ES"


def test_unknown_key_is_rejected(tmp_path):
    text = DEFAULT_TEXT.replace("min_rr = 1.65", "min_rr = 1.65\nmin_rrr = 1.70")
    with pytest.raises(ConfigError, match="min_rrr"):
        load_config(_write(tmp_path, text))
    text = DEFAULT_TEXT.replace("enable_grading = true", "enable_gradng = true")
    with pytest.raises(ConfigError, match="enable_gradng"):
        load_config(_write(tmp_path, text))


def test_tag_only_news_category_cannot_be_blocked(tmp_path):
    text = DEFAULT_TEXT.replace("blocked_news_categories = []", 'blocked_news_categories = ["TRUMP_SPEECH"]')
    with pytest.raises(ConfigError, match="TRUMP_SPEECH"):
        load_config(_write(tmp_path, text))


def test_calendar_and_per_variant_overrides(tmp_path):
    text = (
        DEFAULT_TEXT
        .replace("fomc_day_filter = true", "fomc_day_filter = false")
        .replace("blocked_news_categories = []", 'blocked_news_categories = ["CPI", "NFP"]')
        .replace(
            '[variants.allow_grade_b]\nname = "ICT_Strategy (Allow Grade B)"',
            '[variants.allow_grade_b]\nname = "ICT_Strategy (Allow Grade B)"\nmin_rr = 2.0\n'
            "experience_overrides = { enable_two_sided_session_filter = false, bank_holiday_filter = false }",
        )
    )
    cfg = load_config(_write(tmp_path, text))
    a_only = build_experience_config(cfg, "grade_a_only")
    assert a_only.enable_fomc_day_filter is False
    assert a_only.blocked_news_categories == ("CPI", "NFP")
    assert a_only.enable_bank_holiday_filter is True
    b = build_strategy(cfg, "allow_grade_b", "ES")
    assert b.min_rr == 2.0 and build_strategy(cfg, "grade_a_only", "ES").min_rr == 1.65
    assert b.experience_config.enable_two_sided_session_filter is False
    assert b.experience_config.enable_bank_holiday_filter is False
    # Pure stays unfiltered whatever [calendar] says.
    pure = build_experience_config(cfg, "pure")
    assert pure == ExperienceConfig.pure_strategy()


def test_entry_time_must_be_a_toml_time(tmp_path):
    text = DEFAULT_TEXT.replace("entry_start_time = 09:40:00", 'entry_start_time = "09:40"')
    with pytest.raises(ConfigError, match="entry_start_time"):
        load_config(_write(tmp_path, text))


def test_drop_bad_ticks_uses_symbol_threshold():
    cfg = load_config()
    idx = pd.date_range("2026-10-01 09:30", periods=3, freq="1min", tz="America/New_York")
    df = pd.DataFrame({"open": 1.0, "high": [10.0, 50.0, 200.0], "low": [0.0, 0.0, 0.0], "close": 1.0}, index=idx)
    object.__setattr__(df, "_htf_lookback_df", df.copy())
    es = drop_bad_ticks(cfg, "ES", df)
    nq = drop_bad_ticks(cfg, "NQ", df)
    assert list(es["high"]) == [10.0] and list(es._htf_lookback_df["high"]) == [10.0]
    assert list(nq["high"]) == [10.0, 50.0] and list(nq._htf_lookback_df["high"]) == [10.0, 50.0]
