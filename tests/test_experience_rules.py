# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only

import pandas as pd

from domain.liquidity import LiquidityPool
from engine.event_bus import _drop_redundant_revived_pools
from strategies.experience import ExperienceConfig, ICTExperienceLayer

TZ = "America/New_York"
NOW = pd.Timestamp("2026-10-09 10:12", tz=TZ)


def _smt(time_str, tier, liq_time=None):
    return {
        "type": "Bullish_SMT",
        "time": pd.Timestamp(time_str, tz=TZ),
        "swept_level": 30995.5,
        "sweep_asset": "NQ",
        "timeframe": "5min",
        "swept_liq_tier": tier,
        "swept_liq_time": pd.Timestamp(liq_time, tz=TZ) if liq_time else None,
    }


def test_no_retrace_rule_ignores_proper_retracements():
    layer = ICTExperienceLayer(ExperienceConfig.full())
    assert layer.evaluate_no_retrace_smt_quality("5M_FVG_RETRACE", [], NOW) is None


def test_no_retrace_rule_disabled_in_pure_strategy():
    layer = ICTExperienceLayer(ExperienceConfig.pure_strategy())
    assert layer.evaluate_no_retrace_smt_quality("1M_COUNTER_BOS_ONLY", [], NOW) is None


def test_no_retrace_rule_rejects_post_open_15m_liquidity():
    layer = ICTExperienceLayer(ExperienceConfig.full())
    ok, msg = layer.evaluate_no_retrace_smt_quality(
        "1M_COUNTER_BOS_ONLY", [_smt("2026-10-09 10:10", "15min", "2026-10-09 09:45")], NOW
    )
    assert not ok and "Grade B" in msg


def test_no_retrace_rule_accepts_pre_open_15m_liquidity():
    layer = ICTExperienceLayer(ExperienceConfig.full())
    ok, _ = layer.evaluate_no_retrace_smt_quality(
        "1M_COUNTER_BOS_ONLY", [_smt("2026-10-09 10:10", "15min", "2026-10-09 08:45")], NOW
    )
    assert ok


def test_no_retrace_rule_accepts_session_liquidity_but_not_premarket_smt():
    layer = ICTExperienceLayer(ExperienceConfig.full())
    ok, _ = layer.evaluate_no_retrace_smt_quality(
        "1M_COUNTER_BOS_ONLY", [_smt("2026-10-09 09:50", "SESSION")], NOW
    )
    assert ok
    # A pre-market HTF SMT only strengthens bias; it never justifies the exception.
    ok, _ = layer.evaluate_no_retrace_smt_quality(
        "1M_COUNTER_BOS_ONLY", [_smt("2026-10-09 05:00", "1h")], NOW
    )
    assert not ok


def _entry(price, created, revived, first_touch=None):
    pool = LiquidityPool(
        pool_type="BSL", lower_bound=price - 0.25, upper_bound=price + 0.25,
        creation_time=pd.Timestamp(created, tz=TZ), touches=1, source="Structural",
    )
    return {
        "pool": pool, "pool_type": "BSL", "price": price, "timeframe": "15min",
        "revived_after_taken": revived,
        "first_touch_time": pd.Timestamp(first_touch, tz=TZ) if first_touch else None,
    }


def test_revived_pool_dropped_only_when_same_candle_liquidity_exists():
    same_candle = _entry(30085.75, "2026-10-16 09:00", revived=False)
    revived_dup = _entry(30085.5, "2026-10-16 09:00", revived=True)
    revived_unique = _entry(7845.125, "2026-10-09 09:00", revived=True)
    other_candle = _entry(7844.0, "2026-10-09 09:30", revived=False)
    out = _drop_redundant_revived_pools([same_candle, revived_dup, revived_unique, other_candle], 6.0)
    assert revived_dup not in out
    assert revived_unique in out and same_candle in out and other_candle in out
