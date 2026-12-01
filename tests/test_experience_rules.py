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


def test_weaker_index_block_rejects_sweeping_index_when_companion_leads():
    # Oct 19: ES swept London SSL while NQ held; NQ 1H/15m bullish, ES 0/3 -> long belongs on NQ.
    layer = ICTExperienceLayer(ExperienceConfig.full())
    msg = layer.check_weaker_index_smt_reversal(
        "LONG", "SMT_REVERSAL_MODEL",
        ("BEARISH", "BEARISH", "BEARISH"), ("BEARISH", "BULLISH", "BULLISH"),
        "ES", [{"sweep_asset": "ES"}],
    )
    assert msg is not None and "NQ is the leader" in msg


def test_weaker_index_block_allows_trading_the_index_that_held():
    # Oct 13: NQ swept the highs while ES held -> ES short is the SMT leader and passes.
    layer = ICTExperienceLayer(ExperienceConfig.full())
    assert layer.check_weaker_index_smt_reversal(
        "SHORT", "SMT_REVERSAL_MODEL",
        ("BULLISH", "BULLISH", "BULLISH"), ("BEARISH", "BEARISH", "BULLISH"),
        "ES", [{"sweep_asset": "NQ"}, {"sweep_asset": "NQ"}],
    ) is None
    # Non-reversal models and the pure strategy are untouched.
    assert layer.check_weaker_index_smt_reversal(
        "LONG", "5M_FVG_RETRACE",
        ("BEARISH",) * 3, ("BULLISH",) * 3, "ES", [{"sweep_asset": "ES"}],
    ) is None
    pure = ICTExperienceLayer(ExperienceConfig.pure_strategy())
    assert pure.check_weaker_index_smt_reversal(
        "LONG", "SMT_REVERSAL_MODEL",
        ("BEARISH",) * 3, ("BULLISH",) * 3, "ES", [{"sweep_asset": "ES"}],
    ) is None


def _ts(hm):
    return pd.Timestamp(f"2026-10-23 {hm}", tz=TZ)


def test_two_sided_session_allows_single_manipulation_flip():
    # Normal model: manipulation one way, then the real move (e.g. Oct 13, Sep 29).
    layer = ICTExperienceLayer(ExperienceConfig.full())
    assert layer.check_two_sided_session([(_ts("09:36"), "Bullish"), (_ts("09:50"), "Bearish")]) is None


def test_two_sided_session_rejects_repeated_flips():
    # Oct 23: bull 09:56 -> bear 10:06 -> bull 10:08 before the 10:21 long.
    layer = ICTExperienceLayer(ExperienceConfig.full())
    seq = [(_ts("09:56"), "Bullish"), (_ts("10:06"), "Bearish"), (_ts("10:08"), "Bullish"), (_ts("10:21"), "Bullish")]
    msg = layer.check_two_sided_session(seq)
    assert msg is not None and "flipped 2 times" in msg
    assert ICTExperienceLayer(ExperienceConfig.pure_strategy()).check_two_sided_session(seq) is None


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


def _plan(full_rr, partial_rrs):
    return {
        "rr": full_rr, "target_type": "SESSION_LONDON (SSL @ 7719.75)",
        "partial_targets": [
            {"label": f"TP{i + 1}", "rr": rr, "target_type": "15MIN_POOL (SSL @ 7730.00)"}
            for i, rr in enumerate(partial_rrs)
        ],
    }


def test_tp1_too_far_rejects_distant_first_partial():
    # Sep 30 ES 09:45 short: the nearest TP1 was a 15m pool at 2.37R.
    layer = ICTExperienceLayer(ExperienceConfig.full())
    msg = layer.check_tp1_too_far(_plan(3.24, [2.37]))
    assert msg is not None and "TP1 too far" in msg and "2.37R" in msg


def test_tp1_too_far_passes_near_partials_and_single_target_plans():
    layer = ICTExperienceLayer(ExperienceConfig.full())
    assert layer.check_tp1_too_far(_plan(3.23, [1.23, 1.97])) is None  # Oct 06 ES
    assert layer.check_tp1_too_far(_plan(2.32, [])) is None            # Oct 13 ES single TP
    assert ICTExperienceLayer(ExperienceConfig.pure_strategy()).check_tp1_too_far(_plan(3.24, [2.37])) is None
