# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the single-TP exit (variant "ICT_Strategy+Exp (Single TP1)")."""

import copy

from strategies.ict_multi_tf import ICTMultiTimeframeStrategy


def _plan(full_rr, partial_rrs):
    return {
        "price": 100.0 + full_rr,
        "rr": full_rr,
        "target_type": "1H_POOL @ full",
        "tier": 1,
        "priority": 1,
        "partial_targets": [
            {"label": f"TP{i + 1}", "price": 100.0 + rr, "rr": rr, "weight": 0.3,
             "target_type": f"15MIN_POOL @ tp{i + 1}", "tier": 2, "hit": False}
            for i, rr in enumerate(partial_rrs)
        ],
    }


def test_off_by_default():
    assert ICTMultiTimeframeStrategy().single_tp_min_rr is None


def test_takes_tp1_as_the_only_target():
    s = ICTMultiTimeframeStrategy(single_tp_min_rr=1.1)
    plan = _plan(3.0, [1.3, 2.0])
    before = copy.deepcopy(plan)
    single, msg = s._single_tp_target(plan)
    assert msg == ""
    assert (single["price"], single["rr"], single["target_type"]) == (101.3, 1.3, "15MIN_POOL @ tp1")
    assert single["partial_targets"] == [] and single["single_tp_source"] == "TP1"
    assert plan == before  # the original plan is not modified


def test_tp1_is_the_nearest_partial_and_the_minimum_is_inclusive():
    s = ICTMultiTimeframeStrategy(single_tp_min_rr=1.1)
    single, _ = s._single_tp_target(_plan(3.0, [2.0, 1.1]))
    assert single["rr"] == 1.1


def test_skips_when_tp1_is_too_close():
    s = ICTMultiTimeframeStrategy(single_tp_min_rr=1.1)
    single, msg = s._single_tp_target(_plan(3.0, [0.9, 2.0]))
    assert single is None
    assert "0.90R" in msg and "1.10R" in msg and "TP1" in msg


def test_single_target_plan_uses_its_only_target():
    s = ICTMultiTimeframeStrategy(single_tp_min_rr=1.1)
    single, _ = s._single_tp_target(_plan(1.8, []))
    assert (single["price"], single["rr"], single["single_tp_source"]) == (101.8, 1.8, "only target")
    single, msg = s._single_tp_target(_plan(1.0, []))
    assert single is None and "only target" in msg
