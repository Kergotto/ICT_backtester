# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for tools/oos_stats.py (confidence intervals, MDE, multiple-comparison corrections)."""

import math

import numpy as np
import pytest

from tools.oos_stats import bh, bootstrap_ci, build, holm, mde, mean_ci


def test_mean_ci_matches_formula():
    r = [1.0, -1.0, 2.0, -1.0, 0.5]
    ci = mean_ci(r)
    a = np.array(r)
    se = a.std(ddof=1) / math.sqrt(a.size)
    assert ci["mean"] == pytest.approx(a.mean())
    assert ci["se"] == pytest.approx(se)
    assert ci["lo"] == pytest.approx(a.mean() - 1.959964 * se, abs=1e-6)
    assert ci["hi"] == pytest.approx(a.mean() + 1.959964 * se, abs=1e-6)


def test_bootstrap_ci_is_reproducible_and_close_to_normal():
    rng = np.random.default_rng(0)
    r = rng.normal(0.1, 1.0, 2000)
    a = bootstrap_ci(r, 4000, seed=42)
    assert a == bootstrap_ci(r, 4000, seed=42)
    ci = mean_ci(r)
    assert a[0] == pytest.approx(ci["lo"], abs=0.01)
    assert a[1] == pytest.approx(ci["hi"], abs=0.01)


def test_mde_standard_values():
    # one-sided alpha 0.05, power 0.80 -> 1.6449 + 0.8416 = 2.4865 standard errors
    assert mde(1.0) == pytest.approx(2.4865, abs=1e-4)
    assert mde(0.1, alpha=0.05 / 6) == pytest.approx((2.3940 + 0.8416) * 0.1, abs=1e-4)


def test_holm_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bh_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted asc 0.005,0.01,0.03,0.04 -> *4/1,*4/2,*4/3,*4/4 = 0.02,0.02,0.04,0.04
    assert bh(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_corrections_never_lower_p_and_cap_at_one():
    p = [0.9, 0.5, 0.2, 0.7]
    for adj in (holm(p), bh(p)):
        assert all(a >= b - 1e-12 for a, b in zip(adj, p))
        assert all(a <= 1.0 for a in adj)


def _t(variant, sym, r):
    return {"variant": variant, "variant_name": variant.upper(), "symbol": sym, "r_multiple": r}


def test_build_rows_families_and_excess():
    trades = [_t("a", "ES", 1.0), _t("a", "ES", -1.0), _t("a", "NQ", 0.5), _t("a", "NQ", -0.5),
              _t("b", "ES", 0.2), _t("b", "NQ", -0.2), _t("b", "NQ", 0.4)]
    calib = [_t("a", "ES", 2.0), _t("a", "ES", 1.0)]
    rnd = [{"variant": v, "symbol": s, "random_avg_r": -0.1, "p_value": p}
           for v, s, p in (("a", "ES", 0.2), ("a", "NQ", 0.3), ("a", "ES+NQ", 0.25),
                           ("b", "ES", 0.4), ("b", "NQ", 0.6), ("b", "ES+NQ", 0.5))]
    rep = build(trades, calib, rnd, boot=200, seed=1)
    assert rep["primary_tests"] == 2
    rows = {(x["variant"], x["symbol"]): x for x in rep["rows"]}
    assert rows[("a", "ES+NQ")]["n"] == 4
    assert rows[("a", "ES")]["excess"] == pytest.approx(0.0 + 0.1)
    assert rows[("a", "ES+NQ")]["p_holm_primary"] == pytest.approx(0.5)
    assert "p_holm_primary" not in rows[("a", "ES")]
    assert rows[("b", "NQ")]["p_holm_full"] >= rows[("b", "NQ")]["p_value"]
    assert rows[("a", "ES")]["calibration"]["n"] == 2
    assert "calibration" not in rows[("b", "ES")]


def test_build_without_random_results():
    rep = build([_t("a", "ES", 1.0), _t("a", "ES", 0.0)], [], None, boot=100, seed=1)
    assert rep["primary_tests"] == 0
    assert all(x["p_value"] is None for x in rep["rows"])
