# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Walk-forward tables with commission and whole days. Invented prices and trades only."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from tools import walk_forward as wf
from tools import walk_forward_tables as wt
from tools.oos_random_test import Bars, window_bars_by_day


def _t(day, r, sym="ES", direction="LONG", stop=4.0, qty=2.0, entry=100.0, **more):
    risk = stop * wt.POINT_VALUE[sym] * qty
    return {"symbol": sym, "entry_time": f"{day}T10:00:00-05:00", "exit_time": f"{day}T11:00:00-05:00", "direction": direction,
            "entry_price": entry, "stop_loss": entry - stop, "final_stop_loss": entry - stop, "take_profit": entry + 2 * stop,
            "partial_targets": [], "quantity": qty, "commission": 4.0 * qty, "net_pnl": r * risk - 4.0 * qty,
            "r_multiple": r, "exit_reason": "X", **more}


# --- commission

def test_commission_in_r_by_hand():
    es, nq = _t("2024-01-02", 1.0), _t("2024-01-02", -1.0, "NQ", stop=40.0, qty=1.0)
    assert wt.cost_r(es) == pytest.approx(4 / 200) and wt.cost_r(nq) == pytest.approx(4 / 800)
    assert wt.net_r(es) == pytest.approx(0.98) and wt.net_r(nq) == pytest.approx(-1.005)
    wt.check_r([es, nq])
    with pytest.raises(SystemExit, match="1 trades"):
        wt.check_r([es, {**nq, "net_pnl": 0.0}])


# --- whole days

def test_both_indices_of_a_day_are_one_unit():
    rows = [_t("2024-01-02", 1.02), _t("2024-01-02", 0.5 + 4 / 80, "NQ"), _t("2024-01-03", -1.0 + 0.02)]
    assert np.allclose(wt.day_table(rows), [[1.5, 2], [-1.0, 1]])
    s = wt.day_stats(rows, boot=200)
    assert (s["trades"], s["days"]) == (3, 2) and s["avg_r"] == pytest.approx(0.5 / 3)


def test_day_error_equals_the_usual_one_with_one_trade_a_day_and_grows_when_a_day_moves_together():
    rng = np.random.default_rng(1)
    days = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=300)]
    r = rng.normal(size=300)
    single = [_t(d, x) for d, x in zip(days, r)]
    s = wt.day_stats(single, boot=4000)
    assert s["se"] == pytest.approx(np.std(r, ddof=1) / math.sqrt(300))
    assert (s["hi"] - s["lo"]) / 2 / 1.96 == pytest.approx(s["se"], rel=0.06)
    twice = wt.day_stats(single + [_t(d, x, "NQ") for d, x in zip(days, r)], boot=200)
    assert twice["se"] == pytest.approx(s["se"], rel=1e-9)          # copies of the same day add no information


def test_paired_difference():
    a = [_t(f"2024-01-{d:02d}", 0.1 * d) for d in range(1, 21)]
    b = [_t(f"2024-01-{d:02d}", 0.1 * d - 0.3) for d in range(1, 21)]
    p = wt.paired(a, b, boot=500)
    assert p["days"] == 20 and p["diff"] == pytest.approx(0.3) and p["lo"] == pytest.approx(0.3) and p["hi"] == pytest.approx(0.3)
    assert wt.paired(a, a + [_t("2024-02-01", 5.0)], boot=200)["days"] == 21


# --- random entries

def _market(seed=0, n_days=60):
    """ES and NQ with exactly the same prices, one strong direction a day."""
    rng, idx, close = np.random.default_rng(seed), [], []
    for d in pd.bdate_range("2024-01-02", periods=n_days):
        idx += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=40), periods=120, freq="1min", tz="America/New_York"))
        close += list(100 + rng.choice([-1, 1]) * np.arange(120) * 0.5)
    c = np.array(close)
    df = pd.DataFrame({"high": c + 0.1, "low": c - 0.1, "close": c}, index=pd.DatetimeIndex(idx))
    bars = {s: Bars(df, 0.25) for s in ("ES", "NQ")}
    t0, t1 = pd.Timestamp("09:40").time(), pd.Timestamp("10:30").time()
    windows = {s: window_bars_by_day(b, t0, t1) for s, b in bars.items()}
    return bars, windows, sorted(windows["ES"])


def _runs(rows, seed=3, runs=1500):
    bars, windows, days = _market()
    return wt.shared_day_runs(rows, windows, bars, days, runs, np.random.default_rng(seed))


def test_shared_days_keep_what_two_indices_do_together():
    days = _market()[2][:20]
    same = [_t(d, 0.0, s) for d in days for s in ("ES", "NQ")]
    apart = [_t(d, 0.0, s) for d, s in zip(_market()[2][:40], ["ES", "NQ"] * 20)]
    opposite = [_t(d, 0.0, s, "LONG" if s == "ES" else "SHORT") for d in days for s in ("ES", "NQ")]
    # identical markets: two trades of a day are one trade, so the spread is about sqrt(2) wider
    assert _runs(same).std() / _runs(apart).std() == pytest.approx(math.sqrt(2), rel=0.12)
    # opposite trades of one day cancel out instead: the direction between them is kept
    assert _runs(opposite).std() < 0.5 * _runs(apart).std()


def test_shared_day_runs_are_repeatable_and_need_enough_days():
    rows = [_t(d, 0.0) for d in _market()[2]]
    assert np.array_equal(_runs(rows, runs=50), _runs(rows, runs=50))
    with pytest.raises(ValueError, match="only 60 days"):
        _runs(rows + [_t("2025-01-02", 0.0)], runs=5)


def test_independent_average_draws_like_the_registered_test(monkeypatch):
    bars, windows, days = _market()
    rows = [_t(d, 0.0) for d in days[:30]]
    monkeypatch.setattr("run_config.build_strategy", lambda *a: _Strategy)
    old = wf.random_p_value(rows, "pure", ["2024"], bars, 400, np.random.default_rng(9))[0]
    new = wt.independent_average(rows, windows["ES"], bars["ES"], days, 400, np.random.default_rng(9))
    assert new == pytest.approx(old, abs=1e-12)
    with pytest.raises(ValueError, match="only 60 days"):
        wt.independent_average(rows * 3, windows["ES"], bars["ES"], days, 2, np.random.default_rng(9))


class _Strategy:
    entry_start_time, entry_end_time = pd.Timestamp("09:40").time(), pd.Timestamp("10:30").time()

    class experience_config:
        enable_fomc_day_filter = enable_bank_holiday_filter = False


# --- tables

def _saved():
    """Every set of both variants with invented trades, and the matching part of the registered report."""
    rng, res = np.random.default_rng(5), {}
    for v in wf.TUNED:
        for k, ps in enumerate(wf.param_sets(v)):
            res[wf.set_label(v, ps)] = [_t(str(d.date()), float(r), s, variant=v) for y in range(2022, 2027) for s in ("ES", "NQ")
                                        for d, r in zip(pd.bdate_range(f"{y}-01-05", periods=40), rng.normal(0.01 * k, 1, 40))]
    report = {"variants": {}}
    for v in wf.TUNED:
        windows = [{"test_year": y, "train_years": wf.train_years(y), "chosen": wf.choose(res, v, wf.train_years(y))[0]} for y in wf.TEST_YEARS]
        joined = [t for w in windows for t in res[w["chosen"]] if wf.year_of(t) == w["test_year"]]
        frozen = [t for t in res[wf.frozen_label(v)] if wf.year_of(t) in wf.TEST_YEARS]
        report["variants"][v] = {"windows": windows, **{k: {"trades": len(r), "avg_r": wf.avg_r(r), "random_avg_r": -0.01, "p_value": 0.4}
                                                        for k, r in (("joined", joined), ("frozen_joined", frozen))}}
        report["variants"][v]["joined"]["p_holm"] = 1.0
    return res, report


def test_tables_from_invented_results():
    res, report = _saved()
    cells = {f"{y} {s}": -0.02 for y in wf.TEST_YEARS for s in ("ES", "NQ")}
    randoms = {(v, n): {"shared": [-1.0, 0.0, 9.0], "cells": cells} for v in wf.TUNED for n in wt.VERSIONS}
    d = json.loads(json.dumps(wt.build(res, report, randoms)))
    m = d["variants"]["pure"]["main"]["frozen"]
    rows = wt.versions(res, "pure", report)["frozen"]
    cost = np.mean([wt.cost_r(t) for t in rows])
    assert m["avg_r"] == pytest.approx(wf.avg_r(rows) - cost) and m["random_avg_r"] == pytest.approx(-0.01 - cost)
    assert (m["trades"], m["days"], m["both_index_days"]) == (240, 120, 120)
    assert m["p_shared_day"] == (1 + sum(x >= wf.avg_r(rows) for x in (-1.0, 0.0, 9.0))) / 4 and m["mde_adjusted"] > m["mde"] > 0
    assert len(m["cells"]) == 12 and sum(c["trades"] for c in m["cells"] if c["symbol"] != "ES+NQ" and c["year"] != "all") == 240
    whole = m["cells"][-1]
    assert (whole["year"], whole["symbol"], whole["avg_r"]) == ("all", "ES+NQ", m["avg_r"])
    assert m["dd_pct_one_account"] > m["dd_pct"] > 0 and m["dd_usd"] > 0
    out = wt.text(d)
    assert f"{m['dd_pct_one_account']:.1f}% of one $100,000 account" in out
    assert "outside the registered plan" in out and "Training windows overlap" in out and "nan" not in out


def test_trades_must_belong_to_the_report():
    res, report = _saved()
    report["variants"]["pure"]["joined"]["avg_r"] += 0.001
    with pytest.raises(SystemExit, match="do not belong"):
        wt.versions(res, "pure", report)


def test_edge_of_the_grid():
    assert wt.edges("pure", {"min_rr": 1.90, "max_rr": 4.50, "min_tp1_rr": 0.80}) == ["min_rr 1.90", "max_rr 4.50"]
    assert wt.edges("exp_fixed_sl", {"min_rr": 1.65, "max_rr": 3.85, "min_tp1_rr": 1.00}) == ["min_tp1_rr 1.00"]
    assert wt.edges("pure", wf.FROZEN) == []
