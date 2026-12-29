# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared-day test of the 5-year run. Invented prices and trades only."""

import json

import numpy as np
import pandas as pd
import pytest

from run_config import VARIANT_KEYS
from tests.test_walk_forward_tables import _market, _Strategy, _t
from tools import shared_day_test as sd
from tools import walk_forward as wf
from tools import walk_forward_tables as wt


def _five(p):
    return [{"variant": v, "trades": 40, "days": 30, "avg_r_net": -0.01, "lo": -0.2, "hi": 0.2, "random_net": -0.02,
             "p_shared": x, "runs": 10} for v, x in zip(sd.NAMES, p)]


def _walk(registered=0.2, shared=0.3):
    m = {"walk-forward": {"p_registered": registered, "p_shared_day": shared}, "frozen": {"p_registered": 0.0001, "p_shared_day": 0.0001}}
    return {"variants": {v: {"main": m} for v in wf.TUNED}}


def test_every_version_is_tested_in_the_order_of_the_seeds():
    assert set(sd.NAMES) == set(VARIANT_KEYS)
    assert list(sd.NAMES) == ["pure", "exp_fixed_sl", "exp_single_tp", "exp_vol_scaled", "allow_grade_b", "grade_a_only"]
    assert sd.PARTS * sd.RUNS_PER_PART == 10_000


def test_p_value_by_hand():
    runs = np.array([-0.1, 0.0, 0.1, 0.2])
    assert sd.p_value(runs, 0.1) == 3 / 5                 # an equal run counts against the strategy
    assert sd.p_value(runs, 9.0) == 1 / 5 and sd.p_value(runs, -9.0) == 1.0


def test_holm_covers_all_eight_tests():
    reg = dict(zip(sd.NAMES, [0.005, 0.5, 0.5, 0.5, 0.5, 0.5]))
    t = sd.family(_five([0.01, 0.9, 0.9, 0.9, 0.9, 0.9]), reg, _walk())
    assert [x["test"] for x in t] == [f"5y {v}" for v in sd.NAMES] + ["wf pure", "wf exp_fixed_sl"]
    assert t[0]["holm_registered"] == pytest.approx(8 * 0.005) and t[0]["holm_shared"] == pytest.approx(8 * 0.01)
    assert t[6]["p_registered"] == 0.2 and t[6]["p_shared"] == 0.3        # never the frozen version's p
    assert all(x["holm_registered"] >= x["p_registered"] and x["holm_shared"] >= x["p_shared"] for x in t)
    with pytest.raises(SystemExit, match="7 tests"):
        sd.family(_five([0.5] * 5), reg, _walk())


def test_trades_must_be_those_of_the_registered_test():
    rows = [_t("2024-01-02", 1.0), _t("2024-01-02", -1.0, "NQ"), _t("2024-01-03", 0.3)]
    saved = {"variant": "pure", "trades": 3, "avg_r": 0.1}
    sd.check_trades(rows, saved)
    for wrong in ({**saved, "trades": 4}, {**saved, "avg_r": 0.11}):
        with pytest.raises(SystemExit, match="do not belong"):
            sd.check_trades(rows, wrong)
    with pytest.raises(SystemExit, match="more than one trade"):
        sd.check_trades([rows[0], rows[0], rows[2]], {**saved, "avg_r": 2.3 / 3})


def test_days_leave_out_the_calibration_month_and_days_the_version_never_trades(monkeypatch):
    idx = pd.DatetimeIndex([t for d in ("2022-03-11", "2022-03-14", "2023-05-03", "2024-01-15", "2026-09-28", "2026-09-29", "2026-10-30",
                                        "2026-11-02", "2026-11-06") for t in pd.date_range(f"{d} 09:40", periods=51, freq="1min", tz="America/New_York")])
    df = pd.DataFrame({"high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    bars = {s: sd_bars(df) for s in ("ES", "NQ")}

    class Filtered(_Strategy):
        class experience_config:
            enable_fomc_day_filter = enable_bank_holiday_filter = True

    monkeypatch.setattr("run_config.build_strategy", lambda *a: _Strategy)
    everything = ["2022-03-14", "2023-05-03", "2024-01-15", "2026-09-28", "2026-11-02", "2026-11-06"]
    assert sd.tradable_days("pure", bars)[1] == everything
    monkeypatch.setattr("run_config.build_strategy", lambda *a: Filtered)
    assert sd.tradable_days("exp_fixed_sl", bars)[1] == [d for d in everything if d not in ("2023-05-03", "2024-01-15")]


def sd_bars(df):
    from tools.oos_random_test import Bars
    return Bars(df, 0.25)


def test_one_version_from_start_to_end(monkeypatch):
    bars, windows, days = _market()
    monkeypatch.setattr("tools.oos_random_test.load_bars", lambda: bars)
    monkeypatch.setattr(sd, "tradable_days", lambda v, b: (windows, days))
    rows = [_t(d, 0.0, s) for d in days[:20] for s in ("ES", "NQ")]
    a, b = (sd.variant_job((i, "pure", rows, 50)) for i in (0, 0))
    assert a == b and (a["trades"], a["days"], a["runs"]) == (40, 20, 200)
    assert a["avg_r_net"] == pytest.approx(-np.mean([wt.cost_r(t) for t in rows]))      # commission is inside R
    assert sd.variant_job((1, "pure", rows, 50))["random_net"] != a["random_net"]


def test_text_says_what_was_found_and_that_it_is_an_extra_check():
    reg = dict.fromkeys(sd.NAMES, 0.5)
    d = json.loads(json.dumps({"five_years": _five([0.5] * 6), "tests": sd.family(_five([0.5] * 6), reg, _walk())}))
    out = sd.text(d)
    assert "ALL 8 TESTS" in out and "outside the registered plan" in out and "nan" not in out
    assert out.count("0 of 8 (no statistically significant edge was found)") == 2 and "walk-forward: Exp (Fixed SL)" in out
    reg["pure"] = 0.001
    found = sd.text({**d, "tests": sd.family(_five([0.5] * 6), reg, _walk())})
    assert "registered: 1 of 8\n" in found
