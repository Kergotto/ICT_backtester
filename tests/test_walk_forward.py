# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""tools/walk_forward.py: the grid, the config copies and the choice rule (no market data needed)."""

import math

import pytest

from run_config import build_strategy, load_config
from tools import walk_forward as wf

CFG = load_config(str(wf.CONFIG_PATH))


def _trade(year, r, i=0, sym="ES"):
    return {"symbol": sym, "entry_time": f"{year}-03-0{1 + i % 9}T10:00:00-05:00", "r_multiple": r}


def test_grid_sizes_and_frozen_set_included():
    assert len(wf.param_sets("pure")) == 9
    assert len(wf.param_sets("exp_fixed_sl")) == 27
    for v in wf.TUNED:
        assert wf.FROZEN in wf.param_sets(v)
    # Pure never tunes min_tp1_rr: it stays at the frozen value in every Pure set.
    assert {ps["min_tp1_rr"] for ps in wf.param_sets("pure")} == {wf.FROZEN["min_tp1_rr"]}


def test_grid_middle_values_are_the_frozen_config():
    wf.check_frozen_matches_config(CFG)   # raises SystemExit on a mismatch
    for p, vals in wf.GRID.items():
        assert vals[1] == wf.FROZEN[p] == float(CFG.strategy[p])


def test_label_round_trip():
    for v in wf.TUNED:
        for ps in wf.param_sets(v):
            assert wf.parse_label(wf.set_label(v, ps)) == (v, ps)


def test_frozen_set_builds_the_frozen_strategy():
    for v in wf.TUNED:
        cfg2, key = wf.wf_config(CFG, v, wf.FROZEN)
        for sym in ("ES", "NQ"):
            a, b = build_strategy(CFG, v, sym), build_strategy(cfg2, key, sym)
            for attr in ("min_rr", "max_rr", "min_tp1_rr", "min_grade", "enable_partials", "reward_risk_ratio",
                         "partial_cut_pct", "entry_start_time", "entry_end_time"):
                assert getattr(a, attr) == getattr(b, attr), (v, sym, attr)
            assert a.experience_config == b.experience_config


def test_other_sets_change_only_the_tuned_numbers():
    ps = {"min_rr": 1.90, "max_rr": 3.00, "min_tp1_rr": 1.00}
    cfg2, key = wf.wf_config(CFG, "exp_fixed_sl", ps)
    s = build_strategy(cfg2, key, "NQ")
    base = build_strategy(CFG, "exp_fixed_sl", "NQ")
    assert (s.min_rr, s.max_rr, s.min_tp1_rr) == (1.90, 3.00, 1.00)
    assert s.experience_config == base.experience_config and s.min_grade == base.min_grade
    # Pure ignores min_tp1_rr even if a set carried another value.
    cfg3, key3 = wf.wf_config(CFG, "pure", {**ps, "min_tp1_rr": 0.60})
    assert build_strategy(cfg3, key3, "ES").min_tp1_rr == wf.FROZEN["min_tp1_rr"]
    # The original config is untouched.
    assert build_strategy(CFG, "exp_fixed_sl", "NQ").min_rr == 1.65


def test_train_window_is_anchored_and_never_includes_the_test_year():
    assert wf.train_years("2024") == ["2022", "2023"]
    assert wf.train_years("2026") == ["2022", "2023", "2024", "2025"]
    for ty in wf.TEST_YEARS:
        assert ty not in wf.train_years(ty)


def _results(per_set):
    """label -> trades: per_set maps a param dict (as tuple) to (year, [r, ...]) lists."""
    res = {}
    for ps in wf.param_sets("pure"):
        res[wf.set_label("pure", ps)] = []
    for ps_t, rows in per_set.items():
        label = wf.set_label("pure", dict(ps_t))
        res[label] = [_trade(y, r, i) for y, rs in rows for i, r in enumerate(rs)]
    return res


def _ps(min_rr, max_rr):
    return tuple({**wf.FROZEN, "min_rr": min_rr, "max_rr": max_rr}.items())


def test_choose_takes_the_best_average_r_with_enough_trades():
    res = _results({
        _ps(1.65, 3.85): [("2022", [0.0] * 70)],
        _ps(1.90, 4.50): [("2022", [0.5] * 70)],
        _ps(1.40, 3.00): [("2022", [2.0] * 10)],          # better but too few trades
        _ps(1.40, 4.50): [("2024", [9.0] * 100)],          # great, but only in the test year
    })
    chosen, table = wf.choose(res, "pure", ["2022", "2023"], min_trades=60)
    assert chosen == wf.set_label("pure", dict(_ps(1.90, 4.50)))
    assert table[0][0] == chosen


def test_choose_tie_goes_to_the_set_closest_to_frozen():
    res = _results({
        _ps(1.40, 3.00): [("2022", [0.3] * 70)],
        _ps(1.65, 4.50): [("2022", [0.3] * 70)],           # one step from frozen
        _ps(1.90, 4.50): [("2022", [0.3] * 70)],
    })
    chosen, _ = wf.choose(res, "pure", ["2022"], min_trades=60)
    assert chosen == wf.set_label("pure", dict(_ps(1.65, 4.50)))


def test_choose_falls_back_to_frozen_when_no_set_has_enough_trades():
    res = _results({_ps(1.90, 4.50): [("2022", [1.0] * 5)]})
    chosen, _ = wf.choose(res, "pure", ["2022"], min_trades=60)
    assert chosen == wf.frozen_label("pure")


def test_calibration_month_is_out():
    assert wf.in_calibration({"entry_time": "2026-10-13T09:45:00-04:00"})
    assert wf.in_calibration({"entry_time": "2026-09-29T09:45:00-04:00"})
    assert not wf.in_calibration({"entry_time": "2026-10-31T09:45:00-04:00"})
    assert not wf.in_calibration({"entry_time": "2026-09-28T09:45:00-04:00"})


def test_t_stat():
    assert math.isnan(wf.t_stat([1.0]))
    assert abs(wf.t_stat([1.0, 2.0, 3.0]) - 2.0 / (1.0 / math.sqrt(3))) < 1e-12


# ---- walk-forward vs frozen, paired (docs/walk_forward_prereg.md)

def _day(day, r, sym="ES"):
    return {"symbol": sym, "entry_time": f"2024-01-{day:02d}T10:00:00-05:00", "exit_time": f"2024-01-{day:02d}T11:00:00-05:00",
            "exit_reason": "X", "net_pnl": 100.0 * r, "r_multiple": r}


def test_pairs_are_index_days_and_keep_one_sided_days():
    a = [_day(2, 1.0), _day(3, -1.0), _day(3, 0.5, "NQ")]
    b = [_day(2, 0.4), _day(4, 2.0)]
    assert wf.pair_table(a, b).tolist() == [[1.0, 1, 0.4, 1], [-1.0, 1, 0, 0], [0.5, 1, 0, 0], [0, 0, 2.0, 1]]
    assert wf.pair_table(a, b, by_day=True).tolist() == [[1.0, 1, 0.4, 1], [-0.5, 2, 0, 0], [0, 0, 2.0, 1]]
    assert wf.pair_counts(a, b) == {"identical": 0, "changed": 1, "only_walk_forward": 2, "only_frozen": 1}


def test_paired_difference_is_the_difference_of_the_two_averages():
    a = [_day(d, 0.1 * d) for d in range(1, 21)]
    b = [_day(d, 0.05 * d) for d in range(1, 26)]
    d = wf.paired_difference(a, b, boot=2000)
    assert abs(d["diff"] - (wf.avg_r(a) - wf.avg_r(b))) < 1e-12
    assert d["lo"] < d["diff"] < d["hi"]
    assert d == wf.paired_difference(a, b, boot=2000)      # fixed seed


def test_identical_trades_give_an_exact_zero_interval():
    a = [_day(d, (-1.0) ** d) for d in range(1, 21)]
    d = wf.paired_difference(a, list(a), boot=500)
    assert d["diff"] == d["lo"] == d["hi"] == 0.0
    assert wf.pair_counts(a, a) == {"identical": 20, "changed": 0, "only_walk_forward": 0, "only_frozen": 0}


def test_pairing_removes_the_noise_both_sides_share():
    # The same noisy trades, one side always 0.1R better: the paired interval is exactly 0.1.
    b = [_day(d, 3.0 if d % 3 == 0 else -1.0) for d in range(1, 29)]
    a = [_day(d, (3.0 if d % 3 == 0 else -1.0) + 0.1) for d in range(1, 29)]
    d = wf.paired_difference(a, b, boot=500)
    assert abs(d["lo"] - 0.1) < 1e-9 and abs(d["hi"] - 0.1) < 1e-9


def test_verdicts_follow_the_written_rules():
    none = "no statistically significant "
    zero = {"lo": -0.1, "hi": 0.1}
    assert wf.verdicts(0.2, 0.01, zero) == ("better than matched random entries", none + "difference was found")
    assert wf.verdicts(0.2, 0.05, zero)[0] == none + "edge was found"
    assert wf.verdicts(-0.01, 0.01, zero)[0] == none + "edge was found"
    assert wf.verdicts(0.2, 0.5, {"lo": 0.01, "hi": 0.2})[1] == "re-choosing the numbers helped"
    assert wf.verdicts(0.2, 0.5, {"lo": -0.2, "hi": -0.01})[1] == "re-choosing the numbers hurt"


def test_full_run_and_report_refuse_without_the_design_tag(monkeypatch):
    monkeypatch.setattr(wf, "PREREG_TAG", "no-such-tag")
    monkeypatch.setattr(wf, "rules_match_freeze", lambda: True)
    monkeypatch.setattr(wf, "run_chunk_processes", lambda *a: pytest.fail("must not run"))
    for call in (wf.run_all, wf.report):
        with pytest.raises(SystemExit, match="no-such-tag"):
            call()


def test_design_document_names_the_grid_and_the_files():
    text = (wf.ROOT / "docs" / "walk_forward_prereg.md").read_text(encoding="utf-8")
    for p, vals in wf.GRID.items():
        assert f"| `{p}` | {' / '.join(f'{v:.2f}' for v in vals)} |" in text
    for f in wf.PREREG_FILES[1:]:
        assert f"`{f}`" in text
    assert f"at least {wf.MIN_TRAIN_TRADES} trades" in text and wf.PREREG_TAG in text
    assert f"Holm correction over {wf.EARLIER_TESTS + len(wf.TUNED)} tests" in text
