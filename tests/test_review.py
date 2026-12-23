# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Strategy review: statistics, labels, splits, report text and the refusals. Invented trades only."""

import json
import math

import numpy as np
import pytest

import tools.strategy_review as cli
from review import conditions as cond
from review import findings as fd
from review.cards import CARDS
from review.invented import DAYS, EXITS, RULES, invented_review
from review.report import review_data, review_text
from review.stats import Difference, contrast, difference, years_needed
from tools.rule_ablation import ABLATIONS


def T(day, r, symbol="ES", hm="09:45", **facts):
    return {"entry_time": f"{day}T{hm}:00-05:00", "symbol": symbol, "r_multiple": r, **facts}


@pytest.fixture(scope="module")
def calm():
    return invented_review(3)


# --- statistics

def test_difference_matches_welch_when_days_are_separate():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.1, 1, 300), rng.normal(0, 1.5, 400)
    d = difference([T(DAYS[i], r) for i, r in enumerate(a)], [T(DAYS[400 + i], r) for i, r in enumerate(b)])
    assert d.value == pytest.approx(a.mean() - b.mean())
    assert d.se == pytest.approx(math.sqrt(a.var() / 300 + b.var() / 400), rel=0.01)


def test_shared_trades_cancel_out():
    rng = np.random.default_rng(1)
    base = [T(DAYS[i], r) for i, r in enumerate(rng.normal(0, 1.4, 500))]
    same = difference(base, base)
    assert same.value == 0 and not same.known and same.p == 1.0
    off = base + [T(DAYS[600 + i], r) for i, r in enumerate(rng.normal(0, 1.4, 60))]
    assert difference(base, off).se < 0.3 * difference(base, [T(DAYS[600 + i], t["r_multiple"]) for i, t in enumerate(base[:500])]).se


def test_same_day_trades_are_not_independent():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 1, 200)
    once = contrast([(1.0, [T(DAYS[i], x) for i, x in enumerate(r)])])
    twice = contrast([(1.0, [T(DAYS[i], x, s) for i, x in enumerate(r) for s in ("ES", "NQ")])])
    assert twice.se == pytest.approx(once.se)


def test_empty_group_is_unknown():
    assert not difference([], [T(DAYS[0], 1.0)]).known


def test_years_needed():
    just = Difference(1.96, 1.0)
    assert years_needed(just, 4.65) == pytest.approx(4.65 * ((1.645 + 0.8416) / 1.96) ** 2, rel=1e-3)
    assert years_needed(Difference(), 5) == float("inf")


# --- labels

def test_label_rules():
    strong, weak, none = Difference(0.5, 0.1), Difference(0.21, 0.1), Difference(0.1, 0.1)
    assert fd.label(strong, 60, 4) == fd.SUPPORTED
    assert fd.label(strong, 60, 3) == fd.WORTH_TESTING
    assert fd.label(strong, 59, 5) == fd.TOO_FEW
    assert fd.label(weak, 500, 5) == fd.WORTH_TESTING
    assert fd.label(none, 500, 5) == fd.NO_EFFECT
    assert fd.label(strong, 60) == fd.SUPPORTED            # a change over time has no year condition


def test_correction_covers_every_planned_test():
    assert fd.FAMILY == 2 * (len(RULES) + len(EXITS) + len(cond.CONDITIONS)) == 60


def test_rule_counts_only_trades_that_differ():
    base = [T(d, 0.5) for d in DAYS[:100]]
    off = base[:-1] + [T(DAYS[99], -1.0)] + [T(d, -1.0) for d in DAYS[200:210]]
    c = fd.Comparison("fomc", "rule", base, off)
    f = fd.find(c)
    assert f.n_compared == 11 and f.label == fd.TOO_FEW
    assert f.only_b == (10, -1.0) and f.only_a == (0, 0.0)


def test_change_compares_last_year_with_before():
    old = [d for d in DAYS if d < fd.RECENT_FROM]
    new = [d for d in DAYS if d >= fd.RECENT_FROM]
    a = [T(d, 0.0) for d in old] + [T(d, 1.0) for d in new]
    b = [T(d, 0.0, "NQ") for d in old + new]
    f = fd.find(fd.Comparison("nq_or_es", "condition", a, b))
    assert (f.before.value, f.recent.value, f.change.value) == (0.0, 1.0, 1.0)


def test_labels_do_not_depend_on_the_other_parts(calm):
    parts = [f for f in calm.findings if f.group == "rule"]
    from review.invented import FIRST_DAY, LAST_DAY, rule_and_exit_comparisons
    alone = fd.review(rule_and_exit_comparisons(np.random.default_rng(3)), FIRST_DAY, LAST_DAY)
    assert {f.id: (f.label, f.change_label) for f in parts} == {
        f.id: (f.label, f.change_label) for f in alone.findings if f.group == "rule"}


def test_too_many_comparisons_are_refused():
    base = [T(d, 0.0) for d in DAYS[:5]]
    with pytest.raises(ValueError):
        fd.review([fd.Comparison("exp_single_tp", "exit", base, base)] * 4, DAYS[0], DAYS[-1])


def test_next_test_prefers_the_stronger_label_then_more_trades():
    r = invented_review(5, weak_rule=("min_grade_A", 1.0))
    assert r.next_test.finding.id == "min_grade_A" and not r.next_test.about_change
    assert fd.next_test([], 4.6) is None


# --- splits

def test_median_uses_earlier_days_of_the_same_index_only():
    rows = [T(d, 0.0, x=float(i)) for i, d in enumerate(DAYS[:100])] + [T(d, 0.0, "NQ", x=1e6) for d in DAYS[:100]]
    cut = cond.earlier_median(rows, "x")
    assert cut("ES", DAYS[cond.MIN_HISTORY - 1]) is None
    assert cut("ES", DAYS[60]) == np.median(range(60))
    assert cut("ES", DAYS[99]) == np.median(range(99))
    assert cut("YM", DAYS[99]) is None


def test_later_trades_never_change_an_earlier_side():
    rng = np.random.default_rng(4)
    rows = [T(d, 0.0, typical_range_bp=float(v)) for d, v in zip(DAYS[:400], rng.lognormal(size=400))]
    c = next(c for c in cond.CONDITIONS if c.id == "high_or_low_volatility")
    early = [{t["entry_time"] for t in g} for g in cond.split(rows[:200], c)]
    full = [{t["entry_time"] for t in g if t["entry_time"][:10] < DAYS[200]} for g in cond.split(rows, c)]
    assert early == full and all(early)


def test_unknown_facts_are_left_out():
    c = next(c for c in cond.CONDITIONS if c.id == "with_or_against_trend")
    a, b = cond.split([T(DAYS[0], 0.0, trend_20=v) for v in (1.0, -1.0, float("nan"))], c)
    assert (len(a), len(b)) == (1, 1)


def test_conditions_read_facts_the_entry_table_has():
    from tools.ml_filter import FEATURES
    assert {c.fact for c in cond.CONDITIONS} <= set(FEATURES)


# --- cards and text

def test_every_finding_has_a_card():
    wanted = {a[0] for a in ABLATIONS if a[0] != "base"} | set(cli.EXITS) | {c.id for c in cond.CONDITIONS}
    assert set(CARDS) == wanted
    assert set(RULES) == {a[0] for a in ABLATIONS if a[0] != "base"} and set(EXITS) == set(cli.EXITS)


def test_report_text_and_data(calm):
    text = review_text(calm)
    assert "Checked: 30 findings" in text and "NEXT TEST" in text and "by luck" in text
    assert "nan" not in text and "inf" not in text.replace("information", "")
    for banned in ("no edge", "switch it off", "turn it off", "proves"):
        assert banned not in text
    json.dumps(review_data(calm), allow_nan=False)


def test_partial_review_says_what_is_missing():
    base = [T(d, r) for d, r in zip(DAYS, np.random.default_rng(6).normal(size=300))]
    r = fd.review([fd.Comparison("fomc", "rule", base, base)], DAYS[0], DAYS[-1])
    assert "Not included yet: ways to exit (3), market conditions (10)" in review_text(r)


# --- invented reviews (the large check is `tools/strategy_review.py check`)

def test_planted_weaknesses_are_found():
    for seed in range(5):
        labels = {f.id: f.label for f in invented_review(seed, ("min_grade_A", 0.9), ("planned_rr", 0.6)).findings}
        assert labels["min_grade_A"] == labels["high_or_low_planned_rr"] == fd.SUPPORTED


def test_calm_reviews_rarely_support_anything():
    false = sum(bool(r.with_label(fd.SUPPORTED) or r.with_label(fd.SUPPORTED, change=True))
                for r in map(invented_review, range(30)))
    assert false <= 4


# --- refusals

def test_conditions_wait_for_the_ml_result(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ML_OPENED", tmp_path / "OPENED")
    with pytest.raises(SystemExit, match="sealed"):
        cli.run(with_conditions=True)


def test_missing_tag_is_a_problem(monkeypatch):
    monkeypatch.setattr(cli, "PREREG_TAG", "no-such-tag")
    assert "does not exist" in cli.check_prereg()[0]


def test_data_that_does_not_belong_together_is_refused():
    base = [T(d, 0.5) for d in DAYS[:3]]
    rules = {a[0]: base for a in ABLATIONS}
    variants = {k: base for k in ("pure", cli.BASE, *cli.EXITS)}
    assert cli.data_problems(rules, variants, 5, 5) == []
    assert cli.data_problems(rules, variants, 4, 5)
    assert cli.data_problems({**rules, "base": base[:2]}, variants, 5, 5)
    assert cli.data_problems({"base": base}, variants, 5, 5)
