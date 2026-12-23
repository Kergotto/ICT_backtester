# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Search for new rules: facts without lookahead, statistics, learning only from the past, refusals. Invented trades only."""

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

import tools.rule_finder as cli
from review import finder as fi
from review.entry_facts import EXTRA, FACTS, extra_facts
from review.finder_report import finder_data, finder_text
from review.invented_market import market
from review.stats import contrast
from tests.test_ml_filter import _bars
from tools.ml_filter import MARKET_COLS, PLAN_COLS, MarketBars


@pytest.fixture(scope="module")
def calm():
    return market(3)


@pytest.fixture(scope="module")
def planted():
    return market(1, "one", 0.8)


# --- facts

def _entry(df, hhmm="10:05"):
    day = sorted(set(df.index.normalize()))[-5]
    return day + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def test_extra_facts_ignore_the_entry_bar_and_everything_after():
    es, nq = _bars(seed=0), _bars(seed=1)
    et = _entry(es)
    before = extra_facts(et.isoformat(), "LONG", MarketBars(es), MarketBars(nq))
    changed = []
    for df in (es, nq):
        df = df.copy()
        late = (df.index >= et) & (df.index.normalize() == et.normalize())
        df.loc[late, ["open", "high", "low", "close"]] *= 1.5
        changed.append(MarketBars(df))
    after = extra_facts(et.isoformat(), "LONG", *changed)
    assert set(before) == set(EXTRA) and all(math.isfinite(v) for v in before.values())
    assert after == pytest.approx(before)


def test_extra_facts_follow_the_direction_of_the_trade():
    own, other = MarketBars(_bars(seed=0)), MarketBars(_bars(seed=1))
    et = _entry(_bars(seed=0)).isoformat()
    a, b = (extra_facts(et, d, own, other) for d in ("LONG", "SHORT"))
    assert a["last_30m_move"] == pytest.approx(-b["last_30m_move"])
    assert a["other_index_move"] == pytest.approx(-b["other_index_move"])
    assert (a["prev_day_with"], a["prev_day_against"]) == (b["prev_day_against"], b["prev_day_with"])


def test_every_fact_is_available_from_the_real_tables():
    known = set(PLAN_COLS) | set(MARKET_COLS) | set(EXTRA)
    row = {k: 1.0 for k in known}
    assert all(math.isfinite(f.value(row)) for f in FACTS)
    assert len({f.id for f in FACTS}) == len(FACTS)


# --- statistics

def test_fast_formula_equals_the_reference(planted):
    c = fi.Candidates(planted, 900)
    z = c.z(planted.r)
    for k in np.random.default_rng(0).choice(len(z), 25, replace=False):
        skip = c.masks[:, k]
        d = contrast([(1.0, fi._rows(planted, ~skip)), (-1.0, fi._rows(planted, skip))])
        assert z[k] == pytest.approx(d.value / d.se)


def test_fast_formula_with_three_trades_on_a_day():
    rng = np.random.default_rng(4)
    n = 600
    days = np.repeat([str(d.date()) for d in pd.bdate_range("2022-03-14", periods=n // 3)], 3)
    t = fi.Table(days, np.tile([False, True, True], n // 3), rng.normal(size=n), rng.normal(size=(n, len(FACTS))))
    c = fi.Candidates(t, 300)
    z = c.z(t.r)
    for k in (0, len(z) // 2, len(z) - 1):
        d = contrast([(1.0, fi._rows(t, ~c.masks[:, k])), (-1.0, fi._rows(t, c.masks[:, k]))])
        assert z[k] == pytest.approx(d.value / d.se)


def test_shuffle_keeps_years_and_day_shapes(calm):
    order = fi.Shuffler(calm).order(np.random.default_rng(0))
    assert sorted(order) == list(range(len(calm)))
    assert (calm.year[order] == calm.year).all() and (calm.nq[order] == calm.nq).all()
    ends = np.r_[calm.start[1:], len(calm)]
    assert all(len(set(calm.days[order[a:b]])) == 1 for a, b in zip(calm.start, ends))


def test_shuffled_sums_match_shuffled_trades(calm):
    keep = np.random.default_rng(1).random(len(calm)) < 0.7
    s = fi.Shuffler(calm)
    sums = s.kept_sums(calm.r, keep, 4000, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    slow = np.array([calm.r[s.order(rng)][keep].sum() for _ in range(4000)])
    assert sums.mean() == pytest.approx(slow.mean(), abs=2.5) and sums.std() == pytest.approx(slow.std(), rel=0.08)


# --- rules

def test_an_unknown_fact_never_skips_a_trade(planted):
    facts = planted.facts.copy()
    facts[:50] = np.nan
    t = fi.Table(planted.days, planted.nq, planted.r, facts)
    assert not any(b.holds(t)[:50].any() for b in fi.blocks(planted))


def test_rules_respect_the_limits(planted):
    rules = fi.learn(planted)
    assert 1 <= len(rules) <= fi.MAX_RULES and len(set(rules)) == len(rules)
    assert fi.skipped_by(rules, planted).sum() <= fi.MAX_SKIPPED * len(planted)
    for rule in rules:
        assert 1 <= len(rule.blocks) <= 2 and rule.skips(planted).sum() >= fi.MIN_SKIPPED and rule.learned_z >= fi.MIN_Z
        assert len({b.fact for b in rule.blocks}) == len(rule.blocks)


def test_learning_reads_only_the_past(planted):
    """Changing the results and facts of a test year must not change the rule learned for it."""
    late = planted.days >= "2025-01-01"
    r, facts = planted.r.copy(), planted.facts.copy()
    r[late], facts[late] = -r[late] * 3, facts[late][::-1]
    other = fi.Table(planted.days, planted.nq, r, facts)
    for recent in (False, True):
        a, b = (fi.adapting_test(t, recent, 50).years for t in (planted, other))
        assert [y.rules for y in a if y.year <= 2025] == [y.rules for y in b if y.year <= 2025]
        cut = fi.learning_trades(planted, "2025-01-01", recent)
        assert max(cut.days.tolist()) < "2025-01-01" and (not recent or min(cut.days.tolist()) >= "2024-01-02")


def test_a_planted_weakness_is_found_and_a_calm_market_is_not(planted, calm):
    s = fi.search(planted, 1000, 200)
    assert s.adapting[0].works and s.found[0].worth_testing
    assert "last_30m_move" in {b.fact for b in s.found[0].rule.blocks}
    assert not fi.search(calm, 1000, 200).anything


def test_same_input_gives_the_same_answer(planted):
    a, b = (finder_data(fi.search(planted, 300, 100)) for _ in range(2))
    assert a == b


# --- report, documents and refusals

def test_report_wording(planted, calm):
    for t in (planted, calm):
        s = fi.search(t, 300, 100)
        text = finder_text(s)
        assert "Nothing in the strategy changes." in text and "no edge" not in text and "supported" not in text
        json.dumps(finder_data(s), allow_nan=False)
    assert "no statistically significant improvement was found" in text


def test_document_matches_the_code():
    doc = re.sub(r"\s+", " ", (cli.ROOT / "docs" / "rule_finder_prereg.md").read_text(encoding="utf-8"))
    for f in FACTS:
        assert f"`{f.id}`" in doc, f.id
    for text in (f"at least {fi.MIN_SKIPPED} trades", f"p x {fi.TESTS} < 0.05", f"{fi.MIN_Z:.0f} standard errors",
                 f"{fi.PAIR_MARGIN} standard errors", f"{fi.RECENT_DAYS} days", f"{fi.SHUFFLES:,} shuffles",
                 f"{fi.SEARCH_SHUFFLES:,} shuffles", f"{len(FACTS)} facts", "2024, 2025 and 2026"):
        assert text in doc, text
    assert (fi.YEARLY_RULES, fi.MAX_RULES, fi.MAX_SKIPPED, fi.TEST_YEARS) == (1, 3, 0.5, (2024, 2025, 2026))


def test_run_refuses_while_the_ml_result_is_sealed(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ML_OPENED", tmp_path / "OPENED")
    with pytest.raises(SystemExit, match="sealed"):
        cli.run()


def test_run_refuses_without_the_tag(monkeypatch, tmp_path):
    (tmp_path / "OPENED").touch()
    monkeypatch.setattr(cli, "ML_OPENED", tmp_path / "OPENED")
    monkeypatch.setattr(cli, "PREREG_TAG", "no-such-tag")
    with pytest.raises(SystemExit, match="does not exist"):
        cli.run()
