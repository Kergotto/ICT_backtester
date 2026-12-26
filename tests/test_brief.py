# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The short version of the review: its numbers, its wording rules and its command. Invented trades only."""

import copy
import json

import numpy as np
import pytest

from explain.writer import ModelUnavailable
from review import brief
from review.conditions import comparisons
from review.findings import NO_EFFECT, SUPPORTED, TOO_FEW, WORTH_TESTING, review
from review.invented import FIRST_DAY, LAST_DAY, pure_rows, rule_and_exit_comparisons
from review.mentor import write
from review.numbers import biggest_drop, mismatch, side, side_by_side
from review.report import review_data
from tools import mentor as cli


def _saved(seed, rule=None, fact=None):
    rng = np.random.default_rng(seed)
    rules = rule_and_exit_comparisons(rng, rule)
    d = json.loads(json.dumps(review_data(review(rules + comparisons(pure_rows(rng, fact)), FIRST_DAY, LAST_DAY))))
    d["numbers"] = side_by_side(rules)
    return d


@pytest.fixture(scope="module")
def calm():
    return _saved(4)


@pytest.fixture(scope="module")
def planted():
    return _saved(1, ("min_grade_A", 0.6), ("planned_rr", 0.6))


def _text(sheet, model=None):
    return write(sheet, model, system=brief.SYSTEM_BRIEF, checker=brief.check_brief, template=brief.brief_template)


def _finding(d, i="min_grade_A"):
    return next(f for f in d["findings"] if f["id"] == i)


def _t(day, r, out=None, symbol="ES"):
    return {"symbol": symbol, "entry_time": f"{day}T09:45:00-05:00", "exit_time": f"{out or day}T11:00:00-05:00", "r_multiple": r}


# --- numbers

def test_biggest_drop_by_hand():
    assert biggest_drop([]) == 0
    assert biggest_drop([_t("2024-01-02", 1.0), _t("2024-01-03", 2.0)]) == 0
    assert biggest_drop([_t("2024-01-02", -1.0), _t("2024-01-03", -1.0), _t("2024-01-04", 5.0)]) == 2
    rows = [_t("2024-01-02", 3.0), _t("2024-01-03", -1.0), _t("2024-01-04", 0.5), _t("2024-01-05", -2.0), _t("2024-01-08", 4.0)]
    assert biggest_drop(rows) == biggest_drop(rows[::-1]) == 2.5


def test_drop_follows_the_exit_time():
    rows = [_t("2024-01-02", -1.0, out="2024-01-09"), _t("2024-01-03", 2.0), _t("2024-01-04", -1.0, out="2024-01-10")]
    assert biggest_drop(rows) == 2


def test_side_shows_every_year_and_the_fixed_recent_period():
    s = side([_t("2024-01-02", 1.0), _t("2025-11-06", -1.0), _t("2025-11-07", 2.0)], ["2023", "2024", "2025"])
    assert s["years"] == {"2023": {"n": 0, "avg": None}, "2024": {"n": 1, "avg": 1.0}, "2025": {"n": 2, "avg": 0.5}}
    assert (s["recent"], s["before"], s["total"]) == ({"n": 1, "avg": 2.0}, {"n": 2, "avg": 0.0}, 2.0)


def test_numbers_must_belong_to_the_saved_review(calm):
    assert mismatch(calm, calm["numbers"]) is None
    x = copy.deepcopy(calm["numbers"])
    x["fomc"]["a"]["avg"] += 0.01
    assert mismatch(calm, x) == "fomc"


# --- wording

def test_template_passes_its_own_check(calm, planted):
    without = {k: v for k, v in calm.items() if k != "numbers"}
    for d in (calm, planted, without, _saved(5, ("min_grade_A", 0.3)), _saved(8, None, ("planned_rr", 0.25))):
        for s in [brief.review_brief(d)] + [brief.finding_brief(d, f["id"]) for f in d["findings"]]:
            e = _text(s)
            assert e.source == "template" and "{" not in e.text and len(e.text.split()) <= brief.MAX_WORDS[s.kind]
        brief.review_table(d)
        for f in d["findings"]:
            brief.finding_table(d, f["id"]), brief.headline(d, f["id"])


def test_side_that_did_better_follows_the_sign(calm):
    f = copy.deepcopy(_finding(calm))
    assert brief._better(f, 0.1) == "the average trade was 0.10R better with the rule"
    assert brief._better(f, -0.1) == "the average trade was 0.10R better without the rule"
    assert "about the same" in brief._better(f, 0.004) and "cannot" in brief._better(f, None)


def test_years_drop_and_recent_say_what_the_numbers_say(calm):
    f, one = _finding(calm), lambda n, avg: {"n": n, "avg": avg}
    x = {"a": {"drop": 30.0, "years": {"2023": one(5, 0.2), "2024": one(5, 0.0), "2025": one(0, None)}, "recent": one(9, 0.3), "before": one(9, 0.0)},
         "b": {"drop": 20.0, "years": {"2023": one(5, 0.1), "2024": one(5, 0.1), "2025": one(3, 0.1)}, "recent": one(8, 0.1), "before": one(9, 0.1)}}
    assert brief._years(f, x) == "by year, the average trade was better with the rule in 2023 and better without the rule in 2024"
    assert brief._drop(f, x) == "the biggest drop was smaller without the rule: 20R, against 30R with the rule"
    assert brief._recent(f, x) == ("in the last 12 months (9 and 8 trades) the average trade was 0.20R better with the rule, "
                                   "which is the opposite of the years before")


@pytest.mark.parametrize("label, words", [(NO_EFFECT, "NO EFFECT PROVEN"), (WORTH_TESTING, "NO EFFECT PROVEN"),
                                          (TOO_FEW, "TOO FEW TRADES"), (SUPPORTED, "EFFECT FOUND")])
def test_verdict_comes_from_the_label(calm, label, words):
    d = copy.deepcopy(calm)
    _finding(d)["label"] = label
    assert brief.headline(d, "min_grade_A").startswith(words)
    sure = brief.finding_brief(d, "min_grade_A").facts["verdict"].text
    assert ("clear effect" in sure) == (label == SUPPORTED)


def test_overview_names_no_side_from_few_trades(calm):
    d = copy.deepcopy(calm)
    for f in d["findings"]:
        f["label"], f["n_compared_change"] = TOO_FEW, brief.MIN_RECENT - 1
    s = brief.review_brief(d)
    assert set(s.facts) == {"verdict", "next_step"} and _text(s).text


def test_overview_names_the_widest_drop_gap_with_its_trade_counts(calm):
    d = copy.deepcopy(calm)
    for x in d["numbers"].values():
        x["a"]["drop"] = x["b"]["drop"] = 20.0
    assert brief._widest_drop(d) is None and "drop_name" not in brief.review_brief(d).facts
    for f in d["findings"]:
        if f["id"] in ("min_grade_A", "one_trade_es_nq", "fomc"):
            f["label"] = NO_EFFECT
    d["numbers"]["min_grade_A"]["b"]["drop"], d["numbers"]["one_trade_es_nq"]["b"]["drop"] = 10.0, 50.0
    d["numbers"]["fomc"]["b"]["drop"] = 90.0
    _finding(d, "fomc")["label"] = TOO_FEW
    s, x = brief.review_brief(d), d["numbers"]["one_trade_es_nq"]
    assert s.facts["drop_name"].text == f'"{brief.CARDS["one_trade_es_nq"].title}"' and "one_trade_es_nq" in brief.explained_rules(d)
    assert s.facts["drop"].text == (f"the biggest drop was smaller with the rule: 20R over {x['a']['n']} trades, "
                                    f"against 50R over {x['b']['n']} trades without the rule")
    assert s.facts["drop"].text in _text(s).text


def test_table_shows_every_year_and_the_untested_future(calm):
    t = brief.finding_table(calm, "min_grade_A")
    assert all(f"Average in {y}" in t for y in range(2022, 2027)) and "After 2026-11-06" in t and "not tested yet" in t
    assert all(brief.CARDS[f["id"]].title in brief.review_table(calm) for f in calm["findings"])


# --- the check

def _problems(sheet, sentence):
    good = brief.brief_template(sheet)
    return [x for x in brief.check_brief([*good[:-1], [good[-1][0], sentence]], sheet)]


@pytest.mark.parametrize("sentence, part", [
    ("But it may still be luck.", "repeats the doubt"),
    ("In general it is hard to say.", "repeats the doubt"),
    ("Again, {verdict}.", "only in the first sentence"),
    ("This rule helps you.", "promises more"),
    ("The rule is better.", "without a fact"),
    ("The confidence interval is wide.", "statistics word"),
    ("This happened because the market was wild.", "states a reason"),
    ("You could switch it off.", "suggests an action"),
    ("It was so in two years.", "typed instead"),
    ("{better}, {better}.", "used twice"),
    ("You should wait.", "gives advice"),
])
def test_bad_sentences_are_rejected(calm, sentence, part):
    p = _problems(brief.finding_brief(calm, "min_grade_A"), sentence)
    assert any(part in x for x in p), p


def test_verdict_first_and_short_texts_only(calm):
    s = brief.finding_brief(calm, "min_grade_A")
    good = brief.brief_template(s)
    assert any("must contain {verdict}" in x for x in brief.check_brief([["So far, {better}."], *good], s))
    assert any("too long" in x for x in brief.check_brief([*good, ["That was it."] * 5], s))
    assert brief.check_brief([], s) == ["the draft is empty"]
    assert any("unknown fact" in x for x in _problems(s, "See {nothing}."))


def test_model_flow(calm):
    s = brief.finding_brief(calm, "min_grade_A")
    reply = lambda draft: json.dumps({"paragraphs": draft})  # noqa: E731
    seen, answers = [], iter([reply([["It may help."]]), reply(brief.brief_template(s))])

    def model(system, user):
        seen.append((system, user))
        return next(answers)
    e = _text(s, model)
    assert e.source == "model" and len(e.rejected) == 1 and seen[0][0] == brief.SYSTEM_BRIEF and "repeats the doubt" in seen[1][1]

    def broken(system, user):
        raise ModelUnavailable("no connection")
    assert _text(s, broken).source == "template"


# --- the command

@pytest.fixture
def command(calm, monkeypatch, capsys):
    monkeypatch.setattr(cli, "read_review", lambda: {k: v for k, v in calm.items() if k != "numbers"})
    monkeypatch.setattr(cli, "with_numbers", lambda d: {**d, "numbers": calm["numbers"]})
    monkeypatch.setattr(cli, "connect", lambda *a: pytest.fail("a model was contacted"))

    def run(*args):
        cli.main(list(args))
        return capsys.readouterr().out
    return run


def test_command_shows_text_and_table_and_explains_rules_only_when_asked(command):
    does = brief.CARDS["min_grade_A"].does
    out = command("finding", "min_grade_A")
    assert "NO EFFECT PROVEN" in out and "Biggest drop" in out and does not in out
    assert does in command("finding", "min_grade_A", "--new-user")
    assert "Biggest drop" in command("review") and does not in command("review") and does in command("review", "--new-user")
    assert "Biggest drop" not in command("review", "--long")


def test_unknown_finding_is_named(command):
    with pytest.raises(SystemExit, match="nope"):
        command("finding", "nope")
