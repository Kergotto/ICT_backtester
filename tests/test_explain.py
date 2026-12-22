# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the explanation layer (explain/): facts, draft rules and the model -> template flow."""

import json

import pytest

from explain.checker import check, fill
from explain.facts import EDGE, NO_EDGE, fmt_r, result_facts, trade_facts
from explain.writer import explain, parse_draft, template_draft, user_message

STATS = {"alpha": 0.05, "power": 0.8, "primary_tests": 6}


def _trades():
    rs = {"2023": [-1.0, -1.0, 0.5], "2024": [2.0, -1.0]}
    return [{"entry_time": f"{y}-03-0{i + 1}T09:45:00-05:00", "r_multiple": r}
            for y, v in rs.items() for i, r in enumerate(v)]


def _row(**kw):
    row = {"variant": "pure", "name": "Pure", "symbol": "ES+NQ", "n": 5, "mean": -0.1, "lo": -0.9, "hi": 0.7,
           "mde": 0.5, "random_avg_r": -0.02, "p_value": 0.27, "p_holm_primary": 1.0, "p_holm_full": 0.9,
           "calibration": {"n": 42, "mean": -0.54}}
    return {**row, **kw}


def _result(**kw):
    return result_facts(_row(**kw), _trades(), STATS)


def _trade(**kw):
    t = {"variant": "grade_a_only", "variant_name": "Grade A", "symbol": "ES", "direction": "SHORT",
         "entry_time": "2022-07-20T09:42:00-04:00", "exit_time": "2022-07-20T10:21:00-04:00",
         "entry_price": 4836.0, "exit_price": 4840.5, "stop_loss": 4843.0, "final_stop_loss": 4840.25,
         "exit_reason": "BE_TRAILED_SL", "net_pnl": -112.0, "r_multiple": -0.0952381,
         "partial_targets": [{"price": 4829.0, "weight": 1 / 3, "label": "TP1"}],
         "meta": {"retracement_type": "SMT_REVERSAL_MODEL", "retracement_detail": "SMT reversal",
                  "entry_trigger_detail": "1m Bearish CHoCH (< 4838.25) at 09:42",
                  "sl_anchor_detail": "above 09:38 high @ 4842.50",
                  "target_type": "SESSION_LONDON (SSL @ 4821.50, formed 07-20 08:24)", "planned_rr": 2.07,
                  "grade": "A+", "liquidity_already_taken": "LOW",
                  "management_summary": "Changed SL 4843.00 -> 4840.75 [above 09:46 retrace cluster high @ 4840.25] "
                                        "at 09:47 -> TP1 hit @ 4829.00 at 09:57 (cut 33%, +1.00R) -> Stopped out "
                                        "(67% rem) at changed SL @ 4840.50 at 10:21 -> BE (lost $112.00 / -0.10R)"}}
    return {**t, **kw}


def _ok_draft(sheet):
    return [[f"The average was {{avg_r}} with a range of {{ci}}, so {{verdict}}."]]


# --- facts ---------------------------------------------------------------------------------------

def test_result_facts_values():
    f = _result().facts
    assert f["avg_r"].text == "-0.10R" and f["avg_r"].sign == -1
    assert f["ci"].text == "-0.90R to +0.70R"
    assert f["year_2023"].text == "-1.5R over 3 trades in 2023"
    assert f["years_positive"].text == "1 of 2"
    assert f["best_year"].text.startswith("2024") and f["worst_year"].text.startswith("2023")
    assert f["period"].text == "2023-03-01 to 2024-03-02"


def test_verdict_uses_the_corrected_p_value():
    assert _result(p_value=0.01, p_holm_primary=0.06).facts["verdict"].text == NO_EDGE
    assert _result(p_value=0.001, p_holm_primary=0.006).facts["verdict"].text == EDGE
    single = _row(symbol="NQ", p_holm_primary=None, p_holm_full=0.9)     # single markets use the 18-test family
    assert result_facts(single, _trades(), STATS).facts["p_adjusted"].text == "0.90"


def test_result_facts_refuse_mismatched_or_untested_rows():
    with pytest.raises(ValueError):
        _result(n=6)
    with pytest.raises(ValueError):
        _result(p_value=None)


def test_fmt_r_never_prints_signed_zero():
    assert fmt_r(-0.001) == "0.00R" and fmt_r(0.004) == "0.00R" and fmt_r(1.234) == "+1.23R"


def test_trade_facts_read_as_plain_language():
    f = trade_facts(_trade(), "BE", True).facts
    assert f["target"].text == "the low of the London session at 4821.50"
    assert f["trigger"].text.startswith("a 1-minute candle closed below 4838.25 at 09:42")
    assert f["management"].text == ("the stop was moved from 4843.00 to 4840.75 at 09:47; then "
                                    "33% was closed at partial target 1 (4829.00, +1.00R) at 09:57")
    assert f["exit_reason"].text == "price reached the moved stop"
    assert f["net_pnl"].text == "-$112.00"


def test_exit_reason_follows_the_stop_not_the_engine_label():
    # Partials can make a trade BE_TRAILED_SL while the stop never moved.
    f = trade_facts(_trade(final_stop_loss=4843.0), "W", False).facts
    assert f["exit_reason"].text == "price reached the original stop" and "stop_side" not in f
    assert "changed" not in f["management"].text.lower()


def test_breakdown_shows_how_the_parts_add_up():
    f = trade_facts(_trade(), "BE", True)
    assert f.facts["breakdown"].text == ("the 33% closed at partial target 1 contributed +0.33R; "
                                         "the remaining 67% closed at 4840.50 contributed -0.43R")
    assert f.facts["stop_side"].text == "the moved stop was still on the losing side of the entry"
    assert "breakdown" in f.required
    above = trade_facts(_trade(direction="LONG", final_stop_loss=4836.0, entry_price=4836.0, exit_price=4836.0,
                               stop_loss=4829.0, r_multiple=0.0, partial_targets=[],
                               meta={**_trade()["meta"], "management_summary": ""}), "BE", True).facts
    assert above["stop_side"].text == "the moved stop was exactly at the entry price"
    assert above["breakdown"].text == ("the whole position closed at 4836.00, at the entry price, "
                                       "and the starting risk was 7.00 points")


def test_breakdown_refuses_parts_that_do_not_match_the_result():
    with pytest.raises(ValueError, match="do not add up"):
        trade_facts(_trade(r_multiple=0.5), "BE", True)


def test_verdict_reason_follows_the_verdict():
    assert "is not below the 0.05 limit" in _result().facts["verdict_reason"].text
    found = _result(p_value=0.001, p_holm_primary=0.006).facts["verdict_reason"].text
    assert "is below the 0.05 limit" in found


def test_layer_1_trades_have_no_grade():
    assert "grade" not in trade_facts(_trade(variant="pure"), "L", False).facts


# --- draft rules ---------------------------------------------------------------------------------

def test_templates_pass_their_own_rules():
    for sheet in (_result(), trade_facts(_trade(), "BE", True)):
        assert check(template_draft(sheet), sheet) == []
        text = explain(sheet).text
        assert "{" not in text and "}" not in text


@pytest.mark.parametrize("sentence, expected", [
    ("The average was -0.10R.", "number was typed"),
    ("About half of the trades failed.", "'half'"),
    ("Roughly ten percent worked.", "'ten'"),
    ("Only a third of the trades worked.", "'a third of'"),
    ("It was ½ of the risk.", "number was typed"),
    ("The value is {made_up}.", "unknown fact"),
    ("The value is {avg r}.", "broken placeholder"),
    ("This will work better later.", "predicts"),
    ("You should trade less.", "advice"),
    ("The strategy has no edge.", "no edge"),
    ("This proves the point.", "proof"),
    ("The strategy made {avg_r} per trade.", "contradicts the sign"),
])
def test_bad_sentences_are_rejected(sentence, expected):
    sheet = _result()
    assert check(_ok_draft(sheet), sheet) == []
    issues = check(_ok_draft(sheet) + [[sentence]], sheet)
    assert any(expected in x for x in issues), issues


def test_required_facts_must_appear():
    issues = check([["The average was {avg_r}."]], _result())
    assert "required fact {verdict} is missing" in issues and "required fact {ci} is missing" in issues


def test_long_paragraphs_and_too_many_paragraphs_are_rejected():
    sheet, ok = _result(), _ok_draft(_result())
    assert any("paragraph 2: 6 sentences" in x for x in check(ok + [["It was measured."] * 6], sheet))
    assert any("5 paragraphs" in x for x in check(ok + [["It was measured."]] * 4, sheet))


def test_fill_uses_engine_text_only():
    verdict = NO_EDGE[0].upper() + NO_EDGE[1:] + "."
    assert fill([["{verdict}.", "{verdict}."], ["{verdict}."]], _result()) == f"{verdict} {verdict}\n\n{verdict}"


# --- flow ----------------------------------------------------------------------------------------

def test_model_gets_its_mistakes_back_and_can_fix_them():
    sheet, seen = _result(), []

    def model(system, user):
        seen.append(user)
        draft = [["It lost 5R."]] if len(seen) == 1 else _ok_draft(sheet)
        return "```json\n" + json.dumps({"paragraphs": draft}) + "\n```"

    e = explain(sheet, model)
    assert e.source == "model" and len(e.rejected) == 1
    assert "number was typed" in seen[1] and "-0.10R" in e.text


def test_bad_model_falls_back_to_the_template():
    e = explain(_result(), lambda s, u: "I think you will win!")
    assert e.source == "template" and len(e.rejected) == 2
    assert e.text == explain(_result()).text


@pytest.mark.parametrize("reply", ["", "[]", "{", '{"paragraphs": "x"}', '{"paragraphs": ["x"]}',
                                   '{"paragraphs": [[1]]}', '{"paragraphs": [[]]}', '{"a": 1} {"b": 2}'])
def test_unreadable_replies_raise(reply):
    with pytest.raises(ValueError):
        parse_draft(reply)


def test_model_sees_only_the_fact_sheet():
    data = json.loads(user_message(_result()))
    assert set(data) == {"kind", "title", "required", "facts"}
