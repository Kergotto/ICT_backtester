# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the blind comparison of explanation writers (tools/explain_eval.py). Nothing is sent anywhere."""

import json

import pytest

from explain.online_model import DECLINED
from explain.writer import ModelUnavailable
from tests.test_explain import _ok_draft, _result
from tools import explain_eval as ev


def _saved(n=400):
    kinds, variants = ("W", "L", "BE"), ("a", "b", "c", "d", "e", "f")
    return [{"variant": variants[i % 6], "symbol": "ES", "kind": kinds[i % 7 % 3],
             "entry_time": f"{2022 + i // 336}-{i // 28 % 12 + 1:02d}-{i % 28 + 1:02d}T09:45:00-04:00"} for i in range(n)]


class FakeModel:
    """Answers with a valid draft that names its writer, unless told to fail."""

    def __init__(self, name, sheet, fail=None, cost=0.02):
        self.name, self.sheet, self.fail, self.cost, self.calls = name, sheet, fail, cost, [{"model": name}]

    def __call__(self, system, user):
        if self.fail:
            raise ModelUnavailable(self.fail)
        return json.dumps({"paragraphs": _ok_draft(self.sheet) + [[f"Written in the style of {self.name}."]]})


def _items():
    a, b = _result(), _result()
    b.title = "second item"
    return [a, b]


def test_trades_are_picked_by_the_fixed_rule():
    pool = _saved()
    picked = ev.pick_trades(pool, lambda t: t["kind"])
    assert picked == ev.pick_trades(pool[::-1], lambda t: t["kind"])          # order of the files does not matter
    kinds = [t["kind"] for t in picked]
    assert {k: kinds.count(k) for k in ev.QUOTAS} == ev.QUOTAS
    days = [t["entry_time"][:10] for t in picked]
    assert len(set(days)) == 10 and not set(days) & ev.SEEN_DATES
    assert all([t["variant"] for t in picked].count(v) <= ev.MAX_PER_VARIANT for v in "abcdef")


def test_too_few_trades_stop_the_comparison():
    with pytest.raises(SystemExit):
        ev.pick_trades(_saved(5), lambda t: t["kind"])


def test_texts_are_written_once_and_never_again(tmp_path):
    path, asked = tmp_path / "texts.json", []

    def make(name):
        asked.append(name)
        return FakeModel(name, _result())

    assert ev.write_texts(_items(), path, 1.0, make) == ""
    first = path.read_text(encoding="utf-8")
    assert ev.write_texts(_items(), path, 1.0, make) == "" and path.read_text(encoding="utf-8") == first
    assert asked == ["gemini", "sonnet", "opus"] * 2


def test_spending_limit_stops_before_the_next_text(tmp_path):
    path = tmp_path / "texts.json"
    why = ev.write_texts(_items(), path, 0.15, lambda name: FakeModel(name, _result(), cost=0.06))
    assert "limit is $0.15" in why
    data = ev._load(path)
    assert sum(t["cost"] for x in data.values() for t in x["texts"].values()) <= 0.15


def test_technical_stop_is_not_a_failed_attempt_but_a_declined_request_is(tmp_path):
    path = tmp_path / "texts.json"
    why = ev.write_texts(_items(), path, 1.0, lambda name: FakeModel(name, _result(), fail="no connection"))
    assert "no connection" in why
    assert all(set(x["texts"]) == {"template"} for x in ev._load(path).values())
    assert ev.write_texts(_items(), path, 1.0, lambda name: FakeModel(name, _result(), fail=DECLINED)) == ""
    entry = ev._load(path)[_result().title]
    assert entry["texts"]["opus"]["source"] == "template" and len(entry["order"]) == 1      # same text, shown once


def test_rating_hides_the_writers_and_can_be_continued(tmp_path):
    ev.write_texts(_items(), tmp_path / "t.json", 1.0, lambda name: FakeModel("the author", _result()))
    data, path, shown = ev._load(tmp_path / "t.json"), tmp_path / "r.json", []
    replies = iter(["9", "f", "4", "n", "q"])
    assert ev.rate_texts(data, path, lambda q: next(replies), shown.append) is False
    saved = ev._load(path)
    assert sum(len(x) for x in saved.values()) == 1
    replies = iter(["3", "y"] * 10)
    assert ev.rate_texts(data, path, lambda q: next(replies), shown.append) is True
    assert not any(w in x.lower() for x in shown for w in ("opus", "sonnet", "gemini", "template", "cost"))


def _rated(scores, wrong=None):
    """data and ratings for texts named after their writer; scores = {writer: [per item]}."""
    n = len(next(iter(scores.values())))
    data = {str(i): {"texts": {w: {"text": w, "source": "model", "rejected": [], "cost": 0.0, "answered_by": []}
                               for w in ev.WRITERS}, "order": ["opus", "template", "gemini", "sonnet"]} for i in range(n)}
    ratings = {str(i): {str(k): {"score": scores[w][i], "wrong": i < (wrong or {}).get(w, 0)}
                        for k, w in enumerate(["opus", "template", "gemini", "sonnet"])} for i in range(n)}
    return data, ratings


def _scores(template, gemini, sonnet, opus):
    return {"template": [template] * 4, "gemini": [gemini] * 4, "sonnet": [sonnet] * 4, "opus": [opus] * 4}


@pytest.mark.parametrize("scores, wrong, chosen", [
    (_scores(3, 3, 4, 5), {}, "opus"),
    ({**_scores(3, 3, 5, 5), "sonnet": [5, 5, 5, 4]}, {}, "sonnet"),        # within 0.3: the cheaper one
    ({**_scores(3, 5, 5, 5), "gemini": [5, 5, 5, 4]}, {}, "gemini"),        # good enough and free
    (_scores(4, 4, 4, 4), {}, "template"),
    (_scores(3, 3, 4, 5), {"opus": 2}, "sonnet"),                           # too many wrong statements
    (_scores(3, 5, 4, 5), {"gemini": 2}, "opus"),
    (_scores(3, 3, 4, 5), {"opus": 1}, "opus"),
    (_scores(3, 3, 4, 5), dict.fromkeys(ev.WRITERS, 2), None),
])
def test_the_rule_chooses_the_cheapest_good_writer(scores, wrong, chosen):
    s = ev.summarize(*_rated(scores, wrong))
    assert s["chosen"] == chosen
    assert "Chosen by the rule" in ev.report_text(s, 4)


def test_the_spending_limit_never_holds_back_a_free_writer(tmp_path):
    path = tmp_path / "texts.json"
    why = ev.write_texts(_items()[:1], path, 0.05, lambda name: FakeModel(name, _result(), cost=0.0))
    assert "limit is $0.05" in why
    assert set(ev._load(path)[_result().title]["texts"]) == {"template", "gemini"}
