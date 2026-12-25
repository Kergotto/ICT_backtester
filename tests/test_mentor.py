# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The review explained to the trader, its command and the comparison of writers. Invented reviews, nothing is sent anywhere."""

import copy
import json
import subprocess
import sys

import pytest

from explain.online_model import DECLINED
from explain.writer import ModelUnavailable
from review.findings import NO_EFFECT, SUPPORTED, TOO_FEW, WORTH_TESTING
from review.invented import invented_review
from review.mentor import (MAX_HIGHLIGHTS, check_mentor, finding_facts, highlights, review_facts, skipped_examples,
                           template_draft, tempting, write)
from review.report import review_data
from tools import mentor as cli
from tools import mentor_eval as ev


def _saved(seed, *weak):
    return json.loads(json.dumps(review_data(invented_review(seed, *weak))))


@pytest.fixture(scope="module")
def calm():
    d = _saved(4)
    assert not d["next_test"]
    return d


@pytest.fixture(scope="module")
def planted():
    return _saved(1, ("min_grade_A", 0.6), ("planned_rr", 0.6))


def _by_label(d, label):
    return next(f["id"] for f in d["findings"] if f["label"] == label)


def _with(sheet, sentence):
    """The template with its last paragraph replaced by one sentence, required facts kept in a harmless paragraph."""
    return [*template_draft(sheet)[:-1], [sentence]]


def _new_problems(sheet, sentence):
    base = check_mentor(_with(sheet, "Nothing more."), sheet)
    return [x for x in check_mentor(_with(sheet, sentence), sheet) if x not in base and not x.startswith("required")]


# --- facts and template

def test_template_passes_its_own_check_on_every_text(calm, planted):
    for d in (calm, planted, _saved(5, ("min_grade_A", 0.3), None), _saved(8, None, ("planned_rr", 0.25))):
        for sheet in [review_facts(d)] + [finding_facts(d, f["id"]) for f in d["findings"]]:
            e = write(sheet)
            assert e.source == "template" and "{" not in e.text
            assert set(sheet.required) <= set(sheet.facts)


def test_overview_talks_about_the_strongest_or_the_closest_finding(calm, planted):
    strong = highlights(planted)
    assert 1 <= len(strong) <= MAX_HIGHLIGHTS and {f["label"] for f in strong} <= {SUPPORTED, WORTH_TESTING}
    d = copy.deepcopy(calm)
    for f in d["findings"]:
        if f["label"] in (SUPPORTED, WORTH_TESTING):
            f["label"] = NO_EFFECT
    only, = highlights(d)
    assert only["p"] == min(f["p"] for f in d["findings"] if f["label"] == NO_EFFECT)
    for f in d["findings"]:
        f["label"] = TOO_FEW
    assert highlights(d) == []
    assert write(review_facts(d)).text


def test_most_misleading_rule_has_few_trades_and_a_striking_average(calm):
    d = copy.deepcopy(calm)
    rules = [f for f in d["findings"] if f["group"] == "rule" and f["label"] == TOO_FEW]
    for f in rules:
        f["only_b"], f["p"] = [10, 0.05], 0.5
    assert tempting(d) is None
    rules[0]["only_b"] = [10, -0.9]
    assert tempting(d)["id"] == rules[0]["id"]
    assert "{trap_label}" in " ".join(sum(template_draft(review_facts(d)), []))


def test_direction_words_follow_the_sign(calm):
    d = copy.deepcopy(calm)
    f = next(x for x in d["findings"] if x["id"] == "min_grade_A")
    f["all"]["value"], f["ci"] = -0.10, [-0.25, 0.05]
    facts = finding_facts(d, "min_grade_A").facts
    assert facts["difference"].text == "0.10R per trade lower with the rule on than with it off"
    assert facts["range"].text == "from 0.25R lower to 0.05R higher with the rule on"


def test_next_step_is_the_one_the_program_chose(calm, planted):
    assert "keep the rules as they are" in review_facts(calm).facts["next_step"].text
    s = review_facts(planted)
    assert planted["last_day"] in s.facts["next_step"].text and "until_then" in s.required
    chosen = planted["next_test"]["id"]
    assert finding_facts(planted, chosen).facts["next_step"].text == s.facts["next_step"].text
    other = next(f["id"] for f in planted["findings"] if f["id"] != chosen)
    assert "change nothing here" in finding_facts(planted, other).facts["next_step"].text


def test_descriptions_do_not_tempt_a_writer_to_type_a_percentage(calm, planted):
    for d in (calm, planted):
        for sheet in [review_facts(d)] + [finding_facts(d, f["id"]) for f in d["findings"]]:
            assert not [x for x in sheet.to_dict()["facts"] if "%" in x["meaning"]]


def test_unknown_finding_is_named(calm):
    with pytest.raises(ValueError, match="nope"):
        finding_facts(calm, "nope")


# --- the check

@pytest.mark.parametrize("sentence, part", [
    ("This rule helps you.", "more certain"),
    ("The rule clearly hurts the result.", "more certain"),
    ("There is no doubt that this rule helps.", "more certain"),
    ("It not only saves money.", "more certain"),
    ("No question, switch it off.", "suggests an action"),
    ("The average was {difference}.", "without its label"),
    ("The label is {label} and the average was {difference} because the market was wild.", "states a reason"),
    ("{idea}.", "told as a fact"),
    ("You could switch it off.", "suggests an action"),
    ("Try a looser version.", "suggests an action"),
    ("It might be worth testing a looser version.", "suggests an action"),
    ("You should wait.", "gives advice"),
    ("It happened in two years.", "typed instead"),
    ("The average moved by 0.1.", "a number was typed"),
])
def test_bad_sentences_are_rejected(calm, sentence, part):
    s = finding_facts(calm, _by_label(calm, NO_EFFECT))
    assert any(part in x for x in _new_problems(s, sentence)), _new_problems(s, sentence)


@pytest.mark.parametrize("sentence", [
    "It may help you, but this data cannot show it.",
    "The idea was that {idea}.",
    "Do not switch it off because of this.",
    "The average was {difference}, labelled {label}, so luck could explain it.",
    "Nothing here says that the rule works.",
])
def test_careful_sentences_pass(calm, sentence):
    assert _new_problems(finding_facts(calm, _by_label(calm, NO_EFFECT)), sentence) == []


def test_only_a_supported_finding_may_sound_real(planted):
    text = "It gave a better average: {difference}, and the label is {label}."
    assert _new_problems(finding_facts(planted, _by_label(planted, SUPPORTED)), text) == []
    assert _new_problems(finding_facts(planted, _by_label(planted, NO_EFFECT)), text)


def test_typed_rule_name_is_rejected_in_the_overview(calm):
    assert any("typed instead" in x for x in _new_problems(review_facts(calm), "Look at Setup grading once more."))


# --- the model

def _reply(draft):
    return json.dumps({"paragraphs": draft})


def test_model_flow(calm):
    s = finding_facts(calm, "min_grade_A")
    good, seen = template_draft(s) , []
    bad = [["This rule helps you."]]

    def model(replies):
        it = iter(replies)

        def call(system, user):
            seen.append(user)
            return next(it)
        return call

    assert write(s, model([_reply(good)])).source == "model"
    e = write(s, model([_reply(bad), _reply(good)]))
    assert e.source == "model" and len(e.rejected) == 1 and "more certain" in seen[-1]
    assert write(s, model(["no json", _reply(bad)])).source == "template"

    def broken(system, user):
        raise ModelUnavailable("no connection")
    e = write(s, broken)
    assert (e.source, e.unavailable, e.rejected) == ("template", "no connection", [])


# --- examples and the command

def test_examples_are_the_latest_skipped_trades():
    t = lambda day, symbol="ES": {"symbol": symbol, "entry_time": f"{day}T09:45:00-04:00"}  # noqa: E731
    on = [t("2024-01-02"), t("2026-05-05")]
    off = [t("2024-01-02"), t("2025-03-03"), t("2026-05-05", "NQ"), t("2023-01-01")]
    assert skipped_examples(on, off, 2) == [t("2026-05-05", "NQ"), t("2025-03-03")]
    assert skipped_examples(on, on, 2) == []


@pytest.fixture
def saved_file(calm, tmp_path, monkeypatch):
    path = tmp_path / "review.json"
    path.write_text(json.dumps(calm), encoding="utf-8")
    monkeypatch.setattr(cli, "read_review", lambda: json.loads(path.read_text(encoding="utf-8")))
    monkeypatch.setattr(cli, "with_numbers", lambda d: d)


def test_command_uses_no_model_unless_asked(saved_file, monkeypatch, capsys):
    def never(*a):
        raise AssertionError("a model was contacted")
    monkeypatch.setattr(cli, "connect", never)
    for args in (["review"], ["finding", "min_grade_A"], ["list"], ["review", "--prompt"], ["review", "--facts"],
                 ["review", "--long"], ["finding", "min_grade_A", "--long"], ["review", "--long", "--prompt"]):
        cli.main(args)
        assert capsys.readouterr().out.strip()
    with pytest.raises(AssertionError):
        cli.main(["review", "--model", "opus"])


def test_command_says_when_a_description_is_a_draft_and_shows_examples(saved_file, monkeypatch, capsys):
    monkeypatch.setattr(cli, "example_texts", lambda rule, n: [f"{rule} example"] * n)
    cli.main(["finding", "min_grade_A", "--examples", "2"])
    out = capsys.readouterr().out
    assert cli.EXAMPLE_NOTE in out and "2. min_grade_A example" in out
    assert ("not confirmed" in out) is not cli.CARDS["min_grade_A"].checked
    with pytest.raises(SystemExit, match="only for rules"):
        cli.main(["finding", "grade_a_only", "--examples", "1"])


def test_no_saved_review_is_said_plainly(tmp_path):
    with pytest.raises(SystemExit, match="no saved review"):
        cli.read_review(tmp_path / "missing.json")


# --- the comparison of writers

class FakeModel:
    def __init__(self, name, draft, fail=None, cost=0.02):
        self.draft, self.fail, self.cost, self.calls = draft, fail, cost, [{"model": name}]

    def __call__(self, system, user):
        if self.fail:
            raise ModelUnavailable(self.fail)
        return _reply(self.draft)


@pytest.fixture(scope="module")
def two(calm):
    return [(x, finding_facts(calm, x)) for x in ("min_grade_A", "grading")]


def _maker(two, **kw):
    """Every model answers with the template's text plus a sentence of its own."""
    count = {}

    def make(name):
        count[name] = count.get(name, 0) + 1
        draft = template_draft(two[count[name] - 1][1])
        return FakeModel(name, [*draft[:-1], [*draft[-1], f"Written in the style of {name}."]], **kw)
    make.count = count
    return make


def test_items_follow_the_fixed_rule(calm):
    d = copy.deepcopy(calm)
    f = next(x for x in d["findings"] if x["group"] == "rule" and x["label"] == TOO_FEW)
    f["only_b"], f["p"] = [10, -2.0], 0.5
    got = ev.items(d)
    assert len(got) == 5 and got[2][1].title == ev.finding_facts(d, f["id"]).title
    assert [("INVENTED" in title) for title, _ in got] == [False, False, False, True, True]
    assert "until_then" in got[4][1].facts
    assert [s.to_dict() for _, s in got] == [s.to_dict() for _, s in ev.items(d)]


def test_texts_are_written_once(two, tmp_path):
    path, make = tmp_path / "texts.json", _maker(two)
    assert ev.write_texts(two, path, 1.0, make) == ""
    first = path.read_text(encoding="utf-8")
    assert ev.write_texts(two, path, 1.0, make) == "" and path.read_text(encoding="utf-8") == first
    assert make.count == {"gemini": 2, "sonnet": 2, "opus": 2}
    other = [(two[0][0], two[1][1]), two[1]]
    assert "changed" in ev.write_texts(other, path, 1.0, make)


def test_limit_and_technical_stops(two, tmp_path):
    assert "limit is $0.20" in ev.write_texts(two, tmp_path / "a.json", 0.20, _maker(two, cost=0.06))
    assert "no connection" in ev.write_texts(two, tmp_path / "b.json", 1.0, _maker(two, fail="no connection"))
    assert ev.write_texts(two, tmp_path / "c.json", 1.0, _maker(two, fail=DECLINED)) == ""


def test_rating_can_stop_and_continue_without_names(two, tmp_path):
    texts, marks, shown = tmp_path / "t.json", tmp_path / "m.json", []
    ev.write_texts(two, texts, 1.0, _maker(two))
    data = ev._load(texts)
    answers = iter(["4", "x", "f", "n", "n", "q"])
    assert not ev.rate_texts(data, marks, lambda q: next(answers), shown.append)
    assert not ev.rated(data, ev._load(marks))
    assert ev._load(marks)[two[0][0]] == {"0": {"score": 4, "wrong": False, "too_sure": False}}
    assert ev.rate_texts(data, marks, lambda q: "3" if "1 (no)" in q else "n", shown.append)
    assert ev.rated(data, ev._load(marks))
    assert not any("rejected" in x or "answered" in x for x in shown)


def _marks(per_writer):
    data = {f"i{n}": {"order": list(ev.WRITERS), "texts": {w: {"text": w, "source": "model", "rejected": [], "cost": 0.0,
                                                              "answered_by": []} for w in ev.WRITERS}} for n in range(5)}
    ratings = {t: {str(k): {"score": per_writer[w][0][n], "wrong": n < per_writer[w][1], "too_sure": n < per_writer[w][2]}
                   for k, w in enumerate(ev.WRITERS)} for n, t in enumerate(data)}
    return data, ratings


@pytest.mark.parametrize("scores, chosen", [
    ({"template": ([3] * 5, 0, 0), "gemini": ([4] * 5, 0, 0), "sonnet": ([4] * 5, 0, 0), "opus": ([4, 4, 4, 4, 5], 0, 0)}, "gemini"),
    ({"template": ([3] * 5, 0, 0), "gemini": ([4] * 5, 0, 2), "sonnet": ([4] * 5, 1, 1), "opus": ([5] * 5, 0, 0)}, "opus"),
    ({w: ([5] * 5, 2, 0) for w in ev.WRITERS}, None),
])
def test_the_rule_chooses(scores, chosen):
    s = ev.summarize(*_marks(scores))
    assert s["chosen"] == chosen and ev.report_text(s, 5)


def test_writing_refuses_without_the_tag(monkeypatch):
    monkeypatch.setattr(ev, "tag_problems", lambda: ["tag missing"])
    monkeypatch.setattr(ev, "connect", lambda *a: pytest.fail("a model was contacted"))
    with pytest.raises(SystemExit, match="Refusing"):
        ev.main(["write", "--budget", "1"])


def test_commands_start_from_the_command_line():
    for tool in ("mentor", "mentor_eval"):
        r = subprocess.run([sys.executable, f"tools/{tool}.py", "--help"], cwd=cli.ROOT, capture_output=True)
        assert r.returncode == 0
