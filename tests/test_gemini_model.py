# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for explain/gemini_model.py against a fake server: nothing is sent anywhere."""

import json

import pytest
import requests

from explain.gemini_model import GEMINI_MODEL, WAITS, GeminiModel
from explain.online_model import DECLINED, OnlineModel, connect
from explain.writer import SYSTEM, explain
from tests.test_explain import _ok_draft, _result

SHEET = _result()
GOOD = json.dumps({"paragraphs": _ok_draft(SHEET)})
KEY = "secret-test-key"


class Reply:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


def _reply(text=GOOD, status="completed"):
    steps = [{"type": "thought", "signature": "s"}]
    if text is not None:
        steps.append({"type": "model_output", "content": [{"type": "text", "text": text}]})
    return Reply(200, {"model": GEMINI_MODEL, "status": status, "steps": steps,
                       "usage": {"total_input_tokens": 1500, "total_output_tokens": 400, "total_thought_tokens": 600}})


def _error(status, code, message="server text"):
    return Reply(status, {"error": {"code": code, "message": message}})


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)


def _model(replies):
    seen, waits, queue = [], [], list(replies)

    def post(url, json, headers, timeout):
        seen.append({"url": url, "body": json, "headers": headers})
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    return GeminiModel(post=post, sleep=waits.append), seen, waits


def test_good_draft_is_used_and_free():
    model, seen, _ = _model([_reply()])
    e = explain(SHEET, model)
    assert e.source == "model" and "-0.10R" in e.text and len(seen) == 1
    assert model.cost == 0.0
    assert model.calls == [{"model": GEMINI_MODEL, "input_tokens": 1500, "output_tokens": 1000}]


def test_request_holds_only_the_instructions_and_the_facts():
    model, seen, _ = _model([_reply()])
    explain(SHEET, model)
    body = seen[0]["body"]
    assert set(body) == {"model", "system_instruction", "input", "store", "generation_config", "response_format"}
    assert body["model"] == "gemini-helium" and body["system_instruction"] == SYSTEM and body["store"] is False
    assert json.loads(body["input"]) == SHEET.to_dict()
    assert body["generation_config"]["thinking_level"] == "high"
    assert KEY not in json.dumps(body) and KEY not in seen[0]["url"]
    assert seen[0]["headers"]["x-goog-api-key"] == KEY


@pytest.mark.parametrize("first", [_reply('{"paragraphs": [["cut', "incomplete"), _reply(None), Reply(200, None),
                                   _reply(json.dumps({"paragraphs": [["It lost 5R."]]}))])
def test_bad_drafts_are_tried_again(first):
    model, seen, _ = _model([first, _reply()])
    e = explain(SHEET, model)
    assert e.source == "model" and len(seen) == 2 and len(e.rejected) == 1


@pytest.mark.parametrize("reply, reason", [
    (_error(400, "safety"), DECLINED),
    (_error(200, "content_blocked"), DECLINED),
    (_error(401, "authentication"), "not accepted"),
    (_error(429, "quota_exceeded"), "daily limit"),
    (_error(400, "invalid_request"), "error 400"),
    (Reply(502, None), "error 502"),
    (requests.ConnectionError("offline"), "no connection"),
])
def test_service_problems_fall_back_to_the_template_at_once(reply, reason):
    model, seen, waits = _model([reply])
    e = explain(SHEET, model)
    assert e.source == "template" and reason in e.unavailable and len(seen) == 1 and not waits


def test_a_busy_service_is_asked_again_after_a_pause():
    model, seen, waits = _model([_error(429, "rate_limit_exceeded"), _error(503, "service_unavailable"), _reply()])
    assert explain(SHEET, model).source == "model"
    assert waits == list(WAITS) and len(seen) == 3
    model, seen, waits = _model([_error(429, "rate_limit_exceeded")] * 3)
    assert "limit was reached" in explain(SHEET, model).unavailable and len(seen) == 3


def test_missing_key_is_reported_without_a_request(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    model, seen, _ = _model([])
    assert "no Google key" in explain(SHEET, model).unavailable and not seen


def test_the_key_never_shows_up_in_a_message():
    model, _, _ = _model([_error(403, "permission_denied", f"key {KEY} is restricted")])
    assert KEY not in explain(SHEET, model).unavailable


def test_names_lead_to_the_right_connection():
    assert connect("gemini").model == GEMINI_MODEL and connect("gemini-x").model == "gemini-x"
    pytest.importorskip("anthropic")
    assert isinstance(connect("sonnet"), OnlineModel) and connect("sonnet").model == "claude-sonnet-5-6"
