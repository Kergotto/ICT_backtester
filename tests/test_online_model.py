# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for explain/online_model.py. The real SDK runs against a fake server: nothing is sent or billed."""

import json

import pytest

from explain.online_model import DEFAULT_MODEL, OnlineModel
from explain.writer import explain
from tests.test_explain import _ok_draft, _result
from tools.explain_saved import source_note

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

SHEET = _result()
GOOD = json.dumps({"paragraphs": _ok_draft(SHEET)})


def _reply(text=GOOD, stop="end_turn", model=DEFAULT_MODEL, iterations=None):
    usage = {"input_tokens": 1500, "output_tokens": 1000}
    if iterations:
        usage["iterations"] = iterations
    content = [{"type": "thinking", "thinking": "", "signature": "s"}]
    if text is not None:
        content.append({"type": "text", "text": text})
    return 200, {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": content,
                 "stop_reason": stop, "stop_sequence": None, "usage": usage}


def _error(status, kind):
    return status, {"type": "error", "error": {"type": kind, "message": "server text"}}


def _model(replies, name=DEFAULT_MODEL):
    """An OnlineModel whose server answers with `replies` in turn, and the list of requests it received."""
    seen, queue = [], list(replies)

    def handler(request):
        seen.append(request)
        status, body = queue.pop(0)
        return httpx2.Response(status, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return OnlineModel(name, client=anthropic.Anthropic(api_key="test-key", http_client=http, max_retries=0)), seen


def test_good_draft_is_used_and_priced():
    model, seen = _model([_reply()])
    e = explain(SHEET, model)
    assert e.source == "model" and "-0.10R" in e.text and len(seen) == 1
    assert model.cost == pytest.approx((1500 * 4 + 1000 * 20) / 1e6)
    assert "written by claude-opus-5-6" in source_note(e, model) and "$0.026" in source_note(e, model)


def test_request_holds_only_the_instructions_and_the_facts():
    model, seen = _model([_reply()])
    explain(SHEET, model)
    body = json.loads(seen[0].content)
    assert body["model"] == DEFAULT_MODEL and body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]
    assert set(body) == {"model", "max_tokens", "system", "messages", "output_config", "fallbacks"}
    assert len(body["messages"]) == 1
    assert json.loads(body["messages"][0]["content"]) == SHEET.to_dict()


def test_short_names_and_models_without_a_fallback():
    model, seen = _model([_reply(model="claude-haiku-5-5")], "haiku")
    explain(SHEET, model)
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-haiku-5-5" and "fallbacks" not in body


def test_rejected_draft_goes_back_with_its_problems():
    model, seen = _model([_reply(json.dumps({"paragraphs": [["It lost 5R."]]})), _reply()])
    e = explain(SHEET, model)
    second = json.loads(seen[1].content)["messages"][0]["content"]
    assert e.source == "model" and len(e.rejected) == 1
    assert "It lost 5R." in second and "number was typed" in second
    assert model.cost == pytest.approx(2 * 0.026)


@pytest.mark.parametrize("stop, text", [("max_tokens", '{"paragraphs": [["cut'), ("schema_enforcement_failed", None),
                                        ("end_turn", None)])
def test_unfinished_replies_are_tried_again(stop, text):
    model, seen = _model([_reply(text, stop), _reply()])
    e = explain(SHEET, model)
    assert e.source == "model" and len(seen) == 2 and len(e.rejected) == 1


@pytest.mark.parametrize("reply, reason", [
    (_reply(None, "refusal"), "declined"),
    (_error(401, "authentication_error"), "not accepted"),
    (_error(429, "rate_limit_error"), "limit was reached"),
    (_error(400, "invalid_request_error"), "error 400"),
    (_error(529, "overloaded_error"), "error 529"),
])
def test_service_problems_fall_back_to_the_template_at_once(reply, reason):
    model, seen = _model([reply])
    e = explain(SHEET, model)
    assert e.source == "template" and reason in e.unavailable and len(seen) == 1
    assert e.text == explain(SHEET).text and reason in source_note(e, model)


def test_no_connection_falls_back_to_the_template():
    def handler(request):
        raise httpx2.ConnectError("offline")

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    model = OnlineModel(client=anthropic.Anthropic(api_key="test-key", http_client=http, max_retries=0))
    assert "no connection" in explain(SHEET, model).unavailable


@pytest.mark.parametrize("own_folder", [False, True])     # the SDK reports the two cases differently
def test_missing_credential_is_reported_without_a_request(monkeypatch, tmp_path, own_folder):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name in ("APPDATA", "HOME", "USERPROFILE", "XDG_CONFIG_HOME"):      # hides a sign-in on this computer
        monkeypatch.setenv(name, str(tmp_path))
    if own_folder:
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    sent, real = [], anthropic.Anthropic
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(lambda r: sent.append(r)))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: real(http_client=http, **kw))
    e = explain(SHEET, OnlineModel())
    assert e.source == "template" and "no API key or sign-in" in e.unavailable
    assert not sent


def test_cost_covers_every_model_that_ran():
    steps = [{"type": "message", "model": "claude-opus-5-6", "input_tokens": 1000, "output_tokens": 0,
              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
             {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1000, "output_tokens": 1000,
              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}]
    model, _ = _model([_reply(model="claude-opus-4-8", iterations=steps)])
    e = explain(SHEET, model)
    assert model.cost == pytest.approx((1000 * 4 + 1000 * 5 + 1000 * 25) / 1e6)
    assert "written by claude-opus-4-8" in source_note(e, model)


def test_unlisted_model_has_no_invented_price():
    model, _ = _model([_reply(model="some-new-model")], "some-new-model")
    e = explain(SHEET, model)
    assert model.cost is None and "cost: unknown" in source_note(e, model)
