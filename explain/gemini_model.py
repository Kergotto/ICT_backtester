# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Google's free model behind explain(): one request per draft over plain HTTPS.

The key is read from the environment (GEMINI_API_KEY) and never appears in this project. Only the
instructions and the fact sheet are sent: no code, no price data, nothing about the user. On the free
tier Google may use what is sent to improve its products and people may read it.
"""

import os
import time
from typing import Any, Callable, Dict, List, Optional

from explain.online_model import DECLINED, SCHEMA
from explain.writer import ModelUnavailable

GEMINI_MODEL = "gemini-helium"
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
BLOCKED = {"safety", "recitation", "language", "prohibited_content", "spii", "blocklist", "content_blocked"}
WAITS = (5, 30)                 # seconds before a repeated request when the service is busy


class GeminiModel:
    """Callable (system_text, user_text) -> reply_text that also counts tokens. Same shape as OnlineModel."""

    def __init__(self, model: str = GEMINI_MODEL, thinking: str = "high", post: Optional[Callable] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.model = model
        self.thinking = thinking
        self.calls: List[Dict[str, Any]] = []
        self._post = post
        self._sleep = sleep

    @property
    def cost(self) -> float:
        """The free tier has no price. A Google project with billing switched on would be charged instead."""
        return 0.0

    def __call__(self, system: str, user: str) -> str:
        reply = self._request({
            "model": self.model, "system_instruction": system, "input": user, "store": False,
            "generation_config": {"thinking_level": self.thinking, "max_output_tokens": 16000},
            "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA}})
        usage = reply.get("usage") or {}
        self.calls.append({"model": reply.get("model") or self.model,
                           "input_tokens": usage.get("total_input_tokens", 0),
                           "output_tokens": usage.get("total_output_tokens", 0) + usage.get("total_thought_tokens", 0)})
        self._raise_if_blocked(reply)
        if reply.get("status") != "completed":     # cut off or failed: a new try can work
            raise ValueError(f"the reply was not finished ({reply.get('status')})")
        text = "".join(c.get("text", "") for s in reply.get("steps") or [] if s.get("type") == "model_output"
                       for c in s.get("content") or [] if c.get("type") == "text")
        if not text:
            raise ValueError("the reply is empty")
        return text

    @staticmethod
    def _raise_if_blocked(body: Dict[str, Any]) -> None:
        error = body.get("error")
        if isinstance(error, dict) and error.get("code") in BLOCKED:
            raise ModelUnavailable(DECLINED)

    def _request(self, body: Dict[str, Any]) -> Dict[str, Any]:
        import requests

        key = next((os.environ[k].strip() for k in KEY_NAMES if os.environ.get(k, "").strip()), "")
        if not key:
            raise ModelUnavailable(f"no Google key was found on this computer ({KEY_NAMES[0]})")
        headers = {"x-goog-api-key": key, "Api-Revision": API_REVISION}
        for wait in (*WAITS, None):
            try:
                r = (self._post or requests.post)(URL, json=body, headers=headers, timeout=180)
            except requests.RequestException as e:
                # Not chained: the original error could carry request details into a printed traceback.
                raise ModelUnavailable(f"no connection to the service ({type(e).__name__})") from None
            try:
                data = r.json()
            except ValueError:
                data = {}
            data = data if isinstance(data, dict) else {}
            if r.status_code == 200:
                if not data:
                    raise ValueError("the reply is not JSON")
                return data
            self._raise_if_blocked(data)
            error = data.get("error") if isinstance(data.get("error"), dict) else {}
            busy = r.status_code in (429, 500, 503) and error.get("code") != "quota_exceeded"
            if busy and wait is not None:
                self._sleep(wait)
                continue
            message = str(error.get("message", "")).replace(key, "[key]")
            if r.status_code == 429:
                raise ModelUnavailable(f"a rate or daily limit was reached: {message}")
            if r.status_code == 401:
                raise ModelUnavailable("the Google key was not accepted")
            raise ModelUnavailable(f"the service answered with error {r.status_code}: {message}")
        raise AssertionError("unreachable")
