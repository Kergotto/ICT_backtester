# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The online language model behind explain(): one request per draft, through the provider's own SDK.

The credential is read from the environment by the SDK and never appears in this project. Only the
instructions and the fact sheet are sent: no code, no price data, nothing about the user.
Every request costs money, so a model is only used when the caller passes one to explain().
"""

from typing import Any, Dict, List, Optional

from explain.writer import ModelUnavailable

DEFAULT_MODEL = "claude-opus-5-6"
SHORT_NAMES = {"opus": "claude-opus-5-6", "sonnet": "claude-sonnet-5-6",
               "fable": "claude-fable-5-2", "haiku": "claude-haiku-5-5"}

# US dollars per million tokens (input, output), list prices of 2026-12-10. Only used to print a cost
# estimate. The older models are here because a declined request may be answered by one of them.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0), "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0), "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0), "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
DECLINED = "the model declined the request"
NO_FALLBACK = {"claude-haiku-5-5"}      # the provider offers no substitute model for these

SCHEMA = {"type": "object",
          "properties": {"paragraphs": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
          "required": ["paragraphs"], "additionalProperties": False}


class OnlineModel:
    """Callable (system_text, user_text) -> reply_text that also counts tokens and cost."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client: Any = None):
        self.model = SHORT_NAMES.get(model, model)
        self.effort = effort
        self.calls: List[Dict[str, Any]] = []      # model, input_tokens, output_tokens of each billed step
        try:
            import anthropic
        except ImportError as e:
            raise ModelUnavailable("the 'anthropic' package is missing: pip install -r requirements.txt") from e
        self._sdk = anthropic
        self._client = client

    @property
    def cost(self) -> Optional[float]:
        """Estimated US dollars so far, or None if a model without a listed price was used."""
        if any(c["model"] not in PRICES for c in self.calls):
            return None
        return sum(c["input_tokens"] * PRICES[c["model"]][0] + c["output_tokens"] * PRICES[c["model"]][1]
                   for c in self.calls) / 1e6

    def __call__(self, system: str, user: str) -> str:
        response = self._request(system, user)
        self._count(response)
        if response.stop_reason == "refusal":
            raise ModelUnavailable(DECLINED)
        if response.stop_reason != "end_turn":     # cut off, or never matched the schema: a new try can work
            raise ValueError(f"the reply was not finished ({response.stop_reason})")
        texts = [b.text for b in response.content if b.type == "text"]
        if not texts:
            raise ValueError("the reply is empty")
        return texts[-1]

    def _request(self, system: str, user: str) -> Any:
        sdk = self._sdk
        extra: Dict[str, Any] = {}
        if self.model not in NO_FALLBACK:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            if self._client is None:
                self._client = sdk.Anthropic(timeout=120.0)
            return self._client.beta.messages.create(
                model=self.model, max_tokens=16000, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                **extra)
        except sdk.AuthenticationError as e:
            raise ModelUnavailable("the API key or sign-in was not accepted") from e
        except sdk.RateLimitError as e:
            raise ModelUnavailable(f"a rate or spending limit was reached: {e.message}") from e
        except sdk.APIStatusError as e:
            raise ModelUnavailable(f"the service answered with error {e.status_code}: {e.message}") from e
        except sdk.APIConnectionError as e:
            raise ModelUnavailable("no connection to the service") from e
        except sdk.CredentialsError as e:
            raise ModelUnavailable(f"no API key or sign-in could be read: {e}") from e
        except sdk.AnthropicError as e:
            raise ModelUnavailable(str(e)) from e
        except TypeError as e:                     # the SDK's way of saying that no credential was found
            if "authentication" not in str(e):
                raise
            raise ModelUnavailable("no API key or sign-in was found on this computer") from e

    def _count(self, response: Any) -> None:
        usage = response.usage
        # With a fallback, each model that ran has its own entry and its own price.
        steps = [s for s in (usage.iterations or []) if s.type in ("message", "fallback_message")]
        for s in steps or [usage]:
            self.calls.append({"model": getattr(s, "model", None) or (self.model if steps else response.model),
                               "input_tokens": s.input_tokens, "output_tokens": s.output_tokens})


def connect(name: str) -> Any:
    """The model behind a short name or a full model id."""
    if name.startswith("gemini"):
        from explain.gemini_model import GEMINI_MODEL, GeminiModel
        return GeminiModel(GEMINI_MODEL if name == "gemini" else name)
    return OnlineModel(name)
