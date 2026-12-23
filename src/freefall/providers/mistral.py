"""Mistral Chat Completions, streamed: `mistral:mistral-5-flash` and
`mistral:mistral-5-nano`, which both read images.

Both models always reason (effort `none` is refused) and default to high
effort, so Freefall asks for `low` unless config `reasoning_effort` says
otherwise. Reasoning tokens may count against `max_tokens`, so the request
leaves room for them on top of the turn's own budget."""

from __future__ import annotations

from typing import Any, Sequence

from ..commands import NORM1000
from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider

DEFAULT_EFFORT = "low"
# Reasoning tokens a turn may spend on top of its own max_tokens. Billed only when used.
REASONING_HEADROOM = 2048


class MistralProvider(OpenAICompatibleProvider):
    vendor = "mistral"

    def __init__(self, model: str, api_key: str | None, base_url: str, reasoning_effort: str = ""):
        super().__init__(model, api_key, base_url, reasoning_effort=reasoning_effort.strip() or DEFAULT_EFFORT)
        # A 0-1000 grid stays right when the service scales the screenshot
        # down before the model sees it; pixels would not. Config
        # `coordinate_space = "pixels"` switches it.
        self.coordinate_space = NORM1000

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no Mistral API key (set MISTRAL_API_KEY)")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens + REASONING_HEADROOM)
        # Not a field of Mistral's API; the last chunk carries `usage` anyway.
        del p["stream_options"]
        # Refused with HTTP 400: reasoning_effort controls it for these models.
        del p["temperature"]
        return p

    def delta_text(self, content: Any) -> str:
        """While it reasons, `content` is a list of `thinking` and `text`
        chunks; afterwards a plain string. Only the text is the answer."""
        if isinstance(content, list):
            return "".join(
                c["text"]
                for c in content
                if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)
            )
        return super().delta_text(content)


def create(model: str, config) -> MistralProvider:
    return MistralProvider(model, config.api_key("mistral"), config.base_url("mistral"), config.reasoning_effort)
