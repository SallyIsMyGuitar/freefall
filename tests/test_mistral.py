"""Mistral as the planner and for speech-to-text."""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest
from test_firstrun import _clear_keys

from freefall.audio import stt as stt_mod
from freefall.cli import MISTRAL_STT, serve_notes
from freefall.commands import NORM1000
from freefall.config import Config
from freefall.providers import _http, get_provider
from freefall.providers.base import Frame, Message, ProviderError

SPEC = "mistral:mistral-5-flash"


def _stream(monkeypatch, chunks: list[dict]) -> tuple[str, httpx.Request, object]:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def run():
        p = get_provider(SPEC, Config())
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            with patch.object(_http, "client", return_value=c):
                return "".join([t async for t in p.stream([Message("user", "hi")], max_tokens=100)]), p

    text, p = asyncio.run(run())
    return text, seen[0], p


def test_only_the_answer_is_read_not_the_reasoning(monkeypatch):
    def delta(content, **more):
        return {"choices": [{"delta": {"content": content}, **more}]}

    think = {"type": "thinking", "thinking": [{"type": "text", "text": "click 1 1"}]}
    text, req, p = _stream(
        monkeypatch,
        [
            delta(""),
            delta([think]),
            delta([{**think, "closed": True}, {"type": "text", "text": "click "}]),
            delta("500 500\n"),
            {**delta("", finish_reason="stop"), "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
        ],
    )
    assert text == "click 500 500\n"
    assert (p.timing.input_tokens, p.timing.output_tokens) == (7, 3)
    assert str(req.url) == "https://api.mistral.ai/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer test-key"


@pytest.mark.parametrize("spec", [SPEC, "mistral:mistral-5-nano"])
def test_the_request_asks_for_little_reasoning_and_leaves_room_for_it(spec):
    p = get_provider(spec, Config())
    body = p.payload([Message("user", "hi")], [Frame(jpeg=b"x", width=1, height=1, t=0.0)], 600)
    assert body["reasoning_effort"] == "low" and body["max_tokens"] > 600
    assert "stream_options" not in body  # not in Mistral's API
    assert "temperature" not in body  # HTTP 400: controlled by reasoning_effort
    assert body["messages"][-1]["content"][0]["type"] == "image_url"
    assert p.coordinate_space == NORM1000
    assert get_provider(spec, Config(reasoning_effort="high")).payload([], [], 1)["reasoning_effort"] == "high"


def test_no_key_is_said_plainly(monkeypatch):
    _clear_keys(monkeypatch)
    with pytest.raises(ProviderError, match="MISTRAL_API_KEY"):
        get_provider(SPEC, Config()).headers()


def test_voice_goes_to_mistral_when_it_is_the_planner(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("MISTRAL_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")  # not even with this one set
    cfg = Config(provider=SPEC, decider="local")
    assert any(MISTRAL_STT in n for n in serve_notes(cfg)) and cfg.stt == MISTRAL_STT


@pytest.mark.parametrize(
    "cfg",
    [
        Config(provider=SPEC, decider="local", stt="whisper-local"),
        Config(provider=SPEC, decider="local", named=frozenset({"stt"})),
        Config(provider="openai:gpt-6-luna", decider="local"),
    ],
)
def test_a_chosen_speech_to_text_or_another_planner_is_left_alone(monkeypatch, cfg):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("MISTRAL_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    before = cfg.stt
    serve_notes(cfg)
    assert cfg.stt == before


def test_transcription_request(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"text": " öffne die Einstellungen ", "language": None, "segments": []})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            with patch.object(stt_mod, "client", return_value=c):
                rec = stt_mod.make_stt(MISTRAL_STT, Config(stt_language="de"))
                return await rec.transcribe(b"\0\0" * 2400, 24000), rec.last_request

    text, form = asyncio.run(run())
    assert text == "öffne die Einstellungen"
    assert form == {"model": "voxtral-mini-transcribe-3-1", "language": "de"}
    assert str(seen[0].url) == "https://api.mistral.ai/v1/audio/transcriptions"
