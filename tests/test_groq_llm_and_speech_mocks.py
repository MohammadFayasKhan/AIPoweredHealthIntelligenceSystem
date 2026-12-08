"""Tests for Groq LLM & Speech services using deterministic mocks (plus audio validation & language fallback)."""

import httpx
import pytest

from backend.app.services.groq_llm import GroqLLMService, strip_reasoning_blocks
from backend.app.services.groq_speech import GroqSpeechError, GroqSpeechService


def test_strip_qwen_think_blocks():
    raw = "<think>internal reasoning</think>\nFinal grounded answer [C1]."
    assert strip_reasoning_blocks(raw) == "Final grounded answer [C1]."


@pytest.mark.asyncio
async def test_groq_llm_mock_response(monkeypatch):
    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "model": "qwen/qwen3.8-27b",
                "choices": [{"message": {"content": "<think>check</think>SpO2 is 95-100% [C1]."}}],
                "usage": {"total_tokens": 25},
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    svc = GroqLLMService(api_key="gsk_test_mock_key")
    res = await svc.chat_completion([{"role": "user", "content": "test"}])
    assert res["content"] == "SpO2 is 95-100% [C1]."
    assert res["model"] == "qwen/qwen3.8-27b"


@pytest.mark.asyncio
async def test_groq_speech_validation_and_multilingual_fallback():
    speech = GroqSpeechService()
    with pytest.raises(GroqSpeechError):
        await speech.transcribe(b"tiny", filename="tiny.wav")

    # Non-English TTS must return honest fallback rather than crashing or faking audio
    wav, reason, _ = await speech.synthesize("Namaste", voice="troy", language="hi")
    assert wav is None
    assert reason is not None
    assert "English only" in reason
