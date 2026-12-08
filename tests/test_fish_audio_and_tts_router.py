"""
Tests for Fish Audio TTS integration, unified TTS provider router, strict Groq isolation,
non-paid health probes, binary audio signature validation, and settings persistence.
"""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app import app
from backend.app.config import settings
from backend.app.services.fish_speech import (
    FishAudioTTSService,
    FishSpeechError,
    validate_fish_audio_bytes,
)
from backend.app.services.groq_llm import groq_llm_service
from backend.app.services.groq_speech import groq_speech_service
from backend.app.services.tts_router import (
    TTSRoutingError,
    normalize_provider_name,
    synthesize_with_provider,
)

FAKE_MP3_BYTES = b"\xff\xfb\x90\xc4" + (b"\x00" * 128)
FAKE_WAV_BYTES = b"RIFF" + b"\x90\x00\x00\x00" + b"WAVEfmt " + (b"\x00" * 120)


def test_normalize_provider_name_accepts_expected_aliases():
    assert normalize_provider_name("groq") == "groq"
    assert normalize_provider_name("GROQ") == "groq"
    assert normalize_provider_name("fish_audio") == "fish_audio"
    assert normalize_provider_name("fish-audio") == "fish_audio"
    assert normalize_provider_name("fish") == "fish_audio"
    assert normalize_provider_name("unknown") == ""


def test_validate_fish_audio_bytes_rejects_text_json_and_truncated_bodies():
    assert validate_fish_audio_bytes(FAKE_MP3_BYTES, "audio/mpeg", "mp3") == "audio/mpeg"
    assert validate_fish_audio_bytes(b"ID3" + (b"\x00" * 100), "audio/mpeg", "mp3") == "audio/mpeg"
    assert validate_fish_audio_bytes(FAKE_WAV_BYTES, "audio/wav", "wav") == "audio/wav"

    with pytest.raises(FishSpeechError, match="non-audio text/JSON"):
        validate_fish_audio_bytes(b'{"error": "rate limit"}' + b" " * 80, "application/json", "mp3")

    with pytest.raises(FishSpeechError, match="non-audio text/JSON"):
        validate_fish_audio_bytes(b"<html>bad gateway</html>" + b" " * 80, "text/html", "mp3")

    with pytest.raises(FishSpeechError, match="truncated"):
        validate_fish_audio_bytes(b"\xff\xfb\x90", "audio/mpeg", "mp3")

    with pytest.raises(FishSpeechError, match="MP3 binary header"):
        validate_fish_audio_bytes(b"NOT_AN_MP3_" + b"\x00" * 100, "application/octet-stream", "mp3")


def test_fish_missing_key_and_invalid_reference_id(monkeypatch):
    svc = FishAudioTTSService()
    monkeypatch.setattr(settings, "FISH_API_KEY", "")
    assert svc.is_configured is False
    cfg = svc.get_static_config()
    assert cfg["configured"] is False
    assert cfg["missing_env_var"] == "FISH_API_KEY"

    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    assert svc.is_configured is True
    with pytest.raises(FishSpeechError, match="reference_id"):
        svc._validate_reference_id("bad ref with spaces!@#")


@pytest.mark.asyncio
async def test_fish_health_probe_does_not_call_paid_tts_endpoint(monkeypatch):
    svc = FishAudioTTSService()
    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    monkeypatch.setattr(settings, "FISH_TTS_REFERENCE_ID", "933563129e564b19a115bedd57b7406a")
    monkeypatch.setattr(settings, "FISH_TTS_MODEL", "s3-pro-free")

    requested_urls = []

    async def fake_get(self, url, **kwargs):
        requested_urls.append(str(url))
        if "/wallet/self/api-credit" in url:
            return httpx.Response(200, json={"credit": "10.00"})
        if "/model/" in url:
            return httpx.Response(200, json={"title": "Sarah", "state": "trained"})
        raise AssertionError(f"Unexpected GET URL: {url}")

    async def forbid_post(self, url, **kwargs):
        raise AssertionError(f"Health probe must NEVER POST to {url}")

    with (
        patch.object(httpx.AsyncClient, "get", new=fake_get),
        patch.object(httpx.AsyncClient, "post", new=forbid_post),
    ):
        status = await svc.check_health(force_refresh=True)

    assert status["available"] is True
    assert status["status"] == "available"
    assert status["voice_name"] == "Sarah"
    assert any("/wallet/self/api-credit" in u for u in requested_urls)
    assert any("/model/933563129e564b19a115bedd57b7406a" in u for u in requested_urls)


@pytest.mark.asyncio
async def test_fish_synthesize_sends_exact_spec_and_no_retries_on_401_or_402(monkeypatch):
    svc = FishAudioTTSService()
    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    monkeypatch.setattr(settings, "FISH_TTS_MODEL", "s3-pro-free")
    monkeypatch.setattr(settings, "FISH_TTS_REFERENCE_ID", "933563129e564b19a115bedd57b7406a")
    monkeypatch.setattr(settings, "FISH_TTS_FORMAT", "mp3")

    captured = {}

    async def fake_post_ok(self, url, headers=None, json=None, **kwargs):
        captured["url"] = str(url)
        captured["headers"] = dict(headers or {})
        captured["json"] = dict(json or {})
        return httpx.Response(200, content=FAKE_MP3_BYTES, headers={"content-type": "audio/mpeg"})

    with patch.object(httpx.AsyncClient, "post", new=fake_post_ok):
        out = await svc.synthesize("Your resting heart rate is 74 beats per minute.")

    assert out["audio_bytes"] == FAKE_MP3_BYTES
    assert out["media_type"] == "audio/mpeg"
    assert out["provider"] == "fish_audio"
    assert out["model"] == "s3-pro-free"
    assert captured["url"].endswith("/v1/tts")
    assert captured["headers"]["model"] == "s3-pro-free"
    assert captured["json"]["text"] == "Your resting heart rate is 74 beats per minute."
    assert captured["json"]["reference_id"] == "933563129e564b19a115bedd57b7406a"
    assert captured["json"]["format"] == "mp3"
    assert "latency" not in captured["json"]

    # 401/402 must fail fast without retrying
    call_count = {"n": 0}

    async def fake_post_402(self, url, **kwargs):
        call_count["n"] += 1
        return httpx.Response(402, json={"message": "Insufficient credit"})

    with patch.object(httpx.AsyncClient, "post", new=fake_post_402):
        with pytest.raises(FishSpeechError, match="402"):
            await svc.synthesize("Test billing error")
    assert call_count["n"] == 1


@pytest.mark.asyncio
async def test_tts_router_passes_same_exact_summary_and_isolates_groq_llm_and_stt(monkeypatch):
    exact_summary = "Your oxygen saturation is 98 percent and within your normal resting band."
    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    monkeypatch.setattr(settings, "GROQ_TTS_API_KEY", "gsk_test_tts")
    monkeypatch.setattr(settings, "GROQ_STT_API_KEY", "gsk_test_stt")
    monkeypatch.setattr(settings, "GROQ_LLM_API_KEY", "gsk_test_llm")

    seen_fish = []
    seen_groq = []

    async def fake_fish_synth(*, text, reference_id=None, audio_format=None, model=None):
        seen_fish.append(text)
        return {
            "audio_bytes": FAKE_MP3_BYTES,
            "media_type": "audio/mpeg",
            "format": "mp3",
            "provider": "fish_audio",
            "model": "s3-pro-free",
            "reference_id": "933563129e564b19a115bedd57b7406a",
        }

    async def fake_groq_synth(*, text, voice=None, language="en", exact_text=False):
        seen_groq.append((text, exact_text))
        return FAKE_WAV_BYTES, None, voice or "troy"

    with (
        patch("backend.app.services.tts_router.fish_speech_service.synthesize", new=fake_fish_synth),
        patch("backend.app.services.tts_router.groq_speech_service.synthesize", new=fake_groq_synth),
    ):
        res_fish = await synthesize_with_provider(
            text=exact_summary,
            provider="fish_audio",
            fallback_enabled=False,
        )
        res_groq = await synthesize_with_provider(
            text=exact_summary,
            provider="groq",
            voice="troy",
            exact_text=True,
            fallback_enabled=False,
        )

    assert seen_fish == [exact_summary]
    assert seen_groq == [(exact_summary, True)]
    assert res_fish["provider_used"] == "fish_audio"
    assert res_fish["fallback_used"] is False
    assert res_groq["provider_used"] == "groq"
    assert res_groq["fallback_used"] is False
    # Groq LLM and Groq STT remain completely isolated and configured on Groq keys
    assert groq_llm_service.is_configured is True
    assert groq_speech_service.stt_configured is True


@pytest.mark.asyncio
async def test_tts_router_no_silent_fallback_vs_explicit_fallback(monkeypatch):
    async def fail_fish(**kwargs):
        raise FishSpeechError("Fish Audio fair-use or rate limit reached (HTTP 429).", status_code=429)

    async def ok_groq(**kwargs):
        return FAKE_WAV_BYTES, None, "troy"

    with (
        patch("backend.app.services.tts_router.fish_speech_service.synthesize", new=fail_fish),
        patch("backend.app.services.tts_router.groq_speech_service.synthesize", new=ok_groq),
    ):
        # Fallback disabled -> must fail loudly rather than falling back silently
        with pytest.raises(TTSRoutingError, match="429"):
            await synthesize_with_provider(
                text="Summary sentence.",
                provider="fish_audio",
                fallback_enabled=False,
            )

        # Fallback explicitly enabled -> switches cleanly & reports fallback_used=True
        fb = await synthesize_with_provider(
            text="Summary sentence.",
            provider="fish_audio",
            fallback_enabled=True,
        )
        assert fb["requested_provider"] == "fish_audio"
        assert fb["provider_used"] == "groq"
        assert fb["fallback_used"] is True
        assert "429" in (fb["fallback_reason"] or "")


def test_fish_audio_is_default_provider_on_clean_install(temp_engine, monkeypatch):
    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    monkeypatch.setattr(settings, "GROQ_TTS_API_KEY", "gsk_test_tts")
    with TestClient(app) as client:
        with patch(
            "backend.app.services.tts_router.fish_speech_service.check_health",
            new=AsyncMock(
                return_value={
                    "provider": "fish_audio",
                    "display_name": "Fish Audio",
                    "configured": True,
                    "available": True,
                    "status": "available",
                    "model": "s3-pro-free",
                    "format": "mp3",
                    "voice_name": "Default",
                    "reason": "Ready (s3-pro-free)",
                }
            ),
        ):
            res = client.get("/api/v1/voice/providers/status")
            assert res.status_code == 200
            body = res.json()
            assert body["selected_provider"] == "fish_audio"
            assert body["fallback_enabled"] is False
            assert body["stt_provider"] == "groq"
            assert body["llm_provider"] == "groq"


def test_voice_api_provider_switching_settings_and_converse(temp_engine, monkeypatch):
    monkeypatch.setattr(settings, "FISH_API_KEY", "sk-fish-test-1234567890")
    monkeypatch.setattr(settings, "GROQ_TTS_API_KEY", "gsk_test_tts")
    monkeypatch.setattr(settings, "GROQ_STT_API_KEY", "gsk_test_stt")
    monkeypatch.setattr(settings, "GROQ_LLM_API_KEY", "gsk_test_llm")

    with TestClient(app) as client:
        # Persist provider selection to Fish Audio
        put_res = client.put(
            "/api/v1/settings",
            json={"tts_provider": "fish_audio", "tts_fallback_enabled": False},
        )
        assert put_res.status_code == 200
        assert put_res.json()["settings"]["tts_provider"] == "fish_audio"
        assert put_res.json()["settings"]["tts_fallback_enabled"] is False

        # Non-paid status endpoint reports Fish Audio active & independent Groq STT/LLM
        with patch(
            "backend.app.services.tts_router.fish_speech_service.check_health",
            new=AsyncMock(
                return_value={
                    "provider": "fish_audio",
                    "display_name": "Fish Audio",
                    "configured": True,
                    "available": True,
                    "status": "available",
                    "model": "s3-pro-free",
                    "format": "mp3",
                    "voice_name": "Sarah",
                    "reason": "Ready (s3-pro-free, voice: Sarah)",
                }
            ),
        ):
            st_res = client.get("/api/v1/voice/providers/status")
            assert st_res.status_code == 200
            st_body = st_res.json()
            assert st_body["selected_provider"] == "fish_audio"
            assert st_body["stt_provider"] == "groq"
            assert st_body["llm_provider"] == "groq"
            assert st_body["providers"]["fish_audio"]["available"] is True

        # POST /synthesize uses selected Fish Audio & sets response headers
        with patch(
            "backend.app.services.tts_router.fish_speech_service.synthesize",
            new=AsyncMock(
                return_value={
                    "audio_bytes": FAKE_MP3_BYTES,
                    "media_type": "audio/mpeg",
                    "format": "mp3",
                    "provider": "fish_audio",
                    "model": "s3-pro-free",
                    "reference_id": "933563129e564b19a115bedd57b7406a",
                }
            ),
        ):
            synth_res = client.post(
                "/api/v1/voice/synthesize",
                json={"text": "Resting heart rate is 72 BPM.", "exact_text": True},
            )
            assert synth_res.status_code == 200
            assert synth_res.headers["content-type"].startswith("audio/mpeg")
            assert synth_res.headers["x-tts-provider-used"] == "fish_audio"
            assert synth_res.headers["x-tts-model"] == "s3-pro-free"
            assert synth_res.headers["x-tts-fallback-used"] == "false"

        # POST /converse uses Groq STT + Agent + Fish Audio TTS for the spoken summary only
        with (
            patch(
                "backend.app.api.v1.endpoints.voice.groq_speech_service.transcribe",
                new=AsyncMock(return_value={"text": "What is my heart rate?", "language": "en", "model": "whisper-large-v3-turbo", "duration_ms": 42.0}),
            ),
            patch(
                "backend.app.api.v1.endpoints.voice.chatbot_orchestrator.handle_turn",
                new=AsyncMock(
                    return_value={
                        "session_id": "sess-test-voice",
                        "answer": "## Detailed Reply\nHeart rate is 72 BPM.",
                        "intent": "vitals_qa",
                        "guardrail_status": "ok",
                        "speech_summary": "Your latest heart rate is 72 beats per minute.",
                        "speech_summary_status": "ready",
                        "speech_unavailable_reason": None,
                        "citations": [],
                        "tool_calls": [],
                        "suggestions": [],
                        "disclaimer": "Informational monitoring only.",
                    }
                ),
            ),
            patch(
                "backend.app.services.tts_router.fish_speech_service.synthesize",
                new=AsyncMock(
                    return_value={
                        "audio_bytes": FAKE_MP3_BYTES,
                        "media_type": "audio/mpeg",
                        "format": "mp3",
                        "provider": "fish_audio",
                        "model": "s3-pro-free",
                        "reference_id": "933563129e564b19a115bedd57b7406a",
                    }
                ),
            ),
        ):
            conv_res = client.post(
                "/api/v1/voice/converse",
                files={"file": ("clip.webm", b"WEBM_FAKE_BYTES", "audio/webm")},
                data={"language": "en"},
            )
            assert conv_res.status_code == 200
            cb = conv_res.json()
            assert cb["stt_model"] == "whisper-large-v3-turbo"
            assert cb["tts_generated"] is True
            assert cb["tts_provider_used"] == "fish_audio"
            assert cb["audio_mime_type"] == "audio/mpeg"
            assert base64.b64decode(cb["audio_base64"]) == FAKE_MP3_BYTES

        # Switch back to Groq cleanly and ensure settings reflect it
        back_res = client.put("/api/v1/settings", json={"tts_provider": "groq"})
        assert back_res.status_code == 200
        assert back_res.json()["settings"]["tts_provider"] == "groq"
