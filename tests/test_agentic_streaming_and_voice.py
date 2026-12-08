"""
Tests for agentic streaming SSE, LLM tool-calling + fallback, Orpheus chunking/WAV splicing,
threshold ordering validation, and end-to-end mock IoT -> analytics -> assistant -> XiaoZhi flow.
"""

from __future__ import annotations

import io
import json
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.groq_llm import GroqLLMError, GroqLLMService, _ThinkStreamFilter
from backend.app.services.groq_speech import (
    GroqSpeechService,
    combine_wav_segments,
    split_orpheus_segments,
    transform_speech_text,
)


def _make_wav_bytes(samples: int = 800, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * samples)
    return buf.getvalue()


def test_think_stream_filter_hides_reasoning_across_chunk_boundaries():
    flt = _ThinkStreamFilter()
    chunks = ["<thi", "nk>secret thoughts\n", "more</thi", "nk>\nHello ", "world [C1]."]
    out = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert out == "Hello world [C1]."


def test_orpheus_text_sanitation_chunking_and_wav_splicing():
    raw = "## Heart Rate\nYour **SpO2** is `98%` and HR is 72 BPM [C1]. Room temp is 24.5 °C."
    spoken = transform_speech_text(raw)
    assert "[C1]" not in spoken
    assert "**" not in spoken
    assert "S P O 2" in spoken
    assert "beats per minute" in spoken
    assert "degrees Celsius" in spoken

    long_text = " ".join(f"Sentence number {i} explains pulse oximetry readings clearly." for i in range(1, 10))
    segs = split_orpheus_segments(long_text, max_chars=195)
    assert len(segs) >= 2
    assert all(len(s) <= 195 for s in segs)

    w1 = _make_wav_bytes(400)
    w2 = _make_wav_bytes(600)
    combined = combine_wav_segments([w1, w2])
    assert combined[:4] == b"RIFF"
    assert b"WAVE" in combined[:16]
    with wave.open(io.BytesIO(combined), "rb") as wf:
        assert wf.getnframes() == 1000


@pytest.mark.asyncio
async def test_groq_llm_tool_use_failed_cascades_to_fallback(monkeypatch):
    calls = []

    class FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)
            self.headers = {}

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            calls.append(json["model"])
            if len(calls) == 1:
                return FakeResp(400, {"error": {"code": "tool_use_failed"}})
            return FakeResp(
                200,
                {
                    "model": json["model"],
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_latest_vitals", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ],
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    svc = GroqLLMService(api_key="gsk_test_mock_key", model="openai/gpt-oss-120b")
    res = await svc.chat_completion(
        [{"role": "user", "content": "Check my heart rate"}],
        tools=[{"type": "function", "function": {"name": "get_latest_vitals", "parameters": {"type": "object"}}}],
    )
    assert len(calls) == 2
    assert res["fallback_used"] is True
    assert res["tool_calls"][0]["function"]["name"] == "get_latest_vitals"


@pytest.mark.asyncio
async def test_groq_llm_unconfigured_raises_clear_error():
    svc = GroqLLMService(api_key="gsk_replace_with_your_groq_llm_api_key")
    assert svc.is_configured is False
    with pytest.raises(GroqLLMError, match="not configured"):
        await svc.chat_completion([{"role": "user", "content": "hello"}])


@pytest.mark.asyncio
async def test_groq_speech_tts_chunked_mock_and_error_paths(monkeypatch):
    class FakeResp:
        def __init__(self, status_code: int, content: bytes):
            self.status_code = status_code
            self.content = content
            self.text = content.decode("utf-8", errors="ignore")

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            return FakeResp(200, _make_wav_bytes(300))

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    svc = GroqSpeechService()
    monkeypatch.setattr("backend.app.services.groq_speech.settings.GROQ_TTS_API_KEY", "gsk_mock_tts")
    long_msg = "Your heart rate is 72 beats per minute. " * 8
    wav, reason, voice = await svc.synthesize(long_msg, voice="troy", language="en")
    assert reason is None
    assert voice == "troy"
    assert wav is not None and wav[:4] == b"RIFF"


def test_threshold_ordering_validation_and_sse_streaming_e2e(temp_engine, monkeypatch):
    monkeypatch.setattr("backend.app.services.groq_llm.settings.GROQ_LLM_API_KEY", "")
    with TestClient(app) as client:
        # Invalid threshold ordering must return 422
        bad = client.put(
            "/api/v1/alerts/thresholds/heart_rate_bpm",
            json={
                "low_critical": 80,
                "low_warning": 50,
                "high_warning": 110,
                "high_critical": 130,
                "hysteresis_count": 2,
                "enabled": True,
            },
        )
        assert bad.status_code == 422

        # Ingest ESP32 telemetry -> verify latest + analytics + SSE stream assistant context
        tel = client.post(
            "/api/v1/iot/telemetry",
            json={
                "device_id": "esp32-test-node-01",
                "firmware_version": "1.0.0",
                "ambient_temp_c": 25.0,
                "ambient_humidity_pct": 50.0,
                "skin_surface_temp_c": 34.1,
                "heart_rate_bpm": 76.0,
                "spo2_pct": 98.2,
                "ir_raw": 85000,
                "red_raw": 75000,
                "perfusion_index_pct": 2.2,
                "finger_detected": True,
                "is_simulated": False,
            },
        )
        assert tel.status_code == 200
        assert tel.json()["observation"]["freshness"] == "LIVE"

        latest = client.get("/api/v1/iot/latest")
        assert latest.status_code == 200
        assert latest.json()["available"] is True
        assert latest.json()["observation"]["device_id"] == "esp32-test-node-01"

        # Simulated dev endpoint remains removed; chat sessions start clean empty (no demo/seeded chats)
        assert client.post("/api/v1/iot/dev-simulate", json={"scenario": "resting_normal", "count": 1}).status_code == 404
        init_sess = client.get("/api/v1/chat/sessions")
        assert init_sess.status_code == 200 and init_sess.json()["count"] == 0

        # Stream chat turn asking about latest vitals (offline fallback labels clearly when key blank)
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"query": "Check my latest heart rate and SpO2", "session_id": "sess-qa-1"},
        ) as resp:
            assert resp.status_code == 200
            events = []
            for ln in resp.iter_lines():
                if ln.startswith("data: "):
                    events.append(json.loads(ln[6:]))
            types = [e["type"] for e in events]
            assert "session" in types
            assert "tool_call" in types
            assert "token" in types
            assert "suggestions" in types
            assert "done" in types
            done_evt = [e["data"] for e in events if e["type"] == "done"][0]
            assert any(tc["tool_name"] == "get_latest_vitals" for tc in done_evt["tool_calls"])
            assert "76" in done_evt["answer"] or "98" in done_evt["answer"]

        # Create second session & verify listing, solo delete, and bulk delete all
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"query": "Analyze recent trends", "session_id": "sess-qa-2"},
        ) as resp2:
            assert resp2.status_code == 200
            list(resp2.iter_lines())

        listed = client.get("/api/v1/chat/sessions").json()
        assert listed["count"] == 2
        fetched = client.get("/api/v1/chat/sessions/sess-qa-1")
        assert fetched.status_code == 200 and len(fetched.json()["messages"]) == 2
        assert client.delete("/api/v1/chat/sessions/sess-qa-1").status_code == 200
        assert client.get("/api/v1/chat/sessions").json()["count"] == 1
        assert client.delete("/api/v1/chat/sessions").json()["deleted_count"] == 1
        assert client.get("/api/v1/chat/sessions").json()["count"] == 0

        # XiaoZhi HTTP chat shares the same backend orchestrator
        xz = client.post("/api/v1/xiaozhi/chat", json={"query": "What is my current heart rate?"})
        assert xz.status_code == 200
        assert any(tc["tool_name"] == "get_latest_vitals" for tc in xz.json()["tool_calls"])


def test_speech_summary_validation_and_exact_tts_enforcement(temp_engine, monkeypatch):
    from backend.app.services.chatbot_orchestrator import validate_speech_summary

    # Validation rejects markdown, citations, pipe tables, empty strings, and unsafe safety-gate summaries
    ok, _ = validate_speech_summary("", "Full answer")
    assert ok is False
    ok, _ = validate_speech_summary("Your heart rate is **76 BPM** [C1].", "Full answer")
    assert ok is False
    ok, _ = validate_speech_summary("| HR | 76 |\n| --- | --- |", "Full answer")
    assert ok is False
    ok, _ = validate_speech_summary("Drink some water and rest.", "Emergency!", "EMERGENCY_ESCALATION")
    assert ok is False
    ok, _ = validate_speech_summary("Take 500 mg tablet now.", "Refused.", "PERSONALIZED_ADVICE_REFUSED")
    assert ok is False

    good_summary = "Your recorded heart rate is 76 beats per minute and oxygen saturation is 98 percent."
    ok, err = validate_speech_summary(good_summary, "## Vitals\n- **HR**: 76 BPM [C1]")
    assert ok is True and err is None

    # End-to-end: LLM generates formatted written answer + separate concise speech_summary
    long_written = (
        "## Vital Signs Summary\n"
        "- **Heart Rate**: `76 BPM` (within adult resting bounds) [C1]\n"
        "- **SpO2**: `98.2%` [C1]\n\n"
        "| Metric | Reading |\n| --- | --- |\n| Skin Temp | 34.1 °C |"
    )
    expected_summary = (
        "Your latest heart rate is 76 beats per minute and oxygen saturation is 98.2 percent. "
        "Skin surface temperature is 34.1 degrees Celsius."
    )

    monkeypatch.setattr("backend.app.services.groq_llm.settings.GROQ_LLM_API_KEY", "gsk_mock_llm")
    monkeypatch.setattr("backend.app.services.groq_speech.settings.GROQ_STT_API_KEY", "gsk_mock_stt")
    monkeypatch.setattr("backend.app.services.groq_speech.settings.GROQ_TTS_API_KEY", "gsk_mock_tts")

    async def fake_chat_completion(messages, tools=None, temperature=0.2, model=None, **kwargs):
        sys_txt = messages[0]["content"]
        if "tool planner" in sys_txt.lower():
            return {"content": "", "tool_calls": [], "model": "mock-planner"}
        if "spoken voice summary" in sys_txt.lower():
            return {"content": expected_summary, "tool_calls": [], "model": "mock-summary"}
        return {"content": long_written, "tool_calls": [], "model": "mock-chat"}

    async def fake_stream(messages, temperature=0.2, model=None, **kwargs):
        for chunk in ["## Vital Signs Summary\n", long_written]:
            yield chunk

    tts_inputs = []

    async def fake_transcribe(**kwargs):
        return {"text": "Summarize my latest vitals", "language": "en", "model": "whisper-large-v3-turbo", "duration_ms": 12.0}

    async def fake_synthesize(text, voice=None, language="en", exact_text=False):
        tts_inputs.append({"text": text, "exact_text": exact_text})
        return _make_wav_bytes(320), None, voice or "troy"

    monkeypatch.setattr("backend.app.services.groq_llm.groq_llm_service.chat_completion", fake_chat_completion)
    monkeypatch.setattr("backend.app.services.groq_llm.groq_llm_service.stream_chat_completion", fake_stream)
    monkeypatch.setattr("backend.app.services.groq_speech.groq_speech_service.transcribe", fake_transcribe)
    monkeypatch.setattr("backend.app.services.groq_speech.groq_speech_service.synthesize", fake_synthesize)

    with TestClient(app) as client:
        # 1. Voice converse with explicit Groq provider speaks ONLY exact speech_summary
        vc = client.post(
            "/api/v1/voice/converse",
            files={"file": ("voice.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 300, "audio/webm")},
            data={"language": "en", "voice": "troy", "tts_provider": "groq"},
        )
        assert vc.status_code == 200
        body = vc.json()
        assert body["answer"] == long_written
        assert body["speech_summary"] == expected_summary
        assert body["speech_summary_status"] == "ready"
        assert body["tts_generated"] is True
        assert body["tts_provider_used"] == "groq"
        assert len(tts_inputs) == 1
        assert tts_inputs[0]["text"] == expected_summary
        assert tts_inputs[0]["exact_text"] is True
        assert "## Vital Signs" not in tts_inputs[0]["text"]

        # 2. Verify SQLite chat history tables exist cleanly without writing voice_converse turns into web chat history
        from backend.app.db.engine import get_engine

        with get_engine().read_only() as conn:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            cnt = conn.execute("SELECT count(*) FROM conversations").fetchone()[0]
        assert "conversations" in tbls
        assert "messages" in tbls
        assert cnt == 0

        # 3. Graceful failure when summary LLM emits invalid markdown: preserves written answer & never calls TTS
        tts_inputs.clear()

        async def bad_summary_completion(messages, tools=None, temperature=0.2, model=None, **kwargs):
            sys_txt = messages[0]["content"]
            if "tool planner" in sys_txt.lower():
                return {"content": "", "tool_calls": [], "model": "mock-planner"}
            if "spoken voice summary" in sys_txt.lower():
                return {"content": "**Invalid** [C1] markdown summary!", "tool_calls": [], "model": "mock-summary"}
            return {"content": long_written, "tool_calls": [], "model": "mock-chat"}

        monkeypatch.setattr("backend.app.services.groq_llm.groq_llm_service.chat_completion", bad_summary_completion)
        vc_fail = client.post(
            "/api/v1/voice/converse",
            files={"file": ("voice.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 300, "audio/webm")},
            data={"language": "en", "voice": "troy"},
        )
        assert vc_fail.status_code == 200
        fail_body = vc_fail.json()
        assert fail_body["answer"] == long_written
        assert fail_body["speech_summary"] is None
        assert fail_body["speech_summary_status"] == "unavailable"
        assert fail_body["speech_unavailable_reason"]
        assert fail_body["tts_generated"] is False
        assert tts_inputs == []


def test_intent_routing_followup_context_clarification_unsupported_and_no_em_dash(temp_engine, monkeypatch):
    from backend.app.services.chatbot_orchestrator import _route_intent_and_confidence, _strip_em_dashes

    assert _strip_em_dashes("Hello \u2014 world \u2014 test") == "Hello, world, test"

    # Ambiguous first turn asks for clarification rather than running guesses
    intent, _ = _route_intent_and_confidence("compare those", history_msgs=[])
    assert intent == "clarification_needed"

    # Unsupported out-of-scope query routes to unsupported_request without tool runs
    intent_unsup, _ = _route_intent_and_confidence("Please book a flight to Delhi", history_msgs=[])
    assert intent_unsup == "unsupported_request"

    # Elliptical follow-up inherits and adapts context from prior turn
    history = [{"role": "user", "intent": "query_current_vitals", "content": "Check my current vitals"}]
    intent_fu_trend, _ = _route_intent_and_confidence("What about the last 24h?", history_msgs=history)
    assert intent_fu_trend == "analyze_vital_trends"
    intent_fu_guide, _ = _route_intent_and_confidence("Is that normal?", history_msgs=history)
    assert intent_fu_guide == "clinical_guideline_lookup"

    monkeypatch.setattr("backend.app.services.groq_llm.settings.GROQ_LLM_API_KEY", "")
    with TestClient(app) as client:
        c_resp = client.post("/api/v1/chat/ask", json={"query": "compare them"})
        assert c_resp.status_code == 200
        cb = c_resp.json()
        assert cb["guardrail_status"] == "CLARIFICATION_REQUESTED"
        assert cb["tool_calls"] == []
        assert cb["speech_summary_status"] == "ready"
        assert "\u2014" not in cb["answer"] and "\u2014" not in cb["speech_summary"]

        u_resp = client.post("/api/v1/chat/ask", json={"query": "Book a flight ticket tomorrow"})
        assert u_resp.status_code == 200
        ub = u_resp.json()
        assert ub["guardrail_status"] == "UNSUPPORTED_OUT_OF_SCOPE"
        assert ub["tool_calls"] == []
        assert ub["speech_summary_status"] == "ready"
