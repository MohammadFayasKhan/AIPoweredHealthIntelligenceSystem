"""
Independent Groq Speech-to-Text (`GROQ_STT_API_KEY`, `whisper-large-v3-turbo`)
and Text-to-Speech (`GROQ_TTS_API_KEY`, `canopylabs/orpheus-v1-english`) services.

Enforces:
- Strict credential isolation between STT, TTS, and LLM keys
- Audio size/format validation and Whisper hallucination-noise protection
- Honest capability reporting across STT vs TTS languages
- Orpheus 195-character sentence/clause segmentation and seamless WAV splicing
"""

from __future__ import annotations

import asyncio
import logging
import re
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.app.config import settings

logger = logging.getLogger("health_monitor.services.groq_speech")

ORPHEUS_ENGLISH_VOICES: List[str] = ["troy", "autumn", "diana", "hannah", "austin", "daniel"]
WHISPER_COMMON_LANGUAGES: List[str] = ["en", "hi", "ar", "es", "fr", "de", "pt", "ta", "bn", "ur"]
MIN_AUDIO_BYTES = 128
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB
ORPHEUS_MAX_SEGMENT_CHARS = 195

STT_DOMAIN_PROMPT = (
    "heart rate SpO2 oxygen saturation pulse oximeter skin temperature ambient humidity "
    "ESP32 MAX30102 MLX90614 DHT11 XiaoZhi vital signs clinical guidelines alert threshold"
)

STT_HALLUCINATION_RE = re.compile(
    r"(thank you for watching|thanks for watching|subscribe|subtitles? by|\[music\]|"
    r"please stand by|see you next time|that's all for)",
    re.IGNORECASE,
)


class GroqSpeechError(RuntimeError):
    """Raised when STT or TTS fails or receives invalid input."""


def transform_speech_text(text: str) -> str:
    """
    Sanitizes markdown/citations/units into natural spoken English for Orpheus TTS
    without changing any factual meaning.
    """
    if not text:
        return ""
    out = text
    out = re.sub(r"```[\s\S]*?```", " ", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\[C\d+\]", "", out)
    out = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", out)
    out = re.sub(r"^\s*\|?[\s:-]+\|.*$\n?", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*\|.*\n?", "", out, flags=re.MULTILINE)
    out = re.sub(r"^#+\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*>\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-*•]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"[*_~#]+", "", out)
    out = re.sub(r"_+", " ", out)
    out = re.sub(r"°\s*C\b", " degrees Celsius", out)
    out = re.sub(r"°\s*F\b", " degrees Fahrenheit", out)
    out = re.sub(r"\bBPM\b", "beats per minute", out, flags=re.IGNORECASE)
    out = re.sub(r"\bSpO2\b", "S P O 2", out, flags=re.IGNORECASE)
    out = re.sub(r"%\s*RH\b", " percent relative humidity", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_orpheus_segments(text: str, max_chars: int = ORPHEUS_MAX_SEGMENT_CHARS) -> List[str]:
    """Splits text along sentence/clause boundaries so each chunk fits Orpheus limits."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    if not raw_parts:
        raw_parts = [cleaned]

    segments: List[str] = []
    current = ""
    for part in raw_parts:
        if len(part) <= max_chars:
            if current and len(current) + len(part) + 1 <= max_chars:
                current = f"{current} {part}"
            else:
                if current:
                    segments.append(current)
                current = part
        else:
            clauses = re.split(r"(?<=[,;])\s+", part)
            for clause in clauses:
                c = clause.strip()
                if not c:
                    continue
                if current and len(current) + len(c) + 1 <= max_chars:
                    current = f"{current} {c}"
                else:
                    if current:
                        segments.append(current)
                    while len(c) > max_chars:
                        cut = c.rfind(" ", 0, max_chars)
                        if cut <= 0:
                            cut = max_chars
                        segments.append(c[:cut].strip())
                        c = c[cut:].strip()
                    current = c
    if current:
        segments.append(current)
    return segments


def _parse_wav_pcm(segment: bytes) -> Tuple[bytes, bytes]:
    """Extracts `(fmt_chunk_bytes, pcm_bytes)` from a RIFF/WAVE payload."""
    if not segment or len(segment) < 12 or segment[0:4] != b"RIFF" or segment[8:12] != b"WAVE":
        raise ValueError("Segment is not a valid RIFF/WAVE payload.")
    pos = 12
    fmt: Optional[bytes] = None
    while pos + 8 <= len(segment):
        chunk_id = segment[pos : pos + 4]
        declared = int.from_bytes(segment[pos + 4 : pos + 8], "little")
        body_start = pos + 8
        if chunk_id == b"fmt ":
            end = min(body_start + declared, len(segment))
            fmt = segment[body_start:end]
            pos = end + (declared & 1)
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError("WAV data chunk encountered before fmt chunk.")
            declared_end = body_start + declared
            pcm = (
                segment[body_start:]
                if declared == 0 or declared_end > len(segment)
                else segment[body_start:declared_end]
            )
            return fmt, pcm
        else:
            if declared <= 0:
                raise ValueError("Malformed WAV chunk size.")
            pos = body_start + declared + (declared & 1)
    raise ValueError("No data chunk found in WAV payload.")


def combine_wav_segments(wav_list: List[bytes]) -> bytes:
    """Splices multiple Orpheus WAV segments into one continuous RIFF/WAVE file."""
    if not wav_list:
        return b""
    if len(wav_list) == 1:
        return wav_list[0]

    parsed = [_parse_wav_pcm(seg) for seg in wav_list]
    fmt = parsed[0][0]
    if any(f != fmt for f, _ in parsed):
        raise ValueError("WAV segments have mismatched fmt headers.")

    pcm = b"".join(p for _, p in parsed)
    if len(pcm) >= 0xFFFFFFFF - 36:
        raise ValueError("Combined PCM exceeds RIFF size limit.")
    if len(pcm) % 2:
        pcm += b"\x00"

    header = (
        b"RIFF"
        + struct.pack("<L", 36 + len(pcm))
        + b"WAVE"
        + b"fmt "
        + struct.pack("<L", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<L", len(pcm))
    )
    return header + pcm


def _is_key_configured(key: str) -> bool:
    k = (key or "").strip()
    return bool(k) and not k.startswith("gsk_replace") and not k.startswith("replace_")


class GroqSpeechService:
    def __init__(self) -> None:
        self.base_url = settings.GROQ_BASE_URL.rstrip("/")

    @property
    def stt_configured(self) -> bool:
        return _is_key_configured(settings.GROQ_STT_API_KEY)

    @property
    def tts_configured(self) -> bool:
        return _is_key_configured(settings.GROQ_TTS_API_KEY)

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "stt_model": settings.GROQ_STT_MODEL,
            "stt_configured": self.stt_configured,
            "stt_supported_languages": WHISPER_COMMON_LANGUAGES,
            "tts_model": settings.GROQ_TTS_MODEL,
            "tts_configured": self.tts_configured,
            "tts_supported_languages": ["en"],
            "tts_voices": ORPHEUS_ENGLISH_VOICES,
            "tts_format": settings.GROQ_TTS_RESPONSE_FORMAT,
            "multilingual_note": (
                "Whisper Large v3 Turbo supports multilingual transcription, whereas "
                "canopylabs/orpheus-v1-english synthesizes English voices only. "
                "When a non-English language is requested for voice output, the system "
                "transcribes and answers in text with an explicit TTS capability fallback notice."
            ),
        }

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "recording.webm",
        content_type: str = "audio/webm",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.stt_configured:
            raise GroqSpeechError("GROQ_STT_API_KEY is not configured on the backend.")
        if len(audio_bytes) < MIN_AUDIO_BYTES:
            raise GroqSpeechError("Audio clip is too short or empty. Speak for at least 0.5 seconds.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise GroqSpeechError("Audio clip exceeds the 15 MB upload limit.")

        url = f"{self.base_url}/audio/transcriptions"
        headers = {
            "Authorization": f"Bearer {settings.GROQ_STT_API_KEY}",
            "User-Agent": "HealthMonitorSystem/1.0",
        }
        data: Dict[str, str] = {
            "model": settings.GROQ_STT_MODEL,
            "response_format": "verbose_json",
            "temperature": "0",
            "prompt": STT_DOMAIN_PROMPT,
        }
        if language and language != "auto":
            data["language"] = language

        files = {"file": (filename, audio_bytes, content_type)}
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=settings.GROQ_STT_TIMEOUT_SECONDS) as client:
                resp = await client.post(url, headers=headers, data=data, files=files)
        except httpx.TimeoutException as exc:
            raise GroqSpeechError("Groq Whisper transcription timed out. Check network connectivity.") from exc
        except httpx.HTTPError as exc:
            logger.error("Groq STT network failure: %s", type(exc).__name__)
            raise GroqSpeechError(f"Groq STT request failed: {type(exc).__name__}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if resp.status_code in (401, 403):
            raise GroqSpeechError("Groq STT authentication failed. Verify GROQ_STT_API_KEY.")
        if resp.status_code == 429:
            raise GroqSpeechError("Groq STT rate limit exceeded. Wait a moment and retry.")
        if resp.status_code >= 400:
            logger.error("Groq STT HTTP %d", resp.status_code)
            raise GroqSpeechError(f"Groq STT returned HTTP {resp.status_code}")

        body = resp.json()
        transcript = (body.get("text") or "").strip()
        if transcript and STT_HALLUCINATION_RE.search(transcript) and len(transcript.split()) <= 8:
            transcript = ""
        return {
            "text": transcript,
            "language": (language if language and language != "auto" else None) or body.get("language", "en"),
            "model": settings.GROQ_STT_MODEL,
            "duration_ms": latency_ms,
        }

    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        language: str = "en",
        exact_text: bool = False,
    ) -> Tuple[Optional[bytes], Optional[str], str]:
        """
        Synthesizes speech using `canopylabs/orpheus-v1-english` with automatic
        sentence/clause chunking (<=195 chars) and WAV splicing.
        When `exact_text=True`, the passed `speech_summary` text is spoken verbatim
        without rewriting, summarizing, or truncating it.
        Returns (wav_bytes_or_none, fallback_reason_or_none, chosen_voice).
        """
        chosen_voice = (voice or settings.GROQ_TTS_VOICE or "troy").strip().lower()
        if chosen_voice not in ORPHEUS_ENGLISH_VOICES:
            chosen_voice = "troy"

        if not self.tts_configured:
            return None, "GROQ_TTS_API_KEY is not configured.", chosen_voice

        if language.lower() not in ("en", "en-us", "en-gb", "english"):
            return (
                None,
                f"Voice synthesis model '{settings.GROQ_TTS_MODEL}' supports English only; "
                f"returning text response for requested language '{language}'.",
                chosen_voice,
            )

        if exact_text:
            clean_text = re.sub(r"\s+", " ", (text or "").strip())
            if not clean_text:
                return None, "No speakable speech summary provided.", chosen_voice
        else:
            clean_text = transform_speech_text(text)
            if not clean_text:
                return None, "No speakable text remained after formatting.", chosen_voice

            # Bound total spoken length for direct untagged calls
            if len(clean_text) > 950:
                clipped = clean_text[:950]
                last_period = clipped.rfind(".")
                clean_text = clipped[: last_period + 1] if last_period > 200 else clipped

        segments = split_orpheus_segments(clean_text, max_chars=ORPHEUS_MAX_SEGMENT_CHARS)
        if not segments:
            return None, "No text provided for speech synthesis.", chosen_voice

        url = f"{self.base_url}/audio/speech"
        headers = {
            "Authorization": f"Bearer {settings.GROQ_TTS_API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": "HealthMonitorSystem/1.0",
        }
        fmt = settings.GROQ_TTS_RESPONSE_FORMAT
        if "orpheus" in settings.GROQ_TTS_MODEL.lower():
            fmt = "wav"

        async def _synth_one(client: httpx.AsyncClient, seg: str) -> bytes:
            payload = {
                "model": settings.GROQ_TTS_MODEL,
                "input": seg,
                "voice": chosen_voice,
                "response_format": fmt,
            }
            for attempt in range(2):
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (401, 403):
                    raise GroqSpeechError("Groq TTS authentication failed. Verify GROQ_TTS_API_KEY.")
                if resp.status_code == 429:
                    if attempt == 0:
                        wait_s = min(3.0, float(resp.headers.get("retry-after", "1.2") or 1.2))
                        await asyncio.sleep(wait_s)
                        continue
                    raise GroqSpeechError("Groq TTS rate limit reached. Showing text reply instead.")
                if resp.status_code >= 400:
                    err_txt = (resp.text or "")[:180]
                    if "model_terms_required" in err_txt or "terms" in err_txt.lower():
                        raise GroqSpeechError(
                            f"Groq TTS model '{settings.GROQ_TTS_MODEL}' requires accepting model terms in Groq Console."
                        )
                    raise GroqSpeechError(f"Groq TTS returned HTTP {resp.status_code}")
                return resp.content
            raise GroqSpeechError("Groq TTS rate limit reached. Showing text reply instead.")

        try:
            async with httpx.AsyncClient(timeout=settings.GROQ_TTS_TIMEOUT_SECONDS) as client:
                wav_chunks: List[bytes] = []
                for seg in segments:
                    wav_chunks.append(await _synth_one(client, seg))
            combined = wav_chunks[0] if len(wav_chunks) == 1 else combine_wav_segments(wav_chunks)
            return combined, None, chosen_voice
        except GroqSpeechError as exc:
            return None, str(exc), chosen_voice
        except httpx.TimeoutException:
            return None, "Groq TTS synthesis timed out.", chosen_voice
        except httpx.HTTPError as exc:
            logger.error("Groq TTS network failure: %s", type(exc).__name__)
            return None, f"Groq TTS network error: {type(exc).__name__}", chosen_voice
        except ValueError as exc:
            logger.error("Groq TTS WAV assembly error: %s", exc)
            return None, f"TTS audio assembly failed: {exc}", chosen_voice


groq_speech_service = GroqSpeechService()
