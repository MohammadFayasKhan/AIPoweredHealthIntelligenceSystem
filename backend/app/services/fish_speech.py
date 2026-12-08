"""
Independent Fish Audio Text-to-Speech (`FISH_API_KEY`, `s3-pro-free` / `s3-pro`) provider.

Strictly isolated from Groq credentials and inference adapters:
- Reads `FISH_BASE_URL`, `FISH_API_KEY`, `FISH_TTS_MODEL`, `FISH_TTS_REFERENCE_ID`,
  and `FISH_TTS_FORMAT` exclusively on the backend.
- Calls `POST https://api.fish.audio/v1/tts` with `model` header and JSON body
  (`text`, `reference_id`, `format`), without unsupported options.
- Validates HTTP status codes (400/401/402/403/404/429/5xx), response Content-Type,
  and binary audio signatures so HTTP error payloads are never treated as audio.
- Provides a non-paid GET health probe (`/wallet/self/api-credit` + `/model/{id}`).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Dict, Optional

import httpx

from backend.app.config import mask_secret, settings

logger = logging.getLogger("health_monitor.services.fish_speech")

SUPPORTED_FISH_FORMATS = {"mp3", "wav", "opus", "pcm"}
SUPPORTED_FISH_MODELS = {"s3-pro-free", "s3-pro", "s1", "speech-1.6", "speech-1.5"}
REFERENCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

FORMAT_MEDIA_TYPES: Dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/opus",
    "pcm": "audio/pcm",
}


class FishSpeechError(RuntimeError):
    """Raised when Fish Audio configuration, validation, or synthesis fails."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_placeholder_key(val: str) -> bool:
    v = (val or "").strip()
    return not v or v.startswith("replace_") or v.startswith("your_") or v == "sk-fish-replace"


def validate_fish_audio_bytes(content: bytes, content_type: str, audio_format: str) -> str:
    """
    Verifies Fish Audio returned real binary audio rather than JSON/HTML error text.
    Returns canonical MIME type on success or raises `FishSpeechError`.
    """
    ctype = (content_type or "").split(";")[0].strip().lower()
    if ctype.startswith("application/json") or ctype.startswith("text/") or "html" in ctype:
        raise FishSpeechError("Fish Audio returned non-audio text/JSON instead of binary audio.")

    if not content or len(content) < 64:
        raise FishSpeechError("Fish Audio returned an empty or truncated audio payload.")

    fmt = (audio_format or "mp3").strip().lower()
    if fmt == "mp3":
        is_id3 = content[:3] == b"ID3"
        is_mpeg_sync = len(content) >= 2 and content[0] == 0xFF and (content[1] & 0xE0) == 0xE0
        if not (is_id3 or is_mpeg_sync):
            raise FishSpeechError("Fish Audio response failed MP3 binary header validation.")
    elif fmt == "wav":
        if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            raise FishSpeechError("Fish Audio response failed WAV binary header validation.")
    elif fmt == "opus":
        if len(content) < 4 or content[:4] not in (b"OggS", b"Opus"):
            # Some endpoints stream raw/ogg opus or audio/opus MIME; allow if content_type is explicit audio/*
            if not ctype.startswith("audio/"):
                raise FishSpeechError("Fish Audio response failed Opus audio validation.")

    return FORMAT_MEDIA_TYPES.get(fmt, ctype if ctype.startswith("audio/") else "audio/mpeg")


class FishAudioTTSService:
    """Async adapter for Fish Audio TTS."""

    def __init__(self) -> None:
        self._health_cache: Optional[Dict[str, Any]] = None
        self._health_cache_ts: float = 0.0
        self._cache_ttl_sec: float = 30.0

    @property
    def base_url(self) -> str:
        return settings.FISH_BASE_URL.rstrip("/")

    @property
    def is_configured(self) -> bool:
        return not _is_placeholder_key(settings.FISH_API_KEY)

    def _validate_reference_id(self, reference_id: Optional[str]) -> Optional[str]:
        ref = (reference_id if reference_id is not None else settings.FISH_TTS_REFERENCE_ID).strip()
        if not ref:
            return None
        if not REFERENCE_ID_RE.fullmatch(ref):
            raise FishSpeechError(
                "Invalid Fish Audio reference_id format; expected 8 to 64 alphanumeric/hex characters.",
                status_code=400,
            )
        return ref

    def get_static_config(self) -> Dict[str, Any]:
        fmt = (settings.FISH_TTS_FORMAT or "mp3").strip().lower()
        if fmt not in SUPPORTED_FISH_FORMATS:
            fmt = "mp3"
        return {
            "provider": "fish_audio",
            "display_name": "Fish Audio",
            "configured": self.is_configured,
            "key_status": mask_secret(settings.FISH_API_KEY),
            "missing_env_var": None if self.is_configured else "FISH_API_KEY",
            "model": settings.FISH_TTS_MODEL or "s3-pro-free",
            "supported_models": sorted(SUPPORTED_FISH_MODELS),
            "reference_id": settings.FISH_TTS_REFERENCE_ID or None,
            "format": fmt,
            "supported_formats": sorted(SUPPORTED_FISH_FORMATS),
            "fair_use_note": (
                "Default model `s3-pro-free` runs under Fish Audio documented fair-use limits for development; "
                "set `FISH_TTS_MODEL=s3-pro` in `.env` when production credits apply."
            ),
        }

    async def check_health(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Checks Fish Audio readiness without synthesizing paid audio, verifying:
        - `FISH_API_KEY` presence
        - Valid `reference_id` format and model existence (`GET /model/{id}`)
        - Account authorization & billing state (`GET /wallet/self/api-credit`)
        """
        cfg = self.get_static_config()
        if not self.is_configured:
            return {
                **cfg,
                "status": "unconfigured",
                "available": False,
                "voice_name": None,
                "reason": "Missing FISH_API_KEY environment variable on backend.",
            }

        now = time.monotonic()
        if not force_refresh and self._health_cache and (now - self._health_cache_ts) < self._cache_ttl_sec:
            return dict(self._health_cache)

        try:
            ref_id = self._validate_reference_id(None)
        except FishSpeechError as exc:
            out = {
                **cfg,
                "status": "unavailable",
                "available": False,
                "voice_name": None,
                "reason": str(exc),
            }
            self._health_cache = out
            self._health_cache_ts = now
            return dict(out)

        headers = {
            "Authorization": f"Bearer {settings.FISH_API_KEY.strip()}",
            "User-Agent": "HealthMonitorSystem/1.0",
        }
        timeout = min(10.0, float(settings.FISH_TTS_TIMEOUT_SECONDS))

        voice_name: Optional[str] = None
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                wallet_resp = await client.get(f"{self.base_url}/wallet/self/api-credit", headers=headers)
                if wallet_resp.status_code in (401, 403):
                    out = {
                        **cfg,
                        "status": "unavailable",
                        "available": False,
                        "voice_name": None,
                        "reason": "Fish Audio authentication failed (verify FISH_API_KEY).",
                    }
                    self._health_cache = out
                    self._health_cache_ts = now
                    return dict(out)
                if wallet_resp.status_code == 402:
                    out = {
                        **cfg,
                        "status": "unavailable",
                        "available": False,
                        "voice_name": None,
                        "reason": "Fish Audio billing/credit check returned HTTP 402.",
                    }
                    self._health_cache = out
                    self._health_cache_ts = now
                    return dict(out)
                if wallet_resp.status_code >= 500:
                    raise FishSpeechError(f"Fish Audio status endpoint returned HTTP {wallet_resp.status_code}.")

                if ref_id:
                    model_resp = await client.get(f"{self.base_url}/model/{ref_id}", headers=headers)
                    if model_resp.status_code == 404:
                        out = {
                            **cfg,
                            "status": "unavailable",
                            "available": False,
                            "voice_name": None,
                            "reason": f"Configured Fish Audio reference_id '{ref_id}' was not found (HTTP 404).",
                        }
                        self._health_cache = out
                        self._health_cache_ts = now
                        return dict(out)
                    if model_resp.status_code == 200:
                        mdata = model_resp.json()
                        voice_name = mdata.get("title") or mdata.get("name")

            out = {
                **cfg,
                "status": "available",
                "available": True,
                "voice_name": voice_name,
                "reason": (
                    f"Ready ({cfg['model']}"
                    + (f", voice: {voice_name})" if voice_name else ")")
                ),
            }
        except httpx.TimeoutException:
            out = {
                **cfg,
                "status": "unavailable",
                "available": False,
                "voice_name": None,
                "reason": "Fish Audio status check timed out.",
            }
        except (httpx.HTTPError, FishSpeechError) as exc:
            out = {
                **cfg,
                "status": "unavailable",
                "available": False,
                "voice_name": None,
                "reason": f"Fish Audio unreachable ({exc}).",
            }

        self._health_cache = out
        self._health_cache_ts = now
        return dict(out)

    async def synthesize(
        self,
        text: str,
        reference_id: Optional[str] = None,
        audio_format: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes exact spoken summary bytes using `POST /v1/tts`.
        Raises `FishSpeechError` on invalid credentials, malformed IDs, billing/rate errors,
        timeouts, or invalid binary payloads.
        """
        if not self.is_configured:
            raise FishSpeechError(
                "Fish Audio TTS is not configured. Set FISH_API_KEY on the backend.",
                status_code=503,
            )

        clean_text = re.sub(r"\s+", " ", (text or "").strip())
        if not clean_text:
            raise FishSpeechError("No speakable speech summary text was provided.", status_code=422)

        chosen_ref = self._validate_reference_id(reference_id)
        chosen_fmt = (audio_format or settings.FISH_TTS_FORMAT or "mp3").strip().lower()
        if chosen_fmt not in SUPPORTED_FISH_FORMATS:
            raise FishSpeechError(
                f"Unsupported Fish Audio output format '{chosen_fmt}'.",
                status_code=400,
            )

        chosen_model = (model or settings.FISH_TTS_MODEL or "s3-pro-free").strip()
        if chosen_model not in SUPPORTED_FISH_MODELS:
            raise FishSpeechError(
                f"Unsupported Fish Audio model '{chosen_model}'. Use s3-pro-free or s3-pro.",
                status_code=400,
            )

        url = f"{self.base_url}/v1/tts"
        headers = {
            "Authorization": f"Bearer {settings.FISH_API_KEY.strip()}",
            "Content-Type": "application/json",
            "model": chosen_model,
            "User-Agent": "HealthMonitorSystem/1.0",
        }
        payload: Dict[str, Any] = {
            "text": clean_text,
            "format": chosen_fmt,
        }
        if chosen_ref:
            payload["reference_id"] = chosen_ref

        last_err: Optional[FishSpeechError] = None
        active_model = chosen_model
        for attempt in range(2):
            headers["model"] = active_model
            req_timeout = (
                min(10.0, float(settings.FISH_TTS_TIMEOUT_SECONDS))
                if active_model == "s3-pro-free" and attempt == 0
                else float(settings.FISH_TTS_TIMEOUT_SECONDS)
            )
            try:
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    resp = await client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                last_err = FishSpeechError(
                    "Fish Audio TTS request timed out. Check network connectivity.",
                    status_code=504,
                )
                if attempt == 0:
                    if active_model == "s3-pro-free":
                        logger.warning("Fish Audio s3-pro-free timed out; retrying with s3-pro.")
                        active_model = "s3-pro"
                    await asyncio.sleep(0.4)
                    continue
                raise last_err from exc
            except httpx.HTTPError as exc:
                logger.error("Fish Audio network failure: %s", type(exc).__name__)
                raise FishSpeechError(
                    f"Fish Audio network error: {type(exc).__name__}",
                    status_code=502,
                ) from exc

            # Never retry auth or billing or invalid client errors
            if resp.status_code in (401, 403):
                raise FishSpeechError(
                    "Fish Audio authentication failed. Verify FISH_API_KEY.",
                    status_code=resp.status_code,
                )
            if resp.status_code == 402:
                raise FishSpeechError(
                    "Fish Audio billing or credit limit reached (HTTP 402). "
                    "Check API credits or use FISH_TTS_MODEL=s3-pro-free.",
                    status_code=402,
                )
            if resp.status_code in (400, 404, 422):
                err_msg = _extract_fish_error_message(resp)
                raise FishSpeechError(
                    f"Fish Audio rejected request (HTTP {resp.status_code}): {err_msg}",
                    status_code=resp.status_code,
                )
            if resp.status_code == 429:
                if attempt == 0:
                    wait_s = min(2.5, float(resp.headers.get("retry-after", "1.2") or 1.2))
                    await asyncio.sleep(wait_s)
                    continue
                raise FishSpeechError(
                    "Fish Audio fair-use or rate limit reached (HTTP 429). Retry shortly or enable fallback.",
                    status_code=429,
                )
            if resp.status_code >= 500:
                if attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
                raise FishSpeechError(
                    f"Fish Audio upstream error (HTTP {resp.status_code}).",
                    status_code=502,
                )

            media_type = validate_fish_audio_bytes(
                resp.content,
                resp.headers.get("content-type", ""),
                chosen_fmt,
            )
            return {
                "audio_bytes": resp.content,
                "media_type": media_type,
                "format": chosen_fmt,
                "provider": "fish_audio",
                "model": active_model,
                "reference_id": chosen_ref,
            }

        raise last_err or FishSpeechError("Fish Audio TTS synthesis failed.", status_code=502)


def _extract_fish_error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            return str(data.get("message") or data.get("detail") or data.get("error") or resp.text[:160])
    except Exception:
        pass
    return (resp.text or "Invalid request")[:160]


fish_speech_service = FishAudioTTSService()
