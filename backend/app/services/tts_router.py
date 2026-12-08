"""
Unified Text-to-Speech provider router decoupling provider selection from callers.

Coexists clean, independent adapters for:
- `groq`: Groq Canopy Labs Orpheus (`canopylabs/orpheus-v1-english`, WAV)
- `fish_audio`: Fish Audio (`s3-pro-free` / `s3-pro`, MP3/WAV/Opus)

Enforces:
- Exact same validated `speech_summary` string passed untouched to whichever adapter runs
- No silent cross-provider fallback unless `fallback_enabled=True` is explicitly set
- Honest reporting of requested vs actual provider used (`fallback_used`)
- Independent Groq STT and LLM pipelines remain completely unaffected
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from backend.app.config import mask_secret, settings
from backend.app.db.repositories import AuditAndSettingsRepository
from backend.app.services.fish_speech import FishSpeechError, fish_speech_service
from backend.app.services.groq_speech import groq_speech_service

logger = logging.getLogger("health_monitor.services.tts_router")

SUPPORTED_TTS_PROVIDERS = ("groq", "fish_audio")


class TTSRoutingError(RuntimeError):
    """Raised when TTS synthesis fails on the selected provider (and optional fallback)."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_provider_name(provider: Optional[str]) -> str:
    val = (provider or "").strip().lower()
    if val in ("fish", "fish_audio", "fish-audio"):
        return "fish_audio"
    if val == "groq":
        return "groq"
    return ""


def get_active_tts_preferences() -> tuple[str, bool]:
    """Reads persisted single-user TTS provider & explicit fallback toggle from SQLite (Fish Audio default)."""
    try:
        st = AuditAndSettingsRepository().get_all_settings()
    except Exception:
        st = {}
    prov = (
        normalize_provider_name(st.get("tts_provider"))
        or normalize_provider_name(settings.TTS_DEFAULT_PROVIDER)
        or "fish_audio"
    )
    fallback = bool(st.get("tts_fallback_enabled", False))
    return prov, fallback


async def get_all_tts_providers_status(force_refresh: bool = False) -> Dict[str, Any]:
    """Returns non-paid status, configuration, and availability for both TTS providers."""
    active_provider, fallback_enabled = get_active_tts_preferences()

    groq_ready = groq_speech_service.tts_configured
    groq_status: Dict[str, Any] = {
        "provider": "groq",
        "display_name": "Groq Orpheus",
        "configured": groq_ready,
        "available": groq_ready,
        "status": "available" if groq_ready else "unconfigured",
        "key_status": mask_secret(settings.GROQ_TTS_API_KEY),
        "missing_env_var": None if groq_ready else "GROQ_TTS_API_KEY",
        "model": settings.GROQ_TTS_MODEL,
        "format": "wav",
        "voices": ["troy", "autumn", "diana", "hannah", "austin", "daniel"],
        "reason": (
            f"Ready ({settings.GROQ_TTS_MODEL})"
            if groq_ready
            else "Missing GROQ_TTS_API_KEY environment variable on backend."
        ),
    }

    fish_status = await fish_speech_service.check_health(force_refresh=force_refresh)

    return {
        "selected_provider": active_provider,
        "fallback_enabled": fallback_enabled,
        "stt_provider": "groq",
        "stt_model": settings.GROQ_STT_MODEL,
        "llm_provider": "groq",
        "llm_model": settings.GROQ_LLM_MODEL,
        "providers": {
            "groq": groq_status,
            "fish_audio": fish_status,
        },
    }


async def _run_single_provider(
    provider: str,
    text: str,
    voice: Optional[str],
    language: str,
    exact_text: bool,
    reference_id: Optional[str],
) -> Dict[str, Any]:
    if provider == "fish_audio":
        if language.lower() not in ("en", "en-us", "en-gb", "english"):
            # Fish Audio models support English cleanly; preserve explicit language parity unless specified
            pass
        eff_ref = reference_id
        if eff_ref is None:
            try:
                saved_ref = (AuditAndSettingsRepository().get_all_settings().get("fish_tts_reference_id") or "").strip()
                if saved_ref:
                    eff_ref = saved_ref
            except Exception:
                pass
        res = await fish_speech_service.synthesize(
            text=text,
            reference_id=eff_ref,
        )
        return {
            "audio_bytes": res["audio_bytes"],
            "media_type": res["media_type"],
            "format": res["format"],
            "provider_used": "fish_audio",
            "model_used": res["model"],
            "voice_used": res.get("reference_id") or "default",
        }

    # Default / explicit Groq adapter
    wav_bytes, fallback_err, chosen_voice = await groq_speech_service.synthesize(
        text=text,
        voice=voice,
        language=language,
        exact_text=exact_text,
    )
    if not wav_bytes:
        raise TTSRoutingError(fallback_err or "Groq TTS synthesis unavailable.", status_code=422)
    return {
        "audio_bytes": wav_bytes,
        "media_type": "audio/wav",
        "format": "wav",
        "provider_used": "groq",
        "model_used": settings.GROQ_TTS_MODEL,
        "voice_used": chosen_voice,
    }


async def synthesize_with_provider(
    text: str,
    provider: Optional[str] = None,
    voice: Optional[str] = None,
    reference_id: Optional[str] = None,
    language: str = "en",
    exact_text: bool = True,
    fallback_enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Synthesizes the exact `speech_summary` text using the selected TTS provider.
    Only falls back to the secondary provider if `fallback_enabled=True`.
    """
    default_prov, default_fb = get_active_tts_preferences()
    if provider is not None and provider.strip():
        chosen = normalize_provider_name(provider)
        if not chosen:
            raise TTSRoutingError(
                f"Unknown TTS provider '{provider}'. Expected 'groq' or 'fish_audio'.",
                status_code=400,
            )
    else:
        chosen = default_prov

    use_fallback = default_fb if fallback_enabled is None else bool(fallback_enabled)

    try:
        res = await _run_single_provider(
            provider=chosen,
            text=text,
            voice=voice,
            language=language,
            exact_text=exact_text,
            reference_id=reference_id,
        )
        return {
            **res,
            "requested_provider": chosen,
            "fallback_used": False,
            "fallback_reason": None,
        }
    except (FishSpeechError, TTSRoutingError) as primary_exc:
        primary_msg = str(primary_exc)
        status_code = getattr(primary_exc, "status_code", 422) or 422

        if not use_fallback:
            raise TTSRoutingError(primary_msg, status_code=status_code) from primary_exc

        secondary = "groq" if chosen == "fish_audio" else "fish_audio"
        logger.warning(
            "Primary TTS provider '%s' failed (%s); explicit fallback trying '%s'.",
            chosen,
            primary_msg,
            secondary,
        )
        try:
            fb_res = await _run_single_provider(
                provider=secondary,
                text=text,
                voice=voice,
                language=language,
                exact_text=exact_text,
                reference_id=reference_id,
            )
            return {
                **fb_res,
                "requested_provider": chosen,
                "fallback_used": True,
                "fallback_reason": f"{chosen} failed ({primary_msg}); used {secondary}.",
            }
        except (FishSpeechError, TTSRoutingError) as secondary_exc:
            raise TTSRoutingError(
                f"{chosen} failed ({primary_msg}); fallback {secondary} also failed ({secondary_exc}).",
                status_code=status_code,
            ) from secondary_exc
