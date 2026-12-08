"""
Official Groq Chat Completions client (`GROQ_LLM_API_KEY`, default `qwen/qwen3.8-27b`).

Supports:
- Synchronous completions and OpenAI-compatible function/tool calling
- True SSE token streaming (`stream=True`) with `<think>...</think>` reasoning suppression
- Automatic pre-stream and tool-calling fallback across Groq reasoning/tool models
  (`qwen/qwen3.8-27b` -> `openai/gpt-oss-120b` -> `openai/gpt-oss-20b`) on rate-limit,
  transient server errors, or model-specific `tool_use_failed` errors
- Strict credential isolation: never borrows STT/TTS keys or logs secret values
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from backend.app.config import settings

logger = logging.getLogger("health_monitor.services.groq_llm")

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FALLBACK_MODELS: List[str] = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
TRANSIENT_STATUSES = {408, 429, 500, 502, 503, 504}


class GroqLLMError(RuntimeError):
    """Raised when the Groq LLM service is unconfigured or fails."""


def strip_reasoning_blocks(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in cleaned.lower():
        # Strip unclosed leading think block if model truncated before </think>
        cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    return cleaned if cleaned else text.strip()


class _ThinkStreamFilter:
    """Incremental filter that suppresses `<think>...</think>` blocks during token streaming."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        out: List[str] = []
        while self._buf:
            if self._in_think:
                end_idx = self._buf.lower().find("</think>")
                if end_idx == -1:
                    # Retain tail in case </think> spans chunks
                    if len(self._buf) > 12:
                        self._buf = self._buf[-12:]
                    break
                self._buf = self._buf[end_idx + 8 :].lstrip("\n")
                self._in_think = False
            else:
                start_idx = self._buf.lower().find("<think>")
                if start_idx != -1:
                    if start_idx > 0:
                        out.append(self._buf[:start_idx])
                    self._buf = self._buf[start_idx + 7 :]
                    self._in_think = True
                else:
                    # Hold back potential partial `<think` prefix
                    lt_idx = self._buf.rfind("<")
                    if lt_idx != -1 and len(self._buf) - lt_idx < 8:
                        if lt_idx > 0:
                            out.append(self._buf[:lt_idx])
                        self._buf = self._buf[lt_idx:]
                        break
                    out.append(self._buf)
                    self._buf = ""
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _is_reasoning_model(model_id: str) -> bool:
    m = model_id.lower()
    return "qwen" in m or "gpt-oss" in m or "r1" in m


def _should_fallback(status_code: int, body_text: str) -> bool:
    if status_code in TRANSIENT_STATUSES:
        return True
    low = body_text.lower()
    if status_code == 400 and "tool_use_failed" in low:
        return True
    return any(
        phrase in low
        for phrase in (
            "rate_limit",
            "rate limit",
            "tokens per minute",
            "tokens per day",
            "capacity",
            "overloaded",
            "temporarily_unavailable",
        )
    )


class GroqLLMService:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.GROQ_LLM_API_KEY
        self.model = model or settings.GROQ_LLM_MODEL
        self.base_url = (base_url or settings.GROQ_BASE_URL).rstrip("/")
        self.timeout = timeout or settings.GROQ_LLM_TIMEOUT_SECONDS
        self.last_model_used: Optional[str] = None

    def _resolve_key(self) -> str:
        key = (self._api_key or settings.GROQ_LLM_API_KEY or "").strip()
        if not key or key.startswith("gsk_replace") or key.startswith("replace_"):
            raise GroqLLMError("GROQ_LLM_API_KEY is not configured.")
        return key

    @property
    def is_configured(self) -> bool:
        key = (self._api_key or settings.GROQ_LLM_API_KEY or "").strip()
        return bool(key) and not key.startswith("gsk_replace") and not key.startswith("replace_")

    def _model_chain(self, prefer_tool_capable: bool = False, prefer_fast: bool = False) -> List[str]:
        chain: List[str] = []
        if prefer_fast:
            candidates = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", self.model]
        elif prefer_tool_capable and self.model.lower().startswith("qwen/"):
            # On Groq, gpt-oss models execute OpenAI function-calling schema reliably,
            # while qwen3.8 excels at streaming grounded text synthesis.
            candidates = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", self.model]
        else:
            candidates = [self.model, *FALLBACK_MODELS]
        for m in candidates:
            if m and m not in chain:
                chain.append(m)
        return chain

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        prefer_fast: bool = False,
    ) -> Dict[str, Any]:
        key = self._resolve_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "HealthMonitorSystem/1.0",
        }

        chain = self._model_chain(prefer_tool_capable=bool(tools), prefer_fast=prefer_fast)
        last_err: Optional[str] = None
        t0 = time.perf_counter()

        for model_idx, model_id in enumerate(chain):
            base_max = max_tokens or settings.GROQ_LLM_MAX_TOKENS
            eff_max = max(base_max, 2048) if (_is_reasoning_model(model_id) and not prefer_fast) else base_max
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": eff_max,
            }
            if "gpt-oss" in model_id.lower():
                if prefer_fast:
                    payload["reasoning_effort"] = "low"
            elif _is_reasoning_model(model_id):
                payload["reasoning_format"] = "hidden"
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice

            for attempt in range(2):
                try:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        resp = await client.post(url, json=payload, headers=headers)
                except httpx.HTTPError as exc:
                    logger.warning("Groq LLM network error on %s: %s", model_id, type(exc).__name__)
                    last_err = f"Groq LLM network error ({type(exc).__name__})"
                    break

                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise GroqLLMError("Groq LLM returned empty choices.")
                    msg = choices[0].get("message", {}) or {}
                    raw_content = msg.get("content") or ""
                    content = strip_reasoning_blocks(raw_content) if raw_content else ""
                    tool_calls = msg.get("tool_calls") or []
                    if not tools and not tool_calls and not content.strip() and model_idx + 1 < len(chain):
                        logger.warning("Groq LLM %s returned empty content; trying fallback model.", model_id)
                        last_err = f"Groq LLM {model_id} returned empty content"
                        break
                    used_model = data.get("model", model_id)
                    self.last_model_used = used_model
                    return {
                        "content": content,
                        "tool_calls": msg.get("tool_calls") or [],
                        "raw_message": msg,
                        "model": used_model,
                        "fallback_used": model_idx > 0,
                        "usage": data.get("usage", {}),
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }

                body_text = getattr(resp, "text", "") or ""
                if resp.status_code in (401, 403):
                    raise GroqLLMError(
                        f"Groq LLM authentication failed (HTTP {resp.status_code}). Check GROQ_LLM_API_KEY."
                    )

                if resp.status_code == 429 and attempt == 0:
                    retry_after = float(resp.headers.get("retry-after", "3"))
                    await asyncio.sleep(min(6.0, max(1.0, retry_after)))
                    continue

                if _should_fallback(resp.status_code, body_text):
                    logger.warning("Groq LLM %s returned HTTP %d; trying fallback model.", model_id, resp.status_code)
                    last_err = f"Groq LLM HTTP {resp.status_code}"
                    break

                logger.error("Groq LLM HTTP %d error on %s", resp.status_code, model_id)
                raise GroqLLMError(f"Groq LLM returned HTTP {resp.status_code}")

        raise GroqLLMError(last_err or "All configured Groq LLM models failed.")

    async def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> AsyncGenerator[str, None]:
        """Streams clean text tokens from Groq SSE `/chat/completions`, with pre-stream model failover."""
        key = self._resolve_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "HealthMonitorSystem/1.0",
        }

        chain = self._model_chain(prefer_tool_capable=False)
        last_err: Optional[str] = None

        for model_id in chain:
            base_max = max_tokens or settings.GROQ_LLM_MAX_TOKENS
            eff_max = max(base_max, 2048) if _is_reasoning_model(model_id) else base_max
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": eff_max,
                "stream": True,
            }
            if _is_reasoning_model(model_id):
                payload["reasoning_format"] = "hidden"

            stream_started = False
            think_filter = _ThinkStreamFilter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async with client.stream("POST", url, json=payload, headers=headers) as resp:
                        if resp.status_code in (401, 403):
                            raise GroqLLMError(
                                f"Groq LLM authentication failed (HTTP {resp.status_code}). Check GROQ_LLM_API_KEY."
                            )
                        if resp.status_code != 200:
                            err_bytes = await resp.aread()
                            err_text = err_bytes.decode("utf-8", errors="ignore")
                            if _should_fallback(resp.status_code, err_text):
                                logger.warning(
                                    "Groq LLM stream %s returned HTTP %d; failing over.",
                                    model_id,
                                    resp.status_code,
                                )
                                last_err = f"Groq LLM stream HTTP {resp.status_code}"
                                continue
                            raise GroqLLMError(f"Groq LLM returned HTTP {resp.status_code}")

                        stream_started = True
                        self.last_model_used = model_id
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            raw_data = line[6:].strip()
                            if raw_data == "[DONE]":
                                break
                            try:
                                parsed = json.loads(raw_data)
                            except json.JSONDecodeError:
                                continue
                            choices = parsed.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            chunk = delta.get("content")
                            if chunk:
                                clean = think_filter.feed(chunk)
                                if clean:
                                    yield clean
                        tail = think_filter.flush()
                        if tail:
                            yield tail
                        return
            except GroqLLMError:
                raise
            except httpx.HTTPError as exc:
                if stream_started:
                    raise GroqLLMError(f"Groq LLM stream interrupted: {type(exc).__name__}") from exc
                logger.warning("Groq LLM stream network error on %s: %s", model_id, type(exc).__name__)
                last_err = f"Groq LLM network error ({type(exc).__name__})"
                continue

        raise GroqLLMError(last_err or "All Groq LLM streaming models failed.")


groq_llm_service = GroqLLMService()
