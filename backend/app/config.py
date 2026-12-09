"""
Centralized environment configuration using Pydantic BaseSettings.

All sensitive credentials (Groq LLM, STT, TTS API keys and XiaoZhi tokens) are
loaded exclusively from environment variables / `.env` and are never exposed
through public API payloads or log streams.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration for the Health Monitoring Multimodal System."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI Powered Health Intilligence System"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    HOST: str = "0.0.0.0"
    PORT: int = 8000
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = (
        "https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net,"
        "http://localhost:8000,"
        "http://127.0.0.1:8000"
    )

    # Independent Groq Credentials & Models
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

    GROQ_LLM_API_KEY: str = ""
    GROQ_LLM_MODEL: str = "qwen/qwen3.8-27b"
    GROQ_LLM_TIMEOUT_SECONDS: float = 30.0
    GROQ_LLM_MAX_TOKENS: int = 1024

    GROQ_STT_API_KEY: str = ""
    GROQ_STT_MODEL: str = "whisper-large-v3-turbo"
    GROQ_STT_TIMEOUT_SECONDS: float = 30.0

    GROQ_TTS_API_KEY: str = ""
    GROQ_TTS_MODEL: str = "canopylabs/orpheus-v1-english"
    GROQ_TTS_VOICE: str = "troy"
    GROQ_TTS_RESPONSE_FORMAT: str = "wav"
    GROQ_TTS_TIMEOUT_SECONDS: float = 30.0

    # Independent Fish Audio Credentials & Models (TTS-Only)
    FISH_BASE_URL: str = "https://api.fish.audio"
    FISH_API_KEY: str = ""
    FISH_TTS_MODEL: str = "s3-pro"
    FISH_TTS_REFERENCE_ID: str = "933563129e564b19a115bedd57b7406a"
    FISH_TTS_FORMAT: str = "mp3"
    FISH_TTS_TIMEOUT_SECONDS: float = 30.0
    TTS_DEFAULT_PROVIDER: str = "fish_audio"

    # Local Storage Paths
    SQLITE_DB_PATH: str = "data/sqlite/health_monitor.db"
    SQLITE_BACKUP_DIR: str = "data/sqlite/backups"
    FAISS_INDEX_PATH: str = "data/faiss/medical_guidelines.index"
    FAISS_META_PATH: str = "data/faiss/index_metadata.json"
    TELEMETRY_RETENTION_DAYS: int = 30

    # IoT & Signal Quality Parameters
    IOT_DEVICE_TOKEN: str = ""
    IOT_STALE_AFTER_SECONDS: int = 60
    IOT_OFFLINE_AFTER_SECONDS: int = 300

    # NLP & RAG Model Identifiers
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    SUMMARIZATION_MODEL_NAME: str = "google/flan-t5-small"
    CAUSAL_LM_MODEL_NAME: str = "distilbert/distilgpt2"
    INTENT_TRANSFORMER_MODEL_NAME: str = "distilbert-base-uncased"
    RAG_CHUNK_TARGET_TOKENS: int = 280
    RAG_CHUNK_OVERLAP_TOKENS: int = 40
    RAG_TOP_K_DENSE: int = 12
    RAG_TOP_K_BM25: int = 12
    RAG_TOP_N_FINAL: int = 4
    RAG_CONFIDENCE_THRESHOLD: float = Field(default=0.45, ge=0.0, le=1.0)

    # XiaoZhi Voice Assistant Integration
    XIAOZHI_ENABLED: bool = True
    XIAOZHI_DEVICE_WS_ENABLED: bool = True
    XIAOZHI_CLOUD_MCP_ENABLED: bool = False
    XIAOZHI_MCP_ENDPOINT: str = "wss://api.xiaozhi.me/mcp/"
    XIAOZHI_MCP_TOKEN: str = ""
    XIAOZHI_RECONNECT_SECONDS: int = 5

    # Isolated Facial Emotion Recognition & Wellness Vision Subsystem (additive; optional)
    VISION_ENABLED: bool = True
    VISION_CAMERA_ENABLED: bool = True
    VISION_MODELS_PATH: str = "data/vision/models"
    VISION_RETENTION_HOURS: int = Field(default=24, ge=1, le=720)
    VISION_GATEWAY_URL: str = ""
    VISION_ESP32_CAM_SECRET_KEY: str = ""
    VISION_ESP32_HEARTBEAT_TIMEOUT_SECONDS: int = 30
    VISION_ESP32_CAPTURE_TIMEOUT_SECONDS: int = 12
    VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL: bool = False
    VISION_DEFAULT_CONSENT_REQUIRED: bool = True

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    def resolve_path(self, relative_or_abs: str) -> Path:
        path = Path(relative_or_abs)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def sqlite_db_file(self) -> Path:
        return self.resolve_path(self.SQLITE_DB_PATH)

    @property
    def sqlite_backup_dir(self) -> Path:
        return self.resolve_path(self.SQLITE_BACKUP_DIR)

    @property
    def faiss_index_file(self) -> Path:
        return self.resolve_path(self.FAISS_INDEX_PATH)

    @property
    def faiss_meta_file(self) -> Path:
        return self.resolve_path(self.FAISS_META_PATH)

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "models"

    @property
    def vision_models_dir(self) -> Path:
        return self.resolve_path(self.VISION_MODELS_PATH)

    @property
    def vision_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "vision"

    @property
    def corpus_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "corpus"

    @property
    def datasets_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "datasets"

    @property
    def eval_results_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "eval_results"

    @property
    def frontend_dir(self) -> Path:
        return PROJECT_ROOT / "frontend"


def mask_secret(secret: str) -> str:
    """Returns a non-sensitive presence indicator without exposing key characters."""
    if not secret or secret.startswith("gsk_replace") or secret.startswith("replace_"):
        return "not_configured"
    return f"configured (len={len(secret)})"


settings = Settings()
