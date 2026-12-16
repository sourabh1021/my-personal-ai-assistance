"""Typed application configuration and structured path management."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_engine.model_config import (
    FALLBACK_CHAT_MODEL,
    PRIMARY_CHAT_MODEL,
    resolve_chat_model_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_app_root() -> Path:
    """Resolve installation / resource root containing bundled code & read-only model assets."""
    override = os.environ.get("JARVIS_APP_ROOT", "").strip()
    if override:
        return Path(override)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(str(meipass))
    return PROJECT_ROOT


def resolve_user_data_root(env_mode: str, explicit_dir: str = "") -> Path:
    """Resolve persistent per-user storage outside the read-only Windows installation folder."""
    if explicit_dir.strip():
        return Path(explicit_dir.strip())
    env_override = os.environ.get("JARVIS_USER_DATA_DIR", "").strip()
    if env_override:
        return Path(env_override)
    if env_mode == "production":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "JARVIS AI 3.0"
        return Path.home() / "AppData" / "Roaming" / "JARVIS AI 3.0"
    return resolve_app_root()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="JARVIS AI 3.0", alias="JARVIS_APP_NAME")
    app_version: str = "3.0.0"
    env: Literal["development", "production", "test"] = Field(
        default="development", alias="JARVIS_ENV"
    )
    user_data_dir_raw: str = Field(default="", alias="JARVIS_USER_DATA_DIR")
    app_root_raw: str = Field(default="", alias="JARVIS_APP_ROOT")
    host: str = Field(default="127.0.0.1", alias="JARVIS_HOST")
    port: int = Field(default=8000, alias="JARVIS_PORT")
    log_level: str = Field(default="INFO", alias="JARVIS_LOG_LEVEL")
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,app://-",
        alias="JARVIS_CORS_ORIGINS",
    )

    db_path_raw: str = Field(default="data/jarvis.db", alias="JARVIS_DB_PATH")
    captures_dir_raw: str = Field(default="data/captures", alias="JARVIS_CAPTURES_DIR")
    logs_dir_raw: str = Field(default="data/logs", alias="JARVIS_LOGS_DIR")

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    ai_provider: str = Field(default="groq", alias="JARVIS_AI_PROVIDER")
    groq_model: str = Field(
        default=PRIMARY_CHAT_MODEL,
        validation_alias=AliasChoices("JARVIS_GROQ_MODEL", "GROQ_PRIMARY_MODEL", "GROQ_MODEL"),
    )
    groq_fallback_model: str = Field(
        default=FALLBACK_CHAT_MODEL,
        validation_alias=AliasChoices("JARVIS_GROQ_FALLBACK_MODEL", "GROQ_FALLBACK_MODEL"),
    )
    model_migration_notices: list[str] = Field(default_factory=list, exclude=True)
    vision_model: str = Field(
        default="qwen/qwen3.8-27b",
        alias="JARVIS_VISION_MODEL",
    )
    vision_models_dir_raw: str = Field(
        default="data/models/vision",
        alias="JARVIS_VISION_MODELS_DIR",
    )
    detection_device: Literal["auto", "gpu", "cpu"] = Field(
        default="auto",
        alias="JARVIS_DETECTION_DEVICE",
    )

    wake_word: str = Field(default="jarvis", alias="JARVIS_WAKE_WORD")
    wake_sensitivity: float = Field(default=0.5, alias="JARVIS_WAKE_SENSITIVITY")
    vosk_model_dir_raw: str = Field(
        default="data/models/vosk-model-small-en-us-0.15",
        alias="JARVIS_VOSK_MODEL_DIR",
    )
    voice_auto_start: bool = Field(default=False, alias="JARVIS_VOICE_AUTO_START")
    auto_startup_greeting: bool = Field(default=True, alias="JARVIS_AUTO_STARTUP_GREETING")
    voice_device_index: int | None = Field(default=None, alias="JARVIS_VOICE_DEVICE_INDEX")
    tts_provider: Literal["f5_tts", "sapi5"] = Field(
        default="f5_tts", alias="JARVIS_TTS_PROVIDER"
    )
    tts_voice: str = Field(default="", alias="JARVIS_TTS_VOICE")
    tts_rate: int = Field(default=145, alias="JARVIS_TTS_RATE")
    tts_volume: float = Field(default=1.0, alias="JARVIS_TTS_VOLUME")
    tts_output_device_index: int | None = Field(
        default=None, alias="JARVIS_TTS_OUTPUT_DEVICE_INDEX"
    )
    conversation_timeout: float = Field(default=8.0, alias="JARVIS_CONVERSATION_TIMEOUT")
    stt_primary_model: str = Field(
        default="whisper-large-v3", alias="JARVIS_STT_PRIMARY_MODEL"
    )
    stt_secondary_model: str = Field(
        default="whisper-large-v3-turbo", alias="JARVIS_STT_SECONDARY_MODEL"
    )
    stt_language: str = Field(default="auto", alias="JARVIS_STT_LANGUAGE")
    language_preference: Literal["auto", "en", "hi", "hinglish"] = Field(
        default="auto", alias="JARVIS_LANGUAGE_PREFERENCE"
    )
    stt_custom_vocabulary_raw: str = Field(
        default="", alias="JARVIS_STT_CUSTOM_VOCABULARY"
    )
    vad_model_path_raw: str = Field(
        default="data/models/vad/silero_vad.onnx", alias="JARVIS_VAD_MODEL_PATH"
    )
    vad_threshold: float = Field(default=0.45, alias="JARVIS_VAD_THRESHOLD")
    vad_pre_roll_ms: int = Field(default=560, alias="JARVIS_VAD_PRE_ROLL_MS")
    vad_post_roll_ms: int = Field(default=160, alias="JARVIS_VAD_POST_ROLL_MS")
    vad_min_speech_ms: int = Field(default=160, alias="JARVIS_VAD_MIN_SPEECH_MS")
    vad_short_silence_ms: int = Field(default=448, alias="JARVIS_VAD_SHORT_SILENCE_MS")
    vad_long_silence_ms: int = Field(default=864, alias="JARVIS_VAD_LONG_SILENCE_MS")
    tesseract_cmd: str = Field(default="", alias="TESSERACT_CMD")

    def model_post_init(self, __context: Any) -> None:
        """Sanitize model defaults and load userData .env overrides in production mode."""
        if self.env == "production" and self.user_env_path.exists():
            user_vals = dotenv_values(self.user_env_path)
            if not self.groq_api_key and user_vals.get("GROQ_API_KEY"):
                self.groq_api_key = str(user_vals["GROQ_API_KEY"]).strip()
            if not self.tesseract_cmd and user_vals.get("TESSERACT_CMD"):
                self.tesseract_cmd = str(user_vals["TESSERACT_CMD"]).strip()
        resolved = resolve_chat_model_config(
            env_primary=self.groq_model,
            env_fallback=self.groq_fallback_model,
        )
        self.groq_model = resolved.primary_model
        self.groq_fallback_model = resolved.fallback_model
        if resolved.migrations:
            self.model_migration_notices = list(resolved.migrations)

    @property
    def app_root(self) -> Path:
        """Root containing read-only bundled application resources."""
        if self.app_root_raw.strip():
            return Path(self.app_root_raw.strip())
        return resolve_app_root()

    @property
    def user_data_root(self) -> Path:
        """Writable user data root (kept in AppData in production)."""
        return resolve_user_data_root(self.env, self.user_data_dir_raw)

    @property
    def user_env_path(self) -> Path:
        """Path where user-configured secrets/settings (.env) are persisted safely."""
        if self.env == "production":
            return self.user_data_root / ".env"
        return PROJECT_ROOT / ".env"

    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        origins = [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]
        if "file://" not in origins:
            origins.append("null")
        return origins

    @property
    def db_path(self) -> Path:
        """Resolve SQLite database path inside persistent user data directory."""
        return self._resolve_user_path(self.db_path_raw)

    @property
    def captures_dir(self) -> Path:
        """Resolve screenshot/camera capture directory inside user data directory."""
        return self._resolve_user_path(self.captures_dir_raw)

    @property
    def logs_dir(self) -> Path:
        """Resolve log directory inside user data directory."""
        return self._resolve_user_path(self.logs_dir_raw)

    @property
    def vosk_model_dir(self) -> Path:
        """Resolve bundled local Vosk speech/wake-word model directory."""
        return self._resolve_app_path(self.vosk_model_dir_raw)

    @property
    def vision_models_dir(self) -> Path:
        """Resolve bundled local ONNX vision models directory."""
        return self._resolve_app_path(self.vision_models_dir_raw)

    @property
    def vad_model_path(self) -> Path:
        """Resolve bundled local Silero VAD ONNX model path."""
        return self._resolve_app_path(self.vad_model_path_raw)

    @property
    def resolved_tesseract_cmd(self) -> Path | None:
        """Resolve Tesseract executable path, repairing accidental \\t escapes in .env."""
        raw = self.tesseract_cmd.strip().replace("\t", r"\t")
        if raw:
            candidate = Path(raw)
            if candidate.exists():
                return candidate
        for default_path in (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ):
            if default_path.exists():
                return default_path
        return None

    def _resolve_path(self, raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.app_root / path

    def _resolve_app_path(self, raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.app_root / path

    def _resolve_user_path(self, raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.user_data_root / path

    def ensure_directories(self) -> None:
        """Create required writable runtime directories if missing."""
        if self.env == "production":
            self.user_data_root.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
