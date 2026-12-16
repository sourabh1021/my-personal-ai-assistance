"""Safe configuration inspection routes (never exposes raw API keys)."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ai_engine.model_config import (
    APPROVED_CHAT_MODELS,
    is_deprecated_chat_model,
    resolve_chat_model_config,
)
from api.deps import ContainerDep
from voice.vocabulary import DEFAULT_CONTEXT_VOCABULARY

router = APIRouter(prefix="/api/settings", tags=["settings"])


class UpdateSettingsRequest(BaseModel):
    auto_startup_greeting: bool | None = None
    custom_vocabulary: list[str] | None = None
    groq_api_key: str | None = None
    groq_model: str | None = None
    groq_fallback_model: str | None = None
    language_preference: Literal["auto", "en", "hi", "hinglish"] | None = None


def _persist_env_key(env_path: Path, key: str, value: str) -> None:
    """Safely upsert a key in an .env file without removing unrelated entries."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    updated_lines: list[str] = []
    replaced = False
    prefix = f"{key}="
    for line in lines:
        if line.strip().startswith(prefix):
            updated_lines.append(f"{key}={value}")
            replaced = True
        else:
            updated_lines.append(line)
    if not replaced:
        updated_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def _mask_secret(secret: str) -> str:
    cleaned = secret.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


@router.get("")
async def get_public_settings(container: ContainerDep) -> dict[str, object]:
    """Return non-sensitive runtime configuration for the UI."""
    s = container.settings
    verification = container.groq_client.last_verification
    auto_greeting = await container.database.get_user_setting(
        "auto_startup_greeting", s.auto_startup_greeting
    )
    custom_vocab = await container.database.get_user_setting("custom_vocabulary", [])
    voice_st = container.voice_manager.status()
    lang_snap = container.language_manager.status_snapshot()
    return {
        "app_name": s.app_name,
        "app_version": s.app_version,
        "env": s.env,
        "user_data_dir": str(s.user_data_root),
        "ai_provider": s.ai_provider,
        "groq_configured": container.groq_client.is_configured,
        "groq_key_masked": _mask_secret(s.groq_api_key),
        "groq_model": container.groq_client.preferred_model,
        "groq_fallback_model": container.groq_client.fallback_model,
        "active_model": verification.active_model if verification else None,
        "preferred_model_available": (verification.preferred_available if verification else False),
        "active_model_available": bool(
            verification and verification.connected and verification.active_model
        ),
        "available_models": list(verification.available_models) if verification else [],
        "approved_chat_models": list(APPROVED_CHAT_MODELS),
        "last_model_error": container.groq_client.last_model_error,
        "model_migration_notices": container.groq_client.migration_notices,
        "vision_model": s.vision_model,
        "wake_word": s.wake_word,
        "conversation_timeout": s.conversation_timeout,
        "tts_provider": s.tts_provider,
        "tts_voice_profile": "JARVIS_SHAAN" if s.tts_provider == "f5_tts" else "Windows SAPI5",
        "tts_rate": s.tts_rate,
        "tts_volume": s.tts_volume,
        "auto_startup_greeting": bool(auto_greeting),
        "stt_primary_model": s.stt_primary_model,
        "stt_secondary_model": s.stt_secondary_model,
        "custom_vocabulary": custom_vocab or [],
        "default_vocabulary": list(DEFAULT_CONTEXT_VOCABULARY),
        "language_preference": lang_snap["language_preference"],
        "detected_input_language": lang_snap["detected_input_language"],
        "current_response_language": lang_snap["current_response_language"],
        "is_code_switched": lang_snap["is_code_switched"],
        "active_stt_provider": voice_st.get("stt_provider", "groq_whisper_v3"),
        "active_tts_provider": voice_st.get("tts_provider", s.tts_provider),
    }


@router.patch("")
async def update_public_settings(
    body: UpdateSettingsRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Persist user-configurable preferences (greeting, vocabulary, and approved chat models)."""
    if body.auto_startup_greeting is not None:
        await container.database.set_user_setting(
            "auto_startup_greeting", bool(body.auto_startup_greeting)
        )
        container.voice_manager.set_auto_startup_greeting(bool(body.auto_startup_greeting))
    if body.custom_vocabulary is not None:
        cleaned = [str(x).strip() for x in body.custom_vocabulary if str(x).strip()]
        await container.database.set_user_setting("custom_vocabulary", cleaned)
        container.voice_manager.set_custom_vocabulary(cleaned)
    if body.language_preference is not None:
        await container.database.set_user_setting("language_preference", body.language_preference)
        container.language_manager.set_preference(body.language_preference)
        container.voice_manager.set_language_preference(body.language_preference)
        snap = container.language_manager.status_snapshot()
        await container.event_bus.publish(
            "language.updated",
            {
                "language_preference": snap["language_preference"],
                "detected_language": snap["detected_input_language"],
                "response_language": snap["current_response_language"],
                "is_code_switched": snap["is_code_switched"],
            },
        )

    model_changed = False
    if body.groq_api_key is not None:
        cleaned_key = body.groq_api_key.strip()
        if not cleaned_key or "\n" in cleaned_key or "\r" in cleaned_key:
            raise HTTPException(
                status_code=400,
                detail="Invalid Groq API key. Provide a single-line non-empty key.",
            )
        _persist_env_key(container.settings.user_env_path, "GROQ_API_KEY", cleaned_key)
        container.settings.groq_api_key = cleaned_key
        container.groq_client.configure_api_key(cleaned_key)
        container.vision_provider.configure_api_key(cleaned_key)
        container.voice_manager.configure_api_key(cleaned_key)
        if container.settings.env != "test":
            await container.groq_client.verify_models()

    if body.groq_model is not None or body.groq_fallback_model is not None:
        for field_name, candidate in (
            ("groq_model", body.groq_model),
            ("groq_fallback_model", body.groq_fallback_model),
        ):
            if candidate is not None and is_deprecated_chat_model(candidate):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Deprecated model '{candidate}' for {field_name} is not supported; "
                        "use 'openai/gpt-oss-120b' or 'openai/gpt-oss-20b'."
                    ),
                )
        resolved = resolve_chat_model_config(
            explicit_primary=body.groq_model,
            explicit_fallback=body.groq_fallback_model,
            persisted_primary=container.groq_client.preferred_model,
            persisted_fallback=container.groq_client.fallback_model,
            env_primary=container.settings.groq_model,
            env_fallback=container.settings.groq_fallback_model,
        )
        if body.groq_model is not None:
            await container.database.set_user_setting("groq_model", resolved.primary_model)
            model_changed = True
        if body.groq_fallback_model is not None:
            await container.database.set_user_setting(
                "groq_fallback_model", resolved.fallback_model
            )
            model_changed = True
        if model_changed:
            container.groq_client.configure_models(
                preferred_model=resolved.primary_model,
                fallback_model=resolved.fallback_model,
                migration_notices=list(
                    dict.fromkeys(
                        [*container.groq_client.migration_notices, *resolved.migrations]
                    )
                ),
            )
            if container.groq_client.is_configured and container.settings.env != "test":
                await container.groq_client.verify_models()

    return await get_public_settings(container)
