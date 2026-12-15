"""Safe configuration inspection routes (never exposes raw API keys)."""

from fastapi import APIRouter
from pydantic import BaseModel

from api.deps import ContainerDep
from voice.vocabulary import DEFAULT_CONTEXT_VOCABULARY

router = APIRouter(prefix="/api/settings", tags=["settings"])


class UpdateSettingsRequest(BaseModel):
    auto_startup_greeting: bool | None = None
    custom_vocabulary: list[str] | None = None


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
    return {
        "app_name": s.app_name,
        "env": s.env,
        "ai_provider": s.ai_provider,
        "groq_configured": container.groq_client.is_configured,
        "groq_key_masked": _mask_secret(s.groq_api_key),
        "groq_model": s.groq_model,
        "groq_fallback_model": s.groq_fallback_model,
        "active_model": verification.active_model if verification else None,
        "preferred_model_available": (verification.preferred_available if verification else False),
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
    }


@router.patch("")
async def update_public_settings(
    body: UpdateSettingsRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Persist user-configurable preferences (e.g. Automatic Startup Greeting, vocabulary)."""
    if body.auto_startup_greeting is not None:
        await container.database.set_user_setting(
            "auto_startup_greeting", bool(body.auto_startup_greeting)
        )
        container.voice_manager.set_auto_startup_greeting(bool(body.auto_startup_greeting))
    if body.custom_vocabulary is not None:
        cleaned = [str(x).strip() for x in body.custom_vocabulary if str(x).strip()]
        await container.database.set_user_setting("custom_vocabulary", cleaned)
        container.voice_manager.set_custom_vocabulary(cleaned)
    return await get_public_settings(container)
