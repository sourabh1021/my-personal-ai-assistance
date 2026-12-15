"""Safe configuration inspection routes (never exposes raw API keys)."""

from fastapi import APIRouter

from api.deps import ContainerDep

router = APIRouter(prefix="/api/settings", tags=["settings"])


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
    }
