"""Live Groq verification script for Phase 2 acceptance testing."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from ai_engine.groq_client import AIServiceError, GroqClient
from config import get_settings


async def main() -> int:
    settings = get_settings()
    client = GroqClient(
        api_key=settings.groq_api_key,
        preferred_model=settings.groq_model,
        fallback_model=settings.groq_fallback_model,
    )

    print("1) Verifying Groq credentials and model availability...")
    verification = await client.verify_models()
    print(f"   Connected:           {verification.connected}")
    print(f"   Preferred model:     {verification.preferred_model}")
    print(f"   Preferred available: {verification.preferred_available}")
    print(f"   Active model:        {verification.active_model}")
    print(f"   Message:             {verification.message}")

    if not verification.connected:
        return 1

    print("\n2) Sending live test conversation...")
    try:
        reply, model_used = await client.chat_completion(
            [
                {"role": "system", "content": "Reply in one concise sentence."},
                {"role": "user", "content": "What is artificial intelligence?"},
            ]
        )
        print(f"   Model used: {model_used}")
        print(f"   Reply:      {reply}")
    except AIServiceError as exc:
        print(f"   Conversation failed ({exc.error_code}): {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
