"""Live Windows verification for Phase 6: Universal Platforms, Desktop Apps, and YouTube/Media."""

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from config import Settings
from container import build_container


async def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        ts = Settings(
            JARVIS_ENV="test",
            JARVIS_DB_PATH=str(Path(td) / "live6.db"),
            JARVIS_CAPTURES_DIR=str(Path(td) / "cap"),
            JARVIS_LOGS_DIR=str(Path(td) / "logs"),
        )
        c = await build_container(ts)

        commands = [
            "Open ChatGPT.",
            "Open Gemini.",
            "Open Claude.",
            "Open Perplexity.",
            "Search ChatGPT for how to build an AI agent.",
            "Search GitHub for MERN stack projects.",
            "Search YouTube for machine learning tutorials.",
            "Open VS Code.",
            "Open Calculator.",
            "Search Google for Python tutorials.",
            "Open ZorgonUnknownPlatform.",
            "Open javascript:alert(1).",
            "Open MissingDesktopAppXYZ.",
        ]

        for cmd in commands:
            turn = await c.conversation_engine.process_user_message(cmd)
            print(
                f"CMD: {cmd}\n"
                f"  -> intent={turn.intent.intent.value} | "
                f"status={turn.assistant_message['action_status']}\n"
                f"  -> {turn.assistant_message['content']}"
            )

        print("\nTesting live YouTube playback ('Play Saiyaara'):")
        play_turn = await c.conversation_engine.process_user_message("Play Saiyaara")
        print(
            f"  -> intent={play_turn.intent.intent.value} | "
            f"status={play_turn.assistant_message['action_status']}\n"
            f"  -> {play_turn.assistant_message['content']}"
        )

        print("\nTesting audio state read via pycaw:")
        print(f"  -> {c.media_controller.status()}")

        await c.database.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
