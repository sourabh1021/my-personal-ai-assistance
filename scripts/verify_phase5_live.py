"""Live Windows verification for Phase 5: Open YouTube, AppLauncher, and FileManager."""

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
            JARVIS_DB_PATH=str(Path(td) / "live5.db"),
            JARVIS_CAPTURES_DIR=str(Path(td) / "cap"),
            JARVIS_LOGS_DIR=str(Path(td) / "logs"),
        )
        c = await build_container(ts)

        print("1) Registered Windows Applications:")
        for app in c.app_launcher.list_apps():
            name = app["display_name"]
            avail = app["available"]
            path = app["resolved_path"]
            print(f"   - {name}: available={avail} ({path})")

        print("\n2) Testing 'Open YouTube' in default Windows browser:")
        yt = await c.conversation_engine.process_user_message("Open YouTube")
        yt_status = yt.assistant_message["action_status"]
        print(f"   Intent: {yt.intent.intent.value} | Status: {yt_status}")
        print(f"   Reply:  {yt.assistant_message['content']}")

        print("\n3) Testing 'Open Notepad':")
        np = await c.conversation_engine.process_user_message("Open Notepad")
        np_status = np.assistant_message["action_status"]
        print(f"   Intent: {np.intent.intent.value} | Status: {np_status}")
        print(f"   Reply:  {np.assistant_message['content']}")

        print("\n4) Testing File Search ('Find my Python'):")
        fs = await c.conversation_engine.process_user_message("Find my Python")
        fs_status = fs.assistant_message["action_status"]
        print(f"   Intent: {fs.intent.intent.value} | Status: {fs_status}")
        print(f"   Reply:\n{fs.assistant_message['content']}")

        await c.database.dispose()
        return 0 if (yt_status == "executed" and np_status == "executed") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
