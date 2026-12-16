"""Unit and integration tests for Windows system volume control, permissions, and clarification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.language_manager import LanguageManager
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import build_default_tool_registry
from automation.browser import BrowserAutomation
from automation.media_control import MediaController
from core.errors import PermissionDeniedError
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from security.audit_log import AuditLogger
from security.permissions import PermissionManager


class _FakeAudioAdapter:
    """In-memory mock of WindowsAudioAdapter for deterministic OS volume verification."""

    def __init__(self, volume: int = 30, muted: bool = False) -> None:
        self.volume = volume
        self.muted = muted
        self.calls: list[tuple[str, int | bool | None]] = []
        self.fail_with: Exception | None = None
        self.refuse_mute_confirm: bool = False

    def get_state(self) -> tuple[int, bool]:
        if self.fail_with is not None:
            raise self.fail_with
        return self.volume, self.muted

    def set_mute(self, mute: bool) -> tuple[int, bool]:
        self.calls.append(("set_mute", mute))
        if self.fail_with is not None:
            raise self.fail_with
        if self.refuse_mute_confirm:
            return self.volume, not mute
        self.muted = mute
        return self.volume, self.muted

    def set_volume(self, percent: int) -> tuple[int, bool]:
        self.calls.append(("set_volume", percent))
        if self.fail_with is not None:
            raise self.fail_with
        self.volume = max(0, min(100, int(percent)))
        return self.volume, self.muted

    def adjust_volume(self, delta_percent: int) -> tuple[int, bool]:
        self.calls.append(("adjust_volume", delta_percent))
        if self.fail_with is not None:
            raise self.fail_with
        self.volume = max(0, min(100, self.volume + delta_percent))
        return self.volume, self.muted


def test_intent_recognizer_volume_commands_en_hi_hinglish() -> None:
    rec = IntentRecognizer(None)
    expected = [
        ("Increase volume.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
        ("Decrease volume.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
        (
            "Set volume to 50 percent.",
            IntentType.MEDIA_CONTROL,
            {"action": "volume_set", "volume_percent": 50},
        ),
        ("Mute volume.", IntentType.MEDIA_CONTROL, {"action": "mute"}),
        ("Unmute volume.", IntentType.MEDIA_CONTROL, {"action": "unmute"}),
        (
            "Volume full kar do.",
            IntentType.MEDIA_CONTROL,
            {"action": "volume_set", "volume_percent": 100},
        ),
        ("Awaaz thodi kam kar do.", IntentType.MEDIA_CONTROL, {"action": "volume_down"}),
        ("Volume badha do.", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
        (
            "Mera volume 40 percent kar do.",
            IntentType.MEDIA_CONTROL,
            {"action": "volume_set", "volume_percent": 40},
        ),
        ("Sound mute kar do.", IntentType.MEDIA_CONTROL, {"action": "mute"}),
        ("आवाज़ बढ़ा दो।", IntentType.MEDIA_CONTROL, {"action": "volume_up"}),
    ]
    for utterance, exp_intent, exp_params in expected:
        res = rec.classify_by_rules(utterance)
        assert res is not None, f"No rule match for {utterance}"
        assert res.intent == exp_intent
        assert res.parameters == exp_params

    bare = rec.classify_by_rules("volume")
    assert bare is not None
    assert bare.intent == IntentType.CHAT
    assert bare.parameters.get("clarify") is True


@pytest.mark.asyncio
async def test_volume_permissions_and_destructive_guards(tmp_path: Path) -> None:
    db = Database(tmp_path / "vol_perm.db")
    await run_migrations(db)
    try:
        audio = _FakeAudioAdapter(volume=40, muted=False)
        media = MediaController(browser=BrowserAutomation(), audio_adapter=audio)
        registry = build_default_tool_registry(
            PermissionManager(), AuditLogger(db), media_controller=media
        )

        # Phase gate metadata check: volume must NOT claim Phase 7, while media_control is active
        mc_spec = registry.get("media_control")
        sc_spec = registry.get("system_control")
        assert mc_spec is not None and mc_spec.implemented is True
        assert sc_spec is not None and "volume" not in sc_spec.description.lower()

        # Safe volume commands succeed WITHOUT user_confirmed=True
        up = await registry.execute("media_control", {"action": "volume_up"}, user_confirmed=False)
        assert up.success is True and up.data["volume_percent"] == 50
        set_v = await registry.execute(
            "media_control", {"action": "volume_set", "volume_percent": 75}, user_confirmed=False
        )
        assert set_v.success is True and set_v.data["volume_percent"] == 75
        muted = await registry.execute("media_control", {"action": "mute"}, user_confirmed=False)
        assert muted.success is True and muted.data["muted"] is True
        unmuted = await registry.execute(
            "media_control", {"action": "unmute"}, user_confirmed=False
        )
        assert unmuted.success is True and unmuted.data["muted"] is False

        # Destructive/sensitive system operations STILL require confirmation
        with pytest.raises(PermissionDeniedError):
            await registry.execute(
                "system_control", {"raw_command": "shutdown computer"}, user_confirmed=False
            )
        with pytest.raises(PermissionDeniedError):
            await registry.execute(
                "file_delete", {"path": str(tmp_path / "x.txt")}, user_confirmed=False
            )
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_volume_voice_text_consistency_clarification_and_os_failure(tmp_path: Path) -> None:
    db = Database(tmp_path / "vol_e2e.db")
    await run_migrations(db)
    try:
        audio = _FakeAudioAdapter(volume=30, muted=False)
        media = MediaController(browser=BrowserAutomation(), audio_adapter=audio)
        registry = build_default_tool_registry(
            PermissionManager(), AuditLogger(db), media_controller=media
        )
        bus = EventBus()
        sm = AssistantStateMachine(bus)
        groq = MagicMock(spec=GroqClient)
        groq.is_configured = False
        engine = ConversationEngine(
            groq_client=groq,
            intent_recognizer=IntentRecognizer(None),
            planner=ActionPlanner(registry),
            tool_registry=registry,
            response_generator=ResponseGenerator(),
            conversations=ConversationMemory(db),
            state_machine=sm,
            event_bus=bus,
            language_manager=LanguageManager(),
        )

        # Standalone "volume" clarifies cleanly in BOTH voice and text without changing volume
        for mode in ("voice", "text"):
            turn_clarify = await engine.process_user_message("volume", input_mode=mode)
            assert turn_clarify.action_status == "clarification_needed"
            assert not audio.calls

        # Consistent execution across voice and text
        t_voice = await engine.process_user_message(
            "Mera volume 40 percent kar do.", input_mode="voice"
        )
        assert t_voice.action_status == "executed"
        assert audio.volume == 40

        t_text = await engine.process_user_message("Volume full kar do.", input_mode="text")
        assert t_text.action_status == "executed"
        assert audio.volume == 100

        # Truthful failure when OS endpoint fails (no fake success)
        audio.fail_with = RuntimeError("COM endpoint unavailable")
        t_fail = await engine.process_user_message("Increase volume.", input_mode="voice")
        assert t_fail.action_status == "execution_failed"
        assert "failed" in t_fail.assistant_message["content"].lower()

        # Truthful failure when OS refuses mute confirmation
        audio.fail_with = None
        audio.refuse_mute_confirm = True
        t_bad_mute = await engine.process_user_message("Mute volume.", input_mode="text")
        assert t_bad_mute.action_status == "execution_failed"
        assert "did not confirm mute" in t_bad_mute.assistant_message["content"].lower()
    finally:
        await db.dispose()
