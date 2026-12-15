"""Regression tests for contextual search result memory and ordinal voice commands."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ai_engine.contextual_results import SessionResultStore, parse_ordinal_selection
from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import build_default_tool_registry
from automation.app_launcher import AppLauncher
from automation.browser import BrowserAutomation
from automation.file_manager import FileManager
from automation.media_control import MediaController, YouTubeVideo
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from security.audit_log import AuditLogger
from security.permissions import PermissionManager


@pytest.mark.parametrize(
    ("utterance", "exp_pos", "exp_last", "exp_prev", "exp_type"),
    [
        ("Open first.", 1, False, False, None),
        ("Open second.", 2, False, False, None),
        ("Open third.", 3, False, False, None),
        ("Open fourth.", 4, False, False, None),
        ("Open fifth.", 5, False, False, None),
        ("Open last.", None, True, False, None),
        ("Open the first one.", 1, False, False, None),
        ("Open the second file.", 2, False, False, "file"),
        ("Open number two.", 2, False, False, None),
        ("Open result three.", 3, False, False, None),
        ("Select the second.", 2, False, False, None),
        ("Open the previous result.", 1, False, True, None),
        ("Go back to the first one.", 1, False, False, None),
        ("Play third.", 3, False, False, None),
    ],
)
def test_parse_all_ordinal_variants(
    utterance: str,
    exp_pos: int | None,
    exp_last: bool,
    exp_prev: bool,
    exp_type: str | None,
) -> None:
    ref = parse_ordinal_selection(utterance)
    assert ref is not None
    assert ref.position == exp_pos
    assert ref.is_last is exp_last
    assert ref.is_previous_result is exp_prev
    assert ref.preferred_type == exp_type


async def test_ordinal_commands_never_trigger_platform_lookup() -> None:
    recognizer = IntentRecognizer()
    for phrase in (
        "Open first",
        "Open second",
        "Open third",
        "Open last",
        "Select the second",
        "Go back to the first one",
        "Open the previous result",
    ):
        res = await recognizer.recognize(phrase)
        assert res.intent == IntentType.CONTEXT_SELECT
        assert res.intent != IntentType.OPEN_PLATFORM


async def _make_test_engine(tmp_path: Path):
    db = Database(tmp_path / "ctx.db")
    await run_migrations(db)
    bus = EventBus()
    sm = AssistantStateMachine(bus)
    opened_files: list[str] = []
    opened_urls: list[str] = []
    launched_apps: list[str] = []

    docs = tmp_path / "Documents"
    docs.mkdir()
    (docs / "Shreejit_Resume.docx").write_text("r1", encoding="utf-8")
    (docs / "Shreejit_Resume.pdf").write_text("r2", encoding="utf-8")
    (docs / "SOURABH_Resume.docx").write_text("r3", encoding="utf-8")
    proj = docs / "AlphaFolder"
    proj.mkdir()

    fm = FileManager(
        search_roots=[docs],
        known_folders={"documents": docs},
        opener=lambda p: opened_files.append(str(p)),
    )
    browser = BrowserAutomation(opener=lambda u: opened_urls.append(u) or True)
    media = MediaController(
        browser=browser,
        yt_extractor=lambda q, limit: [
            YouTubeVideo(
                index=i,
                title=f"{q} Tutorial #{i}",
                url=f"https://www.youtube.com/watch?v=vid{i}",
                channel="EduChannel",
                duration_seconds=300,
            )
            for i in range(1, limit + 1)
        ],
    )
    from types import SimpleNamespace

    launcher = AppLauncher(
        spawner=lambda target: launched_apps.append(str(target)) or SimpleNamespace(pid=1234),
        uri_opener=lambda uri: launched_apps.append(uri) or True,
    )
    perms = PermissionManager()
    reg = build_default_tool_registry(
        perms,
        AuditLogger(db),
        app_launcher=launcher,
        browser_automation=browser,
        file_manager=fm,
        media_controller=media,
    )
    store = SessionResultStore(ttl_seconds=300.0)
    engine = ConversationEngine(
        groq_client=GroqClient(api_key=""),
        intent_recognizer=IntentRecognizer(
            platform_registry=browser.registry, app_launcher=launcher
        ),
        planner=ActionPlanner(reg),
        tool_registry=reg,
        response_generator=ResponseGenerator(),
        conversations=ConversationMemory(db),
        state_machine=sm,
        event_bus=bus,
        media_controller=media,
        session_results=store,
    )
    return db, engine, store, opened_files, opened_urls, launched_apps, docs


async def test_find_resume_open_3_then_open_second_end_to_end(tmp_path: Path) -> None:
    db, engine, store, opened_files, opened_urls, _apps, _docs = await _make_test_engine(tmp_path)
    try:
        t1 = await engine.process_user_message("Find resume")
        conv_id = t1.conversation_id
        assert t1.assistant_message["action_status"] == "executed"
        assert "SOURABH_Resume.docx" in t1.assistant_message["content"]

        # Existing numeric command: Open 3
        t2 = await engine.process_user_message("Open 3", conversation_id=conv_id)
        assert t2.assistant_message["action_status"] == "executed"
        opened_names_after_3 = Path(opened_files[-1]).name

        # Ordinal follow-up: Open second (must open 2nd item, not platform "second")
        t3 = await engine.process_user_message("Open second", conversation_id=conv_id)
        assert t3.intent.intent == IntentType.CONTEXT_SELECT
        assert t3.assistant_message["action_status"] == "executed"
        second_name = Path(opened_files[-1]).name
        assert second_name != opened_names_after_3
        assert opened_urls == []

        # Out-of-range position
        t4 = await engine.process_user_message("Open fifth", conversation_id=conv_id)
        assert t4.assistant_message["action_status"] == "clarification_needed"
        assert "does not exist" in t4.assistant_message["content"]

        # Other session isolation: must NOT see conv_id's list
        other_conv = await engine.process_user_message("Hello", conversation_id="other-session")
        iso = await engine.process_user_message(
            "Open second", conversation_id=other_conv.conversation_id
        )
        assert iso.assistant_message["action_status"] == "clarification_needed"
        assert "no recent search results" in iso.assistant_message["content"].lower()
    finally:
        await db.dispose()


async def test_youtube_search_then_play_third_and_general_types(tmp_path: Path) -> None:
    db, engine, store, opened_files, opened_urls, launched_apps, docs = await _make_test_engine(
        tmp_path
    )
    try:
        yt_search = await engine.process_user_message("Search YouTube for Python tutorials")
        conv_id = yt_search.conversation_id
        assert yt_search.assistant_message["action_status"] == "executed"

        yt_pick = await engine.process_user_message("Play third", conversation_id=conv_id)
        assert yt_pick.intent.intent == IntentType.CONTEXT_SELECT
        assert yt_pick.assistant_message["action_status"] == "executed"
        assert opened_urls[-1] == "https://www.youtube.com/watch?v=vid3"

        # Application, website, folder, and document result lists recorded in session
        store.record_results(
            conversation_id=conv_id,
            source_tool="app_search",
            result_type="application",
            items=[
                {"display_name": "Notepad", "target": "Notepad"},
                {"display_name": "Calculator", "target": "Calculator"},
            ],
        )
        app_pick = await engine.process_user_message("Open second", conversation_id=conv_id)
        assert app_pick.assistant_message["action_status"] == "executed"
        assert launched_apps

        store.record_results(
            conversation_id=conv_id,
            source_tool="platform_search",
            result_type="website",
            items=[
                {"display_name": "GitHub", "target": "GitHub"},
                {"display_name": "ChatGPT", "target": "ChatGPT"},
            ],
        )
        web_pick = await engine.process_user_message("Open the first one", conversation_id=conv_id)
        assert web_pick.assistant_message["action_status"] == "executed"
        assert "github.com" in opened_urls[-1]

        store.record_results(
            conversation_id=conv_id,
            source_tool="document_search",
            result_type="document",
            items=[
                {
                    "display_name": "Shreejit_Resume.docx",
                    "target": str(docs / "Shreejit_Resume.docx"),
                },
                {
                    "display_name": "Shreejit_Resume.pdf",
                    "target": str(docs / "Shreejit_Resume.pdf"),
                },
            ],
        )
        doc_pick = await engine.process_user_message("Open last", conversation_id=conv_id)
        assert doc_pick.assistant_message["action_status"] == "executed"
        assert Path(opened_files[-1]).name == "Shreejit_Resume.pdf"

        # Expired list check
        store._ttl_seconds = 0.01
        time.sleep(0.03)
        exp = await engine.process_user_message("Open first", conversation_id=conv_id)
        assert exp.assistant_message["action_status"] == "clarification_needed"
        assert "expired" in exp.assistant_message["content"].lower()
    finally:
        await db.dispose()


async def test_contextual_selection_preserves_sensitive_file_permissions(tmp_path: Path) -> None:
    db, engine, store, _opened_files, _opened_urls, _apps, _docs = await _make_test_engine(
        tmp_path
    )
    try:
        secret_dir = tmp_path / ".ssh"
        secret_dir.mkdir()
        secret_file = secret_dir / "id_rsa"
        secret_file.write_text("private", encoding="utf-8")

        conv = await engine.process_user_message("Hello")
        store.record_results(
            conversation_id=conv.conversation_id,
            source_tool="file_search",
            result_type="file",
            items=[{"display_name": "id_rsa", "target": str(secret_file)}],
        )
        blocked = await engine.process_user_message(
            "Open first", conversation_id=conv.conversation_id
        )
        assert blocked.assistant_message["action_status"] == "permission_denied"
    finally:
        await db.dispose()
