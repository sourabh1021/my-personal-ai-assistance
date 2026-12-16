"""Comprehensive Phase 10 Productivity tests (deterministic clocks & safe mocks)."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.tool_registry import build_default_tool_registry
from config import Settings
from core.errors import PermissionDeniedError
from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine
from main import create_app
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory, MemoryValidationError
from productivity.manager import ProductivityManager
from productivity.time_parser import parse_natural_schedule, to_iso_utc
from security.permissions import PermissionManager


class _MutableClock:
    def __init__(self, initial: dt.datetime) -> None:
        self.now = initial.astimezone(dt.UTC)

    def __call__(self) -> dt.datetime:
        return self.now

    def advance(self, **kwargs: int) -> None:
        self.now = self.now + dt.timedelta(**kwargs)


async def _setup_prod(tmp_path: Path, clock: _MutableClock | None = None):
    db = Database(tmp_path / "phase10.db")
    await run_migrations(db)
    bus = EventBus()
    ltm = LongTermMemory(db)
    sm = AssistantStateMachine(event_bus=bus)
    prod = ProductivityManager(
        database=db,
        event_bus=bus,
        long_term_memory=ltm,
        state_machine=sm,
        now_fn=clock,
    )
    return db, bus, ltm, sm, prod


# ---------------------------------------------------------------------------
# 1. Tasks, Notes, Calendar, Focus, Preferences & Drafts Unit Tests
# ---------------------------------------------------------------------------


def test_task_lifecycle_filters_and_priority_ordering(tmp_path: Path):
    async def _run():
        clock = _MutableClock(dt.datetime(2026, 12, 16, 4, 30, tzinfo=dt.UTC))
        db, _bus, _ltm, _sm, prod = await _setup_prod(tmp_path, clock)
        try:
            low = await prod.tasks.create_task(title="Organize desktop", priority="low")
            urg = await prod.tasks.create_task(
                title="Submit ML assignment",
                priority="urgent",
                due_date="2026-12-16",
                due_time="17:00",
                category="study",
                tags=["ml", "college"],
            )
            past = await prod.tasks.create_task(
                title="Overdue tax form",
                priority="high",
                due_date="2026-12-10",
            )
            pending = await prod.tasks.list_tasks(view="pending")
            assert [t["title"] for t in pending] == [
                "Submit ML assignment",
                "Overdue tax form",
                "Organize desktop",
            ]
            overdue = await prod.tasks.list_tasks(view="overdue")
            assert [t["id"] for t in overdue] == [past["id"]]

            searched = await prod.tasks.list_tasks(search="assignment")
            assert len(searched) == 1 and searched[0]["id"] == urg["id"]

            done = await prod.tasks.update_task(urg["id"], status="completed")
            assert done is not None and done["status"] == "completed" and done["completed_at"]

            # Clean delete
            assert await prod.tasks.delete_task(low["id"]) is True
            assert await prod.tasks.get_task(low["id"]) is None
        finally:
            await db.dispose()

    asyncio.run(_run())


def test_reminders_persistence_restart_recovery_recurrence_and_dedup(tmp_path: Path):
    async def _run():
        clock = _MutableClock(dt.datetime(2026, 12, 16, 4, 0, tzinfo=dt.UTC))
        db_file = tmp_path / "rem_restart.db"
        db1 = Database(db_file)
        await run_migrations(db1)
        bus1 = EventBus()
        prod1 = ProductivityManager(database=db1, event_bus=bus1, now_fn=clock)

        one_time = await prod1.reminders.create_reminder(
            title="Drink water",
            when_text="in 10 minutes",
        )
        assert not one_time.get("ambiguous")

        daily = await prod1.reminders.create_reminder(
            title="Evening study",
            remind_at_utc=to_iso_utc(clock() + dt.timedelta(minutes=30)),
            recurrence="daily",
        )
        # Ambiguous request asks clarification instead of inventing a time
        ambig = await prod1.reminders.create_reminder(
            title="Remind me later", when_text="Remind me later"
        )
        assert ambig.get("ambiguous") is True

        # Simulate backend shutdown before due time, advance clock 35 mins (missed both!)
        await db1.dispose()
        clock.advance(minutes=35)

        # Fresh backend boot against the SAME SQLite file
        db2 = Database(db_file)
        bus2 = EventBus()
        prod2 = ProductivityManager(database=db2, event_bus=bus2, now_fn=clock)
        try:
            fired = await prod2.reminders.process_due_reminders()
            assert len(fired) == 2
            # Calling process_due_reminders again MUST NOT fire duplicate notifications
            fired_again = await prod2.reminders.process_due_reminders()
            assert fired_again == []

            notifs = await prod2.notifications.list_notifications()
            assert len(notifs) == 2
            assert any("Missed while offline" in n["body"] for n in notifs)

            # Recurring daily reminder MUST advance +1 day and remain scheduled
            daily_after = await prod2.reminders.get_reminder(daily["id"])
            assert daily_after is not None
            assert daily_after["status"] == "scheduled"
            assert daily_after["trigger_count"] == 1
            assert daily_after["remind_at_utc"] > to_iso_utc(clock())

            # Snooze one-time reminder +15 mins, then trigger when due
            snoozed = await prod2.reminders.snooze_reminder(one_time["id"], minutes=15)
            assert snoozed is not None and snoozed["status"] == "snoozed"
            clock.advance(minutes=16)
            fired_snooze = await prod2.reminders.process_due_reminders()
            assert len(fired_snooze) == 1
        finally:
            await db2.dispose()

    asyncio.run(_run())


def test_notes_fts_search_and_memory_consent_enforced(tmp_path: Path):
    async def _run():
        db, _bus, _ltm, _sm, prod = await _setup_prod(tmp_path)
        try:
            with pytest.raises(MemoryValidationError):
                await prod.notes.create_note(
                    title="Secret Idea",
                    content="Should fail without consent",
                    save_to_memory=True,
                    memory_consent_given=False,
                )

            note = await prod.notes.create_note(
                title="Jarvis Architecture",
                content="Modular SQLite and Whisper pipeline",
                category="project",
                tags=["jarvis", "ai"],
                pinned=True,
                save_to_memory=True,
                memory_consent_given=True,
            )
            assert note["pinned"] is True and note["linked_memory_id"] is not None

            found = await prod.notes.list_notes(search="Whisper")
            assert len(found) == 1 and found[0]["id"] == note["id"]

            arch = await prod.notes.update_note(note["id"], archived=True)
            assert arch is not None and arch["archived"] is True
            assert await prod.notes.list_notes(search="Whisper", include_archived=False) == []
        finally:
            await db.dispose()

    asyncio.run(_run())


def test_calendar_conflicts_recurrence_and_focus_timer(tmp_path: Path):
    async def _run():
        clock = _MutableClock(dt.datetime(2026, 12, 16, 4, 0, tzinfo=dt.UTC))
        db, _bus, _ltm, sm, prod = await _setup_prod(tmp_path, clock)
        try:
            start1 = to_iso_utc(dt.datetime(2026, 12, 16, 9, 0, tzinfo=dt.UTC))
            ev1 = await prod.calendar.create_event(
                title="Project Sync",
                start_at_utc=start1,
                duration_minutes=60,
                recurrence="weekly",
            )
            assert ev1["conflicts"] == []

            # Overlapping event MUST detect conflict cleanly
            ev2 = await prod.calendar.create_event(
                title="Design Review",
                start_at_utc=to_iso_utc(dt.datetime(2026, 12, 16, 9, 30, tzinfo=dt.UTC)),
                duration_minutes=30,
            )
            assert len(ev2["conflicts"]) == 1 and ev2["conflicts"][0]["id"] == ev1["id"]
            assert prod.calendar.external_sync_status()["external_calendar_connected"] is False

            # Focus timer start / pause / resume / complete + weekly stats
            sess = await prod.focus.start_session(subject="Deep Learning", duration_minutes=25)
            clock.advance(minutes=10)
            paused = await prod.focus.pause_session(sess["id"])
            assert paused is not None and paused["elapsed_seconds"] == 600
            clock.advance(minutes=5)  # Paused time must NOT accumulate
            resumed = await prod.focus.resume_session(sess["id"])
            assert resumed is not None and resumed["elapsed_seconds"] == 600
            clock.advance(minutes=15)
            done_list = await prod.focus.check_completions()
            assert len(done_list) == 1 and done_list[0]["status"] == "completed"
            stats = await prod.focus.stats(days=7)
            assert stats["completed_sessions"] == 1 and stats["period_focus_minutes"] == 25.0

            # Speaking voice state prevents notification speech interruption
            spoken: list[str] = []
            prod.notifications._speech_cb = lambda txt: spoken.append(txt)  # noqa: SLF001
            await prod.notifications.update_preferences({"voice_announcements_enabled": True})
            sm._state = AssistantState.SPEAKING  # noqa: SLF001
            n_speaking = await prod.notifications.notify(
                source_type="system",
                source_id="s1",
                title="While Speaking",
                body="Do not interrupt TTS",
                dedupe_key="speak-test-1",
            )
            assert n_speaking is not None and n_speaking["spoken"] is False and spoken == []
        finally:
            await db.dispose()

    asyncio.run(_run())


def test_planner_non_destructive_preferences_secret_block_and_email_honesty(tmp_path: Path):
    async def _run():
        clock = _MutableClock(dt.datetime(2026, 12, 16, 4, 0, tzinfo=dt.UTC))
        db, _bus, _ltm, _sm, prod = await _setup_prod(tmp_path, clock)
        try:
            low_t = await prod.tasks.create_task(title="Clean downloads", priority="low")
            high_t = await prod.tasks.create_task(title="Finish report", priority="high")

            plan = await prod.planner.build_daily_plan(available_minutes=180)
            assert plan["modified_database"] is False
            assert plan["top_priorities"][0]["id"] == high_t["id"]

            # Propose deferral without changing DB
            prop = await prod.planner.propose_weekend_deferral()
            assert prop["confirmation_required"] is True and prop["applied"] is False
            unchanged = await prod.tasks.get_task(low_t["id"])
            assert unchanged is not None and unchanged["due_date"] is None

            # Applying without confirmation must raise
            with pytest.raises(PermissionError):
                await prod.planner.apply_weekend_deferral(user_confirmed=False)

            # Secret preference rejected
            with pytest.raises(ValueError):
                await prod.preferences.set_preference(
                    key="my_password", value="hunter2", consent_given=True
                )

            # Email draft honest integration & confirmation check
            draft = await prod.email.create_draft(
                recipient="prof@example.com",
                subject="Project Update",
                body="Submitted Phase 10 milestone.",
            )
            res_send = await prod.email.prepare_send(draft["id"])
            assert res_send["sent"] is False
            assert "no authenticated email account" in res_send["message"].lower()

            brief = await prod.briefing.generate_briefing(greeting="Good morning.")
            assert "Finish report" in brief["summary"]
            assert brief["pending_count"] == 2
        finally:
            await db.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Multilingual EN / HI / Hinglish Intent, Planner & Security Policy Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_intent", "expected_tool"),
    [
        ("Add a task to study machine learning tomorrow.", IntentType.TASK, "task_manage"),
        ("Show my pending tasks.", IntentType.TASK, "task_manage"),
        ("Mark my assignment as completed.", IntentType.TASK, "task_manage"),
        ("आज के सारे काम बताओ।", IntentType.TASK, "task_manage"),
        ("Kal mujhe assignment complete karna hai.", IntentType.TASK, "task_manage"),
        ("Remind me after 30 minutes.", IntentType.REMINDER, "reminder_manage"),
        ("Remind me tomorrow at 9 AM.", IntentType.REMINDER, "reminder_manage"),
        ("Remind me every day at 8 PM to study.", IntentType.REMINDER, "reminder_manage"),
        (
            "Kal subah 8 baje mujhe college ke liye remind karna.",
            IntentType.REMINDER,
            "reminder_manage",
        ),
        ("Snooze this reminder for 15 minutes.", IntentType.REMINDER, "reminder_manage"),
        ("Create a note about my project.", IntentType.NOTE, "note_manage"),
        ("Remember this idea.", IntentType.NOTE, "note_manage"),
        ("Is idea ko note kar lo.", IntentType.NOTE, "note_manage"),
        ("Find my notes about Jarvis.", IntentType.NOTE, "note_manage"),
        ("Schedule a project meeting tomorrow at 3 PM.", IntentType.CALENDAR, "calendar_manage"),
        ("Show my events this week.", IntentType.CALENDAR, "calendar_manage"),
        ("Cancel tomorrow's meeting.", IntentType.CALENDAR, "calendar_delete"),
        ("Delete task ML assignment", IntentType.TASK, "task_delete"),
        ("Delete note Jarvis", IntentType.NOTE, "note_delete"),
        ("Start a 25-minute focus session.", IntentType.FOCUS_MODE, "focus_manage"),
        ("Plan my day.", IntentType.DAILY_PLAN, "daily_plan"),
        ("Good morning, Jarvis.", IntentType.DAILY_BRIEFING, "daily_briefing"),
        ("What preferences have I saved?", IntentType.PREFERENCE_MANAGE, "preference_manage"),
        ("Draft an email to my advisor about thesis.", IntentType.EMAIL_DRAFT, "email_draft"),
        ("Send an email to bob@example.com", IntentType.EMAIL_DRAFT, "email_send"),
    ],
)
def test_phase10_multilingual_nlu_and_planner(
    tmp_path: Path, utterance: str, expected_intent: IntentType, expected_tool: str
):
    async def _run():
        db, _bus, ltm, _sm, prod = await _setup_prod(tmp_path)
        try:
            reg = build_default_tool_registry(
                PermissionManager(), long_term_memory=ltm, productivity_manager=prod
            )
            recognizer = IntentRecognizer(SimpleNamespace(is_configured=False))  # type: ignore[arg-type]
            planner = ActionPlanner(reg)
            intent = await recognizer.recognize(utterance)
            assert intent.intent == expected_intent
            plan = planner.build_plan(intent)
            assert plan.mode == "action"
            assert plan.actions[0].tool_name == expected_tool
        finally:
            await db.dispose()

    asyncio.run(_run())


def test_security_confirmation_enforced_and_routes_end_to_end(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / "phase10_api.db"),
        groq_api_key="",
        env="test",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Create task via REST
        r_create = client.post(
            "/api/productivity/tasks",
            json={"title": "Review PR", "priority": "high", "due_text": "tomorrow"},
        )
        assert r_create.status_code == 200
        task_id = r_create.json()["data"]["task"]["id"]

        # 2. Delete without confirmation MUST return 403 PermissionDeniedError
        r_deny = client.delete(f"/api/productivity/tasks/{task_id}?user_confirmed=false")
        assert r_deny.status_code == 403

        # 3. Delete with confirmation succeeds cleanly
        r_ok = client.delete(f"/api/productivity/tasks/{task_id}?user_confirmed=true")
        assert r_ok.status_code == 200 and r_ok.json()["data"]["deleted"] is True

        # 4. Schedule deferral blocked without confirmation
        r_def_deny = client.post(
            "/api/productivity/plan/defer-low-priority",
            json={"user_confirmed": False},
        )
        assert r_def_deny.status_code == 403

        # 5. Overview & Briefing return clean SQLite state
        r_ov = client.get("/api/productivity/overview")
        assert r_ov.status_code == 200
        assert r_ov.json()["summary"]["pending_tasks_count"] == 0

        r_br = client.get("/api/productivity/briefing")
        assert r_br.status_code == 200 and "no pending tasks" in r_br.json()["summary"].lower()

        # 6. Unknown/arbitrary execution blocked
        with pytest.raises(PermissionDeniedError):
            asyncio.run(
                client.app.state.container.tool_registry.execute(
                    "exec_shell", {"command": "rm -rf /"}
                )
            )


def test_time_parser_hinglish_and_hindi_support():
    fixed = dt.datetime(2026, 12, 16, 4, 0, tzinfo=dt.UTC)
    parsed = parse_natural_schedule(
        "Kal subah 8 baje mujhe college ke liye remind karna.",
        now_fn=lambda: fixed,
        require_time_for_reminder=True,
    )
    assert not parsed.ambiguous
    assert parsed.due_time == "08:00"
    assert parsed.due_at_utc is not None


def test_conversation_engine_end_to_end_productivity_and_confirmation_flows(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / "phase10_e2e_conv.db"),
        groq_api_key="",
        env="test",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        eng = client.app.state.container.conversation_engine
        prod = client.app.state.container.productivity

        # Isolated DB must start completely empty (populate_by_name=True enforced)
        assert asyncio.run(prod.tasks.list_tasks()) == []

        # English, Hindi & Hinglish tasks
        r1 = asyncio.run(eng.process_user_message("Add a task to study machine learning tomorrow."))
        assert r1.executed_tool_name == "task_manage" and r1.action_status == "executed"

        r_lst = asyncio.run(eng.process_user_message("Show my pending tasks."))
        assert r_lst.executed_tool_name == "task_manage"
        assert "machine learning" in r_lst.assistant_message["content"]

        r_comp = asyncio.run(eng.process_user_message("Mark study machine learning as completed."))
        assert r_comp.executed_tool_name == "task_manage" and r_comp.action_status == "executed"

        r_hi = asyncio.run(eng.process_user_message("आज के सारे काम बताओ।"))
        assert r_hi.executed_tool_name == "task_manage" and r_hi.action_status == "executed"

        r_hg = asyncio.run(eng.process_user_message("Kal mujhe homework complete karna hai."))
        assert r_hg.executed_tool_name == "task_manage" and r_hg.action_status == "executed"

        r_hg_c = asyncio.run(eng.process_user_message("Mera homework completed mark kar do."))
        assert r_hg_c.executed_tool_name == "task_manage" and r_hg_c.action_status == "executed"

        # Reminder create & reschedule via ConversationEngine
        r_rem = asyncio.run(eng.process_user_message("Remind me after 30 minutes to drink water."))
        assert r_rem.executed_tool_name == "reminder_manage" and r_rem.action_status == "executed"

        r_resch = asyncio.run(
            eng.process_user_message("Reschedule my drink water reminder to tomorrow at 10 AM.")
        )
        assert r_resch.executed_tool_name == "reminder_manage"
        assert r_resch.action_status == "executed"

        r_rem_hi = asyncio.run(
            eng.process_user_message("मुझे कल असाइनमेंट पूरा करना याद दिलाना।")
        )
        assert r_rem_hi.executed_tool_name == "reminder_manage"
        assert r_rem_hi.action_status == "executed"

        # Notes create & retrieval
        r_note = asyncio.run(eng.process_user_message("Create a note about my project."))
        assert r_note.executed_tool_name == "note_manage" and r_note.action_status == "executed"
        r_note_q = asyncio.run(eng.process_user_message("Find my notes about project."))
        assert r_note_q.executed_tool_name == "note_manage" and r_note_q.action_status == "executed"

        # Calendar, Focus & Briefing
        r_cal = asyncio.run(
            eng.process_user_message("Schedule a project meeting tomorrow at 3 PM.")
        )
        assert r_cal.executed_tool_name == "calendar_manage"
        assert r_cal.action_status == "executed"

        r_foc = asyncio.run(eng.process_user_message("Start a 25-minute focus session."))
        assert r_foc.executed_tool_name == "focus_manage" and r_foc.action_status == "executed"

        r_br = asyncio.run(eng.process_user_message("Good morning, Jarvis."))
        assert r_br.executed_tool_name == "daily_briefing" and r_br.action_status == "executed"

        # Low-priority deferral proposal -> explicit "Yes" executes schedule_apply
        asyncio.run(prod.tasks.create_task(title="Low prio cleanup", priority="low"))
        r_def = asyncio.run(
            eng.process_user_message("Move my low-priority tasks to the weekend.")
        )
        assert r_def.executed_tool_name == "daily_plan" and r_def.action_status == "executed"
        r_yes = asyncio.run(eng.process_user_message("Yes"))
        assert r_yes.executed_tool_name == "schedule_apply" and r_yes.action_status == "executed"

        # Category B task delete asks confirmation first, deletes on "Yes"
        r_del_ask = asyncio.run(eng.process_user_message("Delete task Low prio cleanup"))
        assert r_del_ask.action_status == "permission_denied"
        r_del_ok = asyncio.run(eng.process_user_message("Yes"))
        assert r_del_ok.executed_tool_name == "task_delete" and r_del_ok.action_status == "executed"


def test_phase10_2_subtask4_multilingual_commands_and_ambiguous_clarification(tmp_path: Path):
    """Verify all Subtask 4 EN/HI/Hinglish utterances + safe ambiguous clarification via Engine."""
    settings = Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / "phase10_2_voice.db"),
        groq_api_key="",
        env="test",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        eng = client.app.state.container.conversation_engine
        prod = client.app.state.container.productivity

        # Tasks (EN + Hinglish)
        r1 = asyncio.run(eng.process_user_message("Add a task to complete my project."))
        assert r1.executed_tool_name == "task_manage" and r1.action_status == "executed"
        r2 = asyncio.run(eng.process_user_message("Show my pending tasks."))
        assert r2.executed_tool_name == "task_manage"
        assert "complete my project" in r2.assistant_message["content"].lower()
        r3 = asyncio.run(eng.process_user_message("Mera pending task dikhao."))
        assert r3.executed_tool_name == "task_manage"
        r4 = asyncio.run(eng.process_user_message("Kal ke liye ek task add karo."))
        assert r4.executed_tool_name == "task_manage" and r4.action_status == "executed"

        # Ambiguous task completion when 2 pending tasks exist must clarify, not guess
        r_amb_t = asyncio.run(eng.process_user_message("Mark my task as completed."))
        assert "which task" in r_amb_t.assistant_message["content"].lower()

        r5 = asyncio.run(eng.process_user_message("Mark my project task as completed."))
        assert r5.executed_tool_name == "task_manage" and r5.action_status == "executed"
        assert "marked task" in r5.assistant_message["content"].lower()

        # Reminders (EN + HI + Hinglish)
        r_rem1 = asyncio.run(eng.process_user_message("Remind me to study at 8 PM."))
        assert r_rem1.executed_tool_name == "reminder_manage" and r_rem1.action_status == "executed"
        r_rem2 = asyncio.run(eng.process_user_message("Reschedule my reminder to tomorrow."))
        assert r_rem2.executed_tool_name == "reminder_manage" and r_rem2.action_status == "executed"
        r_rem3 = asyncio.run(
            eng.process_user_message("Mera reminder kal ke liye reschedule karo.")
        )
        assert r_rem3.executed_tool_name == "reminder_manage" and r_rem3.action_status == "executed"
        r_rem4 = asyncio.run(eng.process_user_message("Remind me after 30 minutes."))
        assert r_rem4.executed_tool_name == "reminder_manage" and r_rem4.action_status == "executed"
        r_rem5 = asyncio.run(eng.process_user_message("Mujhe shaam 7 baje yaad dilana."))
        assert r_rem5.executed_tool_name == "reminder_manage" and r_rem5.action_status == "executed"

        # Ambiguous dismiss when multiple active reminders exist must clarify
        res_dis = asyncio.run(
            client.app.state.container.tool_registry.execute(
                "reminder_manage", {"action": "dismiss"}
            )
        )
        assert res_dis.success is False and res_dis.data.get("clarification_required") is True

        # Notes (EN + Hinglish search)
        r_n1 = asyncio.run(eng.process_user_message("Create a note about my JARVIS project."))
        assert r_n1.executed_tool_name == "note_manage" and r_n1.action_status == "executed"
        r_n2 = asyncio.run(eng.process_user_message("Search my notes for JARVIS."))
        assert r_n2.executed_tool_name == "note_manage"
        assert "jarvis" in r_n2.assistant_message["content"].lower()
        r_n3 = asyncio.run(eng.process_user_message("Mere notes mein project search karo."))
        assert r_n3.executed_tool_name == "note_manage"
        assert "project" in r_n3.assistant_message["content"].lower()

        # Calendar (EN + Hinglish tomorrow & week queries)
        asyncio.run(
            prod.calendar.create_event(title="Demo Sync", when_text="tomorrow at 3 PM")
        )
        r_c1 = asyncio.run(eng.process_user_message("What is scheduled for tomorrow?"))
        assert r_c1.executed_tool_name == "calendar_manage"
        assert "Demo Sync" in r_c1.assistant_message["content"]
        r_c2 = asyncio.run(eng.process_user_message("Show my events this week."))
        assert r_c2.executed_tool_name == "calendar_manage"
        r_c3 = asyncio.run(eng.process_user_message("Kal mere kya events hain?"))
        assert r_c3.executed_tool_name == "calendar_manage"
        assert "Demo Sync" in r_c3.assistant_message["content"]

        # Focus (session, 5-minute break, statistics)
        r_f1 = asyncio.run(eng.process_user_message("Start a 25-minute focus session."))
        assert r_f1.executed_tool_name == "focus_manage" and r_f1.action_status == "executed"
        r_f2 = asyncio.run(eng.process_user_message("Start a 5-minute break."))
        assert r_f2.executed_tool_name == "focus_manage" and r_f2.action_status == "executed"
        r_f3 = asyncio.run(eng.process_user_message("Show my focus statistics."))
        assert r_f3.executed_tool_name == "focus_manage" and r_f3.action_status == "executed"


def test_phase10_2_snoozed_recurring_reminder_and_notification_redaction(tmp_path: Path):
    """Snoozing a daily recurring reminder must preserve future occurrences & redact secrets."""

    async def _run():
        clock = _MutableClock(dt.datetime(2026, 12, 16, 2, 25, tzinfo=dt.UTC))
        db, _bus, _ltm, _sm, prod = await _setup_prod(tmp_path, clock)
        try:
            rem = await prod.reminders.create_reminder(
                title="Daily vitamin",
                message="Take vitamin with password=supersecret",
                remind_at_utc=to_iso_utc(dt.datetime(2026, 12, 16, 2, 30, tzinfo=dt.UTC)),
                recurrence="daily",
                recurrence_rule="daily",
            )
            clock.advance(minutes=6)
            trig1 = await prod.reminders.process_due_reminders()
            assert len(trig1) == 1
            assert trig1[0]["notification"]["body"].endswith("[REDACTED]")
            assert trig1[0]["reminder"]["status"] == "scheduled"

            # Snooze for 15 minutes right after firing
            await prod.reminders.snooze_reminder(rem["id"], minutes=15)
            clock.advance(minutes=16)
            trig2 = await prod.reminders.process_due_reminders()
            assert len(trig2) == 1
            # Future daily occurrence MUST remain scheduled (not terminated as 'triggered')
            after = await prod.reminders.get_reminder(rem["id"])
            assert after is not None and after["status"] == "scheduled"
        finally:
            await db.dispose()

    asyncio.run(_run())
