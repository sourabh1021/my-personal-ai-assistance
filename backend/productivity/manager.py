"""Unified Phase 10 productivity facade wired into AppContainer & ToolRegistry."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from core.events import EventBus
from memory.database import Database
from memory.long_term_memory import LongTermMemory
from productivity.briefing import DailyBriefingService
from productivity.calendar_service import CalendarManager
from productivity.email_assistant import EmailAssistantService
from productivity.focus import FocusModeService
from productivity.notes import NotesManager
from productivity.notifications import NotificationService
from productivity.planner_service import DailyPlannerService
from productivity.preferences import PersonalContextService
from productivity.reminders import ReminderEngine
from productivity.tasks import TaskManager
from productivity.time_parser import utc_now


class ProductivityManager:
    """Composes tasks, reminders, notes, calendar, planner, focus, notifications, and drafts."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        long_term_memory: LongTermMemory | None = None,
        state_machine: Any | None = None,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        clock = now_fn or utc_now
        self.notifications = NotificationService(
            database=database,
            event_bus=event_bus,
            state_machine=state_machine,
        )
        self.tasks = TaskManager(database=database, event_bus=event_bus, now_fn=clock)
        self.reminders = ReminderEngine(
            database=database,
            event_bus=event_bus,
            notifications=self.notifications,
            now_fn=clock,
        )
        self.notes = NotesManager(
            database=database,
            event_bus=event_bus,
            long_term_memory=long_term_memory,
        )
        self.calendar = CalendarManager(
            database=database,
            event_bus=event_bus,
            reminders=self.reminders,
            now_fn=clock,
        )
        self.preferences = PersonalContextService(
            database=database,
            event_bus=event_bus,
            long_term_memory=long_term_memory,
        )
        self.planner = DailyPlannerService(
            tasks=self.tasks,
            reminders=self.reminders,
            calendar=self.calendar,
            preferences=self.preferences,
            now_fn=clock,
        )
        self.focus = FocusModeService(
            database=database,
            event_bus=event_bus,
            notifications=self.notifications,
            now_fn=clock,
        )
        self.email = EmailAssistantService(database=database, event_bus=event_bus)
        self.briefing = DailyBriefingService(
            tasks=self.tasks,
            reminders=self.reminders,
            calendar=self.calendar,
            focus=self.focus,
            notifications=self.notifications,
            now_fn=clock,
        )

    async def start(self) -> None:
        """Start background schedulers (recovering missed reminders & focus sessions)."""
        await self.reminders.start()
        await self.focus.start()
        await self.briefing.maybe_deliver_auto_briefing()

    async def stop(self) -> None:
        """Stop background schedulers gracefully on backend shutdown."""
        await self.focus.stop()
        await self.reminders.stop()

    async def overview(self) -> dict[str, Any]:
        """Collect live database-backed productivity snapshot for the UI."""
        all_tasks = await self.tasks.list_tasks(view="all", limit=100)
        today_tasks = await self.tasks.list_tasks(view="today", limit=50)
        overdue_tasks = await self.tasks.list_tasks(view="overdue", limit=50)
        reminders = await self.reminders.list_reminders(include_inactive=False, limit=50)
        notes = await self.notes.list_notes(limit=50)
        events_week = await self.calendar.list_events(view="week", limit=50)
        events_today = await self.calendar.list_events(view="day", limit=25)
        active_focus = await self.focus.get_active_session()
        focus_history = await self.focus.list_sessions(limit=15)
        focus_stats = await self.focus.stats(days=7)
        unread_notifs = await self.notifications.list_notifications(unread_only=True, limit=25)
        notif_prefs = await self.notifications.get_preferences()
        prod_prefs = await self.preferences.get_all_preferences()
        drafts = await self.email.list_drafts(limit=25)

        pending_cnt = sum(1 for t in all_tasks if t["status"] in {"pending", "in_progress"})
        completed_cnt = sum(1 for t in all_tasks if t["status"] == "completed")

        return {
            "summary": {
                "today_tasks_count": len(today_tasks),
                "pending_tasks_count": pending_cnt,
                "completed_tasks_count": completed_cnt,
                "overdue_tasks_count": len(overdue_tasks),
                "upcoming_reminders_count": len(reminders),
                "today_events_count": len(events_today),
                "notes_count": len(notes),
                "unread_notifications_count": len(unread_notifs),
            },
            "tasks": all_tasks,
            "today_tasks": today_tasks,
            "overdue_tasks": overdue_tasks,
            "reminders": reminders,
            "notes": notes,
            "calendar_today": events_today,
            "calendar_week": events_week,
            "calendar_sync": self.calendar.external_sync_status(),
            "focus": {
                "active_session": active_focus,
                "history": focus_history,
                "stats": focus_stats,
            },
            "notifications": unread_notifs,
            "notification_preferences": notif_prefs,
            "productivity_preferences": prod_prefs,
            "email": {
                "integration": self.email.integration_status(),
                "drafts": drafts,
            },
        }
