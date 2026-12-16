"""Intelligent daily briefing generator strictly backed by persisted records."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from productivity.calendar_service import CalendarManager
from productivity.focus import FocusModeService
from productivity.notifications import NotificationService
from productivity.reminders import ReminderEngine
from productivity.tasks import PRIORITY_ORDER, TaskManager
from productivity.time_parser import from_iso_utc, local_now, utc_now


class DailyBriefingService:
    """Summarizes today's real schedule, tasks, deadlines, reminders, and focus progress."""

    def __init__(
        self,
        *,
        tasks: TaskManager,
        reminders: ReminderEngine,
        calendar: CalendarManager,
        focus: FocusModeService,
        notifications: NotificationService,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._tasks = tasks
        self._reminders = reminders
        self._calendar = calendar
        self._focus = focus
        self._notifications = notifications
        self._now_fn = now_fn or utc_now

    async def generate_briefing(self, *, greeting: str = "") -> dict[str, Any]:
        loc = local_now(self._now_fn())
        today = loc.date()
        date_str = today.isoformat()
        friendly_date = loc.strftime("%A, %d %B %Y")

        pending_all = await self._tasks.list_tasks(view="pending", limit=100)
        today_tasks = await self._tasks.list_tasks(view="today", limit=50)
        overdue_tasks = await self._tasks.list_tasks(view="overdue", limit=50)
        reminders_all = await self._reminders.list_reminders(include_inactive=False, limit=100)
        today_reminders = [
            r
            for r in reminders_all
            if from_iso_utc(r["remind_at_utc"]).astimezone().date() == today
        ]
        today_events = await self._calendar.list_events(view="day", reference_date=date_str)
        focus_stats = await self._focus.stats(days=7)

        ranked = sorted(
            pending_all,
            key=lambda t: (-PRIORITY_ORDER.get(t["priority"], 2), t.get("due_at_utc") or "9999"),
        )
        top_task = ranked[0] if ranked else None

        default_greet = (
            "Good morning. "
            if loc.hour < 12
            else ("Good afternoon. " if loc.hour < 17 else "Good evening. ")
        )
        prefix = f"{greeting} " if greeting else default_greet
        parts: list[str] = [f"{prefix}Today is {friendly_date}."]
        if today_tasks or pending_all:
            parts.append(
                f"You have {len(today_tasks)} task(s) due today and "
                f"{len(pending_all)} total pending."
            )
        else:
            parts.append("You currently have no pending tasks scheduled.")
        if overdue_tasks:
            parts.append(f"{len(overdue_tasks)} task(s) are overdue.")
        if today_reminders:
            parts.append(f"{len(today_reminders)} reminder(s) set for today.")
        if today_events:
            ev_names = ", ".join(ev["title"] for ev in today_events[:2])
            parts.append(f"Calendar events today: {ev_names}.")
        if top_task is not None:
            parts.append(
                f"Highest-priority task: {top_task['title']} ({top_task['priority']})."
            )

        summary = " ".join(parts)
        return {
            "date": date_str,
            "friendly_date": friendly_date,
            "today_tasks": today_tasks,
            "pending_count": len(pending_all),
            "overdue_tasks": overdue_tasks,
            "today_reminders": today_reminders,
            "today_events": today_events,
            "top_priority": top_task,
            "focus_stats": focus_stats,
            "summary": summary,
        }

    async def maybe_deliver_auto_briefing(self) -> dict[str, Any] | None:
        """Send automatic morning briefing at most once per day if user explicitly enabled it."""
        prefs = await self._notifications.get_preferences()
        if not prefs.get("auto_morning_briefing", False):
            return None
        loc = local_now(self._now_fn())
        if loc.hour < 5 or loc.hour > 12:
            return None
        briefing = await self.generate_briefing(greeting="Good morning.")
        notif = await self._notifications.notify(
            source_type="daily_briefing",
            source_id=briefing["date"],
            title=f"Daily Briefing ({briefing['friendly_date']})",
            body=briefing["summary"],
            dedupe_key=f"briefing:{briefing['date']}",
        )
        return {"briefing": briefing, "notification": notif}
