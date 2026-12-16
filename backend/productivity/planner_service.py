"""Intelligent daily/weekly planner with conflict checks and non-destructive proposals."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

from productivity.calendar_service import CalendarManager
from productivity.preferences import PersonalContextService
from productivity.reminders import ReminderEngine
from productivity.tasks import PRIORITY_ORDER, TaskManager
from productivity.time_parser import from_iso_utc, local_now, utc_now


class DailyPlannerService:
    """Builds prioritized time-blocked schedules without mutating commitments silently."""

    def __init__(
        self,
        *,
        tasks: TaskManager,
        reminders: ReminderEngine,
        calendar: CalendarManager,
        preferences: PersonalContextService,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._tasks = tasks
        self._reminders = reminders
        self._calendar = calendar
        self._prefs = preferences
        self._now_fn = now_fn or utc_now

    async def build_daily_plan(
        self,
        *,
        target_date: str | None = None,
        available_minutes: int | None = None,
    ) -> dict[str, Any]:
        loc = local_now(self._now_fn())
        plan_date = dt.date.fromisoformat(target_date) if target_date else loc.date()
        date_str = plan_date.isoformat()

        prefs = await self._prefs.get_all_preferences()
        work_start = int(prefs.get("work_start_hour", 9))
        work_end = max(work_start + 1, int(prefs.get("work_end_hour", 18)))
        break_mins = int(prefs.get("short_break_minutes", 5))
        focus_mins = int(prefs.get("pomodoro_minutes", 25))

        events = await self._calendar.list_events(view="day", reference_date=date_str)
        reminders = await self._reminders.list_reminders(include_inactive=False, limit=100)
        pending_tasks = await self._tasks.list_tasks(view="pending", limit=100)
        overdue_tasks = await self._tasks.list_tasks(view="overdue", limit=50)

        day_reminders = [
            r
            for r in reminders
            if from_iso_utc(r["remind_at_utc"]).astimezone().date() == plan_date
        ]

        # Build occupied windows cleanly from actual calendar commitments only
        occupied: list[tuple[dt.datetime, dt.datetime, str]] = []
        for ev in events:
            s = from_iso_utc(ev["start_at_utc"]).astimezone(loc.tzinfo)
            e = from_iso_utc(ev["end_at_utc"]).astimezone(loc.tzinfo)
            occupied.append((s, e, ev["title"]))

        day_start = dt.datetime(
            plan_date.year, plan_date.month, plan_date.day, work_start, 0, tzinfo=loc.tzinfo
        )
        day_end = dt.datetime(
            plan_date.year, plan_date.month, plan_date.day, work_end, 0, tzinfo=loc.tzinfo
        )
        if plan_date == loc.date() and loc > day_start:
            # Start from next 15-minute boundary
            minute_up = ((loc.minute // 15) + 1) * 15
            day_start = loc.replace(minute=0, second=0, microsecond=0) + dt.timedelta(
                minutes=minute_up
            )
            if day_start >= day_end:
                day_end = day_start + dt.timedelta(hours=2)

        if available_minutes is not None:
            day_end = min(day_end, day_start + dt.timedelta(minutes=max(25, available_minutes)))

        # Sort tasks strictly by urgency + due date
        sorted_tasks = sorted(
            pending_tasks,
            key=lambda t: (
                -PRIORITY_ORDER.get(t["priority"], 2),
                t.get("due_at_utc") or "9999-12-31",
            ),
        )

        # Allocate non-overlapping blocks around existing calendar commitments
        blocks: list[dict[str, Any]] = [
            {
                "type": "event",
                "title": title,
                "start_local": s.strftime("%H:%M"),
                "end_local": e.strftime("%H:%M"),
                "fixed": True,
            }
            for s, e, title in occupied
        ]

        cursor = day_start
        scheduled_task_ids: set[str] = set()
        for task in sorted_tasks:
            block_mins = (
                focus_mins if task["priority"] in {"low", "medium"} else min(50, focus_mins * 2)
            )
            block_len = dt.timedelta(minutes=block_mins)
            placed = False
            while cursor + block_len <= day_end:
                cand_end = cursor + block_len
                clash = next(
                    (
                        (os_t, oe_t)
                        for os_t, oe_t, _ in occupied
                        if cursor < oe_t and cand_end > os_t
                    ),
                    None,
                )
                if clash is not None:
                    cursor = clash[1] + dt.timedelta(minutes=break_mins)
                    continue
                blocks.append(
                    {
                        "type": "task",
                        "task_id": task["id"],
                        "title": task["title"],
                        "priority": task["priority"],
                        "start_local": cursor.strftime("%H:%M"),
                        "end_local": cand_end.strftime("%H:%M"),
                        "fixed": False,
                    }
                )
                scheduled_task_ids.add(task["id"])
                cursor = cand_end + dt.timedelta(minutes=break_mins)
                placed = True
                break
            if not placed:
                continue

        blocks.sort(key=lambda b: b["start_local"])
        unscheduled = [t for t in sorted_tasks if t["id"] not in scheduled_task_ids]
        top_focus = sorted_tasks[:3]

        return {
            "date": date_str,
            "working_hours": f"{work_start:02d}:00–{work_end:02d}:00",
            "blocks": blocks,
            "top_priorities": top_focus,
            "overdue_count": len(overdue_tasks),
            "reminders_today": day_reminders,
            "unscheduled_tasks": unscheduled,
            "modified_database": False,
        }

    async def evening_summary(self) -> dict[str, Any]:
        """Summarize today's completed vs still-pending work truthfully."""
        loc = local_now(self._now_fn())
        today_str = loc.date().isoformat()
        completed_all = await self._tasks.list_tasks(view="completed", limit=100)
        completed_today = [
            t
            for t in completed_all
            if t.get("completed_at")
            and from_iso_utc(t["completed_at"]).astimezone().date().isoformat() == today_str
        ]
        pending_today = await self._tasks.list_tasks(view="today", limit=100)
        overdue = await self._tasks.list_tasks(view="overdue", limit=100)
        return {
            "date": today_str,
            "completed_today": completed_today,
            "remaining_today": pending_today,
            "overdue_tasks": overdue,
            "summary": (
                f"Today you completed {len(completed_today)} task(s), with "
                f"{len(pending_today)} due today remaining and {len(overdue)} overdue."
            ),
        }

    async def propose_weekend_deferral(self) -> dict[str, Any]:
        """Propose moving low-priority tasks to Saturday without applying changes silently."""
        loc = local_now(self._now_fn())
        days_to_sat = (5 - loc.weekday()) % 7
        if days_to_sat == 0:
            days_to_sat = 7
        target_sat = (loc.date() + dt.timedelta(days=days_to_sat)).isoformat()
        pending = await self._tasks.list_tasks(view="pending", priority="low", limit=50)
        return {
            "target_date": target_sat,
            "tasks": pending,
            "confirmation_required": bool(pending),
            "applied": False,
            "message": (
                f"Found {len(pending)} low-priority pending task(s) to move to {target_sat}."
                if pending
                else "No low-priority pending tasks need rescheduling."
            ),
        }

    async def apply_weekend_deferral(
        self, *, user_confirmed: bool = False
    ) -> dict[str, Any]:
        if not user_confirmed:
            raise PermissionError("Confirmation required before bulk rescheduling tasks.")
        proposal = await self.propose_weekend_deferral()
        updated_ids: list[str] = []
        for task in proposal["tasks"]:
            await self._tasks.update_task(task["id"], due_date=proposal["target_date"])
            updated_ids.append(task["id"])
        return {
            "target_date": proposal["target_date"],
            "updated_count": len(updated_ids),
            "task_ids": updated_ids,
            "applied": True,
        }
