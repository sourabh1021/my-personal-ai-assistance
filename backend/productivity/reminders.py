"""Persistent reminder scheduling engine with restart recovery, recurrence, and dedup."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
import uuid
from collections.abc import Callable
from typing import Any

from core.events import EventBus
from memory.database import Database
from productivity.notifications import NotificationService
from productivity.time_parser import (
    advance_recurrence,
    from_iso_utc,
    parse_natural_schedule,
    to_iso_utc,
    utc_now,
)

logger = logging.getLogger("jarvis.productivity.reminders")

VALID_RECURRENCES = frozenset({"none", "daily", "weekly", "monthly", "custom"})


class ReminderEngine:
    """Persistent reminder scheduler surviving backend/app restarts without duplicate triggers."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        notifications: NotificationService,
        now_fn: Callable[[], dt.datetime] | None = None,
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self._db = database
        self._bus = event_bus
        self._notifications = notifications
        self._now_fn = now_fn or utc_now
        self._poll_interval = poll_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._tick_lock = asyncio.Lock()

    async def start(self) -> None:
        """Start background polling loop and recover any reminders missed while offline."""
        await self.process_due_reminders()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="jarvis-reminder-engine")

    async def stop(self) -> None:
        """Stop background polling loop gracefully."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._poll_interval)
                await self.process_due_reminders()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reminder engine loop error: %s", exc)

    async def create_reminder(
        self,
        *,
        title: str,
        message: str = "",
        when_text: str = "",
        remind_at_utc: str | None = None,
        recurrence: str = "none",
        recurrence_rule: str = "",
        task_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Reminder title cannot be empty.")

        rec = recurrence.strip().lower()
        if rec not in VALID_RECURRENCES:
            raise ValueError(f"Invalid recurrence '{recurrence}'.")

        tz_name = "local"
        resolved_iso = remind_at_utc
        if resolved_iso is None:
            parsed = parse_natural_schedule(
                when_text or clean_title,
                now_fn=self._now_fn,
                require_time_for_reminder=True,
            )
            if parsed.ambiguous or parsed.due_at_utc is None:
                return {
                    "ambiguous": True,
                    "clarification": parsed.clarification
                    or "What date or time should I set that reminder for?",
                }
            resolved_iso = to_iso_utc(parsed.due_at_utc)
            tz_name = parsed.timezone_name
            if rec == "none" and parsed.recurrence != "none":
                rec = parsed.recurrence
                recurrence_rule = parsed.recurrence_rule

        rem_id = str(uuid.uuid4())
        now_iso = to_iso_utc(self._now_fn())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO reminders (
                    id, title, message, task_id, event_id, remind_at_utc, timezone_name,
                    recurrence, recurrence_rule, status, snoozed_until_utc,
                    last_triggered_at, trigger_count, dedupe_key, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'scheduled', NULL, NULL, 0, ?, ?, ?);
                """,
                (
                    rem_id,
                    clean_title,
                    message.strip(),
                    task_id,
                    event_id,
                    resolved_iso,
                    tz_name,
                    rec,
                    recurrence_rule.strip(),
                    f"rem:{rem_id}:{resolved_iso}",
                    now_iso,
                    now_iso,
                ),
            )
            await conn.commit()

        item = await self.get_reminder(rem_id)
        assert item is not None
        await self._bus.publish(
            "productivity.reminder_updated", {"action": "created", "reminder": item}
        )
        return item

    async def get_reminder(self, reminder_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM reminders WHERE id = ?;", (reminder_id,))
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    async def list_reminders(
        self, *, include_inactive: bool = False, limit: int = 100
    ) -> list[dict[str, Any]]:
        clause = (
            ""
            if include_inactive
            else "WHERE status IN ('scheduled', 'snoozed', 'triggered')"
        )
        sql = f"SELECT * FROM reminders {clause} ORDER BY remind_at_utc ASC LIMIT ?;"
        async with self._db.connection() as conn:
            rows = await (await conn.execute(sql, (limit,))).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def snooze_reminder(
        self, reminder_id: str, *, minutes: int = 15
    ) -> dict[str, Any] | None:
        existing = await self.get_reminder(reminder_id)
        if existing is None:
            return None
        mins = max(1, min(1440, int(minutes)))
        now_u = self._now_fn()
        snooze_target = to_iso_utc(now_u + dt.timedelta(minutes=mins))
        now_iso = to_iso_utc(now_u)
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE reminders
                SET status = 'snoozed', snoozed_until_utc = ?, updated_at = ?
                WHERE id = ?;
                """,
                (snooze_target, now_iso, reminder_id),
            )
            await conn.commit()
        updated = await self.get_reminder(reminder_id)
        assert updated is not None
        await self._bus.publish(
            "productivity.reminder_updated", {"action": "snoozed", "reminder": updated}
        )
        return updated

    async def reschedule_reminder(
        self, reminder_id: str, *, when_text: str = "", remind_at_utc: str | None = None
    ) -> dict[str, Any] | None:
        existing = await self.get_reminder(reminder_id)
        if existing is None:
            return None
        target_iso = remind_at_utc
        if target_iso is None:
            parsed = parse_natural_schedule(
                when_text, now_fn=self._now_fn, require_time_for_reminder=True
            )
            if parsed.ambiguous or parsed.due_at_utc is None:
                return {
                    "ambiguous": True,
                    "clarification": parsed.clarification
                    or "What new date or time should I reschedule this reminder to?",
                }
            target_iso = to_iso_utc(parsed.due_at_utc)
        now_iso = to_iso_utc(self._now_fn())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE reminders
                SET status = 'scheduled', remind_at_utc = ?, snoozed_until_utc = NULL,
                    dedupe_key = ?, updated_at = ?
                WHERE id = ?;
                """,
                (target_iso, f"rem:{reminder_id}:{target_iso}", now_iso, reminder_id),
            )
            await conn.commit()
        updated = await self.get_reminder(reminder_id)
        assert updated is not None
        await self._bus.publish(
            "productivity.reminder_updated", {"action": "rescheduled", "reminder": updated}
        )
        return updated

    async def set_status(self, reminder_id: str, status: str) -> dict[str, Any] | None:
        if status not in {"dismissed", "completed", "cancelled"}:
            raise ValueError(f"Unsupported reminder status '{status}'.")
        now_iso = to_iso_utc(self._now_fn())
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "UPDATE reminders SET status = ?, updated_at = ? WHERE id = ?;",
                (status, now_iso, reminder_id),
            )
            if cur.rowcount == 0:
                return None
            await conn.commit()
        updated = await self.get_reminder(reminder_id)
        if updated:
            await self._bus.publish(
                "productivity.reminder_updated", {"action": status, "reminder": updated}
            )
        return updated

    async def delete_reminder(self, reminder_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM reminders WHERE id = ?;", (reminder_id,))
            await conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            await self._bus.publish(
                "productivity.reminder_updated",
                {"action": "deleted", "reminder_id": reminder_id},
            )
        return deleted

    async def process_due_reminders(self) -> list[dict[str, Any]]:
        """Trigger due, snoozed, and missed reminders once without duplicates."""
        async with self._tick_lock:
            now_u = self._now_fn()
            now_iso = to_iso_utc(now_u)
            triggered_items: list[dict[str, Any]] = []

            async with self._db.connection() as conn:
                rows = await (
                    await conn.execute(
                        """
                        SELECT * FROM reminders
                        WHERE (status = 'scheduled' AND remind_at_utc <= ?)
                           OR (status = 'snoozed' AND snoozed_until_utc IS NOT NULL
                               AND snoozed_until_utc <= ?)
                        ORDER BY remind_at_utc ASC;
                        """,
                        (now_iso, now_iso),
                    )
                ).fetchall()

            for row in rows:
                rem = self._row_to_dict(row)
                rem_id = rem["id"]
                fire_slot = (
                    rem["snoozed_until_utc"]
                    if rem["status"] == "snoozed" and rem["snoozed_until_utc"]
                    else rem["remind_at_utc"]
                )
                due_dt = from_iso_utc(str(fire_slot))
                missed = (now_u - due_dt) > dt.timedelta(minutes=1)
                dedupe_key = f"rem:{rem_id}:{fire_slot}"

                title = f"Reminder: {rem['title']}"
                body = rem["message"] or rem["title"]
                if missed:
                    body = f"[Missed while offline] {body}"

                notif = await self._notifications.notify(
                    source_type="reminder",
                    source_id=rem_id,
                    title=title,
                    body=body,
                    dedupe_key=dedupe_key,
                    now_utc=now_iso,
                )

                rec = rem["recurrence"]
                next_dt: dt.datetime | None = None
                if rec != "none":
                    if rem["status"] == "snoozed":
                        # Resume the upcoming recurring slot instead of terminating recurrence
                        next_dt = from_iso_utc(str(rem["remind_at_utc"]))
                    else:
                        next_dt = advance_recurrence(due_dt, rec, rem["recurrence_rule"])
                # Fast-forward missed recurring occurrences cleanly past now_u
                while next_dt is not None and next_dt <= now_u:
                    nxt = advance_recurrence(next_dt, rec, rem["recurrence_rule"])
                    if nxt is None or nxt <= next_dt:
                        break
                    next_dt = nxt

                async with self._db.connection() as conn:
                    if next_dt is not None:
                        next_iso = to_iso_utc(next_dt)
                        await conn.execute(
                            """
                            UPDATE reminders
                            SET status = 'scheduled', remind_at_utc = ?, snoozed_until_utc = NULL,
                                last_triggered_at = ?, trigger_count = trigger_count + 1,
                                dedupe_key = ?, updated_at = ?
                            WHERE id = ?;
                            """,
                            (
                                next_iso,
                                now_iso,
                                f"rem:{rem_id}:{next_iso}",
                                now_iso,
                                rem_id,
                            ),
                        )
                    else:
                        await conn.execute(
                            """
                            UPDATE reminders
                            SET status = 'triggered', snoozed_until_utc = NULL,
                                last_triggered_at = ?, trigger_count = trigger_count + 1,
                                updated_at = ?
                            WHERE id = ?;
                            """,
                            (now_iso, now_iso, rem_id),
                        )
                    await conn.commit()

                updated = await self.get_reminder(rem_id)
                if updated:
                    triggered_items.append({"reminder": updated, "notification": notif})
                    logger.info(
                        "Reminder triggered: id=%s recurrence=%s missed=%s trigger_count=%s",
                        rem_id,
                        rec,
                        missed,
                        updated["trigger_count"],
                    )
                    await self._bus.publish(
                        "productivity.reminder_triggered",
                        {"reminder": updated, "missed": missed},
                    )
            return triggered_items

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "message": str(row["message"] or ""),
            "task_id": row["task_id"],
            "event_id": row["event_id"],
            "remind_at_utc": str(row["remind_at_utc"]),
            "timezone_name": str(row["timezone_name"] or "local"),
            "recurrence": str(row["recurrence"] or "none"),
            "recurrence_rule": str(row["recurrence_rule"] or ""),
            "status": str(row["status"]),
            "snoozed_until_utc": row["snoozed_until_utc"],
            "last_triggered_at": row["last_triggered_at"],
            "trigger_count": int(row["trigger_count"] or 0),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
