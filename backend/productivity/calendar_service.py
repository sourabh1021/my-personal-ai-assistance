"""Internal persistent calendar manager with conflict detection and recurrence."""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import Any

from core.events import EventBus
from memory.database import Database
from productivity.reminders import ReminderEngine
from productivity.time_parser import (
    advance_recurrence,
    from_iso_utc,
    local_now,
    parse_natural_schedule,
    to_iso_utc,
    utc_now,
)

VALID_RECURRENCES = frozenset({"none", "daily", "weekly", "monthly", "custom"})


class CalendarManager:
    """Manages internal SQLite calendar events cleanly without faking external sync."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        reminders: ReminderEngine | None = None,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._db = database
        self._bus = event_bus
        self._reminders = reminders
        self._now_fn = now_fn or utc_now

    async def create_event(
        self,
        *,
        title: str,
        start_at_utc: str | None = None,
        end_at_utc: str | None = None,
        when_text: str = "",
        duration_minutes: int = 60,
        description: str = "",
        category: str = "general",
        location: str = "",
        recurrence: str = "none",
        recurrence_rule: str = "",
        reminder_minutes_before: int | None = 15,
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Event title cannot be empty.")

        rec = recurrence.strip().lower()
        if rec not in VALID_RECURRENCES:
            raise ValueError(f"Invalid recurrence '{recurrence}'.")

        tz_name = "local"
        resolved_start = start_at_utc
        if resolved_start is None:
            parsed = parse_natural_schedule(
                when_text or clean_title,
                now_fn=self._now_fn,
                require_time_for_reminder=True,
            )
            if parsed.ambiguous or parsed.due_at_utc is None:
                return {
                    "ambiguous": True,
                    "clarification": parsed.clarification
                    or "What date and time should I schedule this calendar event for?",
                }
            resolved_start = to_iso_utc(parsed.due_at_utc)
            tz_name = parsed.timezone_name
            if rec == "none" and parsed.recurrence != "none":
                rec = parsed.recurrence
                recurrence_rule = parsed.recurrence_rule

        start_dt = from_iso_utc(resolved_start)
        if end_at_utc:
            end_dt = from_iso_utc(end_at_utc)
        else:
            end_dt = start_dt + dt.timedelta(minutes=max(10, int(duration_minutes)))
        if end_dt <= start_dt:
            end_dt = start_dt + dt.timedelta(minutes=30)

        end_iso = to_iso_utc(end_dt)
        conflicts = await self.find_conflicts(start_at_utc=resolved_start, end_at_utc=end_iso)

        ev_id = str(uuid.uuid4())
        now_iso = to_iso_utc(self._now_fn())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO calendar_events (
                    id, title, description, category, start_at_utc, end_at_utc, timezone_name,
                    location, recurrence, recurrence_rule, reminder_minutes_before,
                    status, external_source, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'scheduled', 'internal', ?, ?);
                """,
                (
                    ev_id,
                    clean_title,
                    description.strip(),
                    category.strip() or "general",
                    resolved_start,
                    end_iso,
                    tz_name,
                    location.strip(),
                    rec,
                    recurrence_rule.strip(),
                    reminder_minutes_before,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.commit()

        if (
            self._reminders is not None
            and reminder_minutes_before is not None
            and reminder_minutes_before >= 0
        ):
            rem_dt = start_dt - dt.timedelta(minutes=int(reminder_minutes_before))
            if rem_dt > self._now_fn():
                await self._reminders.create_reminder(
                    title=clean_title,
                    message=f"Upcoming event at {start_dt.astimezone().strftime('%I:%M %p')}",
                    remind_at_utc=to_iso_utc(rem_dt),
                    event_id=ev_id,
                )

        ev = await self.get_event(ev_id)
        assert ev is not None
        ev["conflicts"] = conflicts
        await self._bus.publish("productivity.calendar_updated", {"action": "created", "event": ev})
        return ev

    async def get_event(self, event_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM calendar_events WHERE id = ?;", (event_id,))
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    async def find_conflicts(
        self,
        *,
        start_at_utc: str,
        end_at_utc: str,
        exclude_event_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Detect overlapping scheduled events strictly in SQLite."""
        sql = (
            "SELECT * FROM calendar_events "
            "WHERE status = 'scheduled' AND start_at_utc < ? AND end_at_utc > ?"
        )
        params: list[Any] = [end_at_utc, start_at_utc]
        if exclude_event_id:
            sql += " AND id != ?"
            params.append(exclude_event_id)
        sql += " ORDER BY start_at_utc ASC;"
        async with self._db.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def list_events(
        self,
        *,
        view: str = "week",
        reference_date: str | None = None,
        include_cancelled: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        loc_now = local_now(self._now_fn())
        base_date = dt.date.fromisoformat(reference_date) if reference_date else loc_now.date()
        range_start = dt.datetime(
            base_date.year, base_date.month, base_date.day, 0, 0, tzinfo=loc_now.tzinfo
        )
        v = view.strip().lower()
        if v == "day":
            range_end = range_start + dt.timedelta(days=1)
        elif v == "week":
            range_end = range_start + dt.timedelta(days=7)
        else:
            range_start = range_start - dt.timedelta(days=30)
            range_end = range_start + dt.timedelta(days=120)

        status_clause = "" if include_cancelled else "status = 'scheduled' AND "
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    f"SELECT * FROM calendar_events "
                    f"WHERE {status_clause}((start_at_utc < ? AND end_at_utc >= ?) "
                    "OR recurrence != 'none') "
                    "ORDER BY start_at_utc ASC LIMIT ?;",
                    (to_iso_utc(range_end), to_iso_utc(range_start), limit),
                )
            ).fetchall()

        results: list[dict[str, Any]] = []
        r_start_u = range_start.astimezone(dt.UTC)
        r_end_u = range_end.astimezone(dt.UTC)
        for row in rows:
            item = self._row_to_dict(row)
            s_dt = from_iso_utc(item["start_at_utc"])
            e_dt = from_iso_utc(item["end_at_utc"])
            if r_start_u <= s_dt < r_end_u or (s_dt < r_end_u and e_dt > r_start_u):
                results.append(item)
            elif item["recurrence"] != "none" and item["status"] == "scheduled":
                dur = e_dt - s_dt
                cur = s_dt
                # Expand recurring occurrences cleanly inside the requested window
                for _ in range(64):
                    nxt = advance_recurrence(cur, item["recurrence"], item["recurrence_rule"])
                    if nxt is None or nxt >= r_end_u:
                        break
                    if nxt + dur > r_start_u:
                        occ = dict(item)
                        occ["start_at_utc"] = to_iso_utc(nxt)
                        occ["end_at_utc"] = to_iso_utc(nxt + dur)
                        occ["is_recurring_occurrence"] = True
                        results.append(occ)
                    cur = nxt
        results.sort(key=lambda ev: ev["start_at_utc"])
        return results

    async def update_event(self, event_id: str, **updates: Any) -> dict[str, Any] | None:
        existing = await self.get_event(event_id)
        if existing is None:
            return None
        fields: dict[str, Any] = {}
        for k in ("title", "description", "category", "location", "status"):
            if k in updates and updates[k] is not None:
                val = str(updates[k]).strip()
                if k == "title" and not val:
                    raise ValueError("Event title cannot be empty.")
                fields[k] = val

        if updates.get("when_text"):
            parsed = parse_natural_schedule(
                str(updates["when_text"]),
                now_fn=self._now_fn,
                require_time_for_reminder=True,
            )
            if parsed.ambiguous or parsed.due_at_utc is None:
                return {
                    "ambiguous": True,
                    "clarification": parsed.clarification
                    or "What new date and time should I move the event to?",
                }
            old_dur = from_iso_utc(existing["end_at_utc"]) - from_iso_utc(
                existing["start_at_utc"]
            )
            fields["start_at_utc"] = to_iso_utc(parsed.due_at_utc)
            fields["end_at_utc"] = to_iso_utc(parsed.due_at_utc + old_dur)
        else:
            if "start_at_utc" in updates and updates["start_at_utc"]:
                fields["start_at_utc"] = str(updates["start_at_utc"])
            if "end_at_utc" in updates and updates["end_at_utc"]:
                fields["end_at_utc"] = str(updates["end_at_utc"])

        if not fields:
            return existing
        fields["updated_at"] = to_iso_utc(self._now_fn())
        set_sql = ", ".join(f"{col} = ?" for col in fields)
        async with self._db.connection() as conn:
            await conn.execute(
                f"UPDATE calendar_events SET {set_sql} WHERE id = ?;",
                [*fields.values(), event_id],
            )
            await conn.commit()

        updated = await self.get_event(event_id)
        assert updated is not None
        updated["conflicts"] = await self.find_conflicts(
            start_at_utc=updated["start_at_utc"],
            end_at_utc=updated["end_at_utc"],
            exclude_event_id=event_id,
        )
        await self._bus.publish(
            "productivity.calendar_updated", {"action": "updated", "event": updated}
        )
        return updated

    async def delete_event(self, event_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM calendar_events WHERE id = ?;", (event_id,))
            await conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            await self._bus.publish(
                "productivity.calendar_updated",
                {"action": "deleted", "event_id": event_id},
            )
        return deleted

    @staticmethod
    def external_sync_status() -> dict[str, Any]:
        """Report honest external calendar sync capability (none connected yet)."""
        return {
            "external_calendar_connected": False,
            "provider": "internal_only",
            "message": "Using internal JARVIS calendar; no Google/Outlook account is connected.",
        }

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "description": str(row["description"] or ""),
            "category": str(row["category"] or "general"),
            "start_at_utc": str(row["start_at_utc"]),
            "end_at_utc": str(row["end_at_utc"]),
            "timezone_name": str(row["timezone_name"] or "local"),
            "location": str(row["location"] or ""),
            "recurrence": str(row["recurrence"] or "none"),
            "recurrence_rule": str(row["recurrence_rule"] or ""),
            "reminder_minutes_before": row["reminder_minutes_before"],
            "status": str(row["status"]),
            "external_source": str(row["external_source"] or "internal"),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
