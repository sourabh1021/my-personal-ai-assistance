"""Persistent intelligent task manager backed by SQLite + SQLAlchemy."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from collections.abc import Callable
from typing import Any

from core.events import EventBus
from memory.database import Database
from productivity.time_parser import (
    local_now,
    parse_natural_schedule,
    to_iso_utc,
    utc_now,
)

PRIORITY_ORDER: dict[str, int] = {"urgent": 4, "high": 3, "medium": 2, "low": 1}
VALID_PRIORITIES = frozenset({"low", "medium", "high", "urgent"})
VALID_STATUSES = frozenset({"pending", "in_progress", "completed", "cancelled"})
VALID_RECURRENCES = frozenset({"none", "daily", "weekly", "monthly", "custom"})


class TaskManager:
    """Manages persistent tasks, priorities, deadlines, filtering, and EventBus updates."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        now_fn: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._db = database
        self._bus = event_bus
        self._now_fn = now_fn or utc_now

    async def create_task(
        self,
        *,
        title: str,
        description: str = "",
        due_date: str | None = None,
        due_time: str | None = None,
        due_text: str = "",
        priority: str = "medium",
        status: str = "pending",
        category: str = "general",
        tags: list[str] | None = None,
        recurrence: str = "none",
        recurrence_rule: str = "",
        reminder_at_utc: str | None = None,
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty.")

        prio = priority.strip().lower()
        if prio not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'.")
        st = status.strip().lower()
        if st not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'.")
        rec = recurrence.strip().lower()
        if rec not in VALID_RECURRENCES:
            raise ValueError(f"Invalid recurrence '{recurrence}'.")

        resolved_due_date = due_date
        resolved_due_time = due_time
        resolved_due_utc: str | None = None

        if due_text.strip():
            parsed = parse_natural_schedule(due_text, now_fn=self._now_fn)
            if parsed.due_at_utc is not None and not parsed.ambiguous:
                resolved_due_utc = to_iso_utc(parsed.due_at_utc)
                resolved_due_date = resolved_due_date or parsed.due_date
                resolved_due_time = resolved_due_time or parsed.due_time
                if rec == "none" and parsed.recurrence != "none":
                    rec = parsed.recurrence
                    recurrence_rule = parsed.recurrence_rule

        if resolved_due_utc is None and resolved_due_date:
            loc_now = local_now(self._now_fn())
            hh, mm = (18, 0)
            if resolved_due_time:
                parts = resolved_due_time.split(":", 1)
                hh = int(parts[0])
                mm = int(parts[1]) if len(parts) > 1 else 0
            d_obj = dt.date.fromisoformat(resolved_due_date)
            loc_dt = dt.datetime(d_obj.year, d_obj.month, d_obj.day, hh, mm, tzinfo=loc_now.tzinfo)
            resolved_due_utc = to_iso_utc(loc_dt.astimezone(dt.UTC))

        task_id = str(uuid.uuid4())
        now_iso = to_iso_utc(self._now_fn())
        tags_clean = [str(t).strip() for t in (tags or []) if str(t).strip()]
        completed_at = now_iso if st == "completed" else None

        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO tasks (
                    id, title, description, due_date, due_time, due_at_utc,
                    priority, status, category, tags_json, recurrence, recurrence_rule,
                    reminder_at_utc, completed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    task_id,
                    clean_title,
                    description.strip(),
                    resolved_due_date,
                    resolved_due_time,
                    resolved_due_utc,
                    prio,
                    st,
                    category.strip() or "general",
                    json.dumps(tags_clean),
                    rec,
                    recurrence_rule.strip(),
                    reminder_at_utc,
                    completed_at,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.commit()

        task = await self.get_task(task_id)
        assert task is not None
        await self._bus.publish("productivity.task_updated", {"action": "created", "task": task})
        return task

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM tasks WHERE id = ?;", (task_id,))
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    async def list_tasks(
        self,
        *,
        view: str = "all",
        status: str | None = None,
        priority: str | None = None,
        category: str | None = None,
        search: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        loc_now = local_now(self._now_fn())
        today_str = loc_now.date().isoformat()
        now_utc_iso = to_iso_utc(self._now_fn())

        clauses: list[str] = []
        params: list[Any] = []

        if status:
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if priority:
            clauses.append("priority = ?")
            params.append(priority.strip().lower())
        if category:
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(title LIKE ? OR description LIKE ? OR tags_json LIKE ?)")
            params.extend([like, like, like])

        v = view.strip().lower()
        if v == "today":
            clauses.append("due_date = ?")
            clauses.append("status IN ('pending', 'in_progress')")
            params.append(today_str)
        elif v == "upcoming":
            clauses.append("status IN ('pending', 'in_progress')")
            clauses.append("(due_date >= ? OR due_at_utc >= ?)")
            params.extend([today_str, now_utc_iso])
        elif v == "overdue":
            clauses.append("status IN ('pending', 'in_progress')")
            clauses.append("due_at_utc IS NOT NULL AND due_at_utc < ?")
            params.append(now_utc_iso)
        elif v == "pending":
            clauses.append("status IN ('pending', 'in_progress')")
        elif v == "completed":
            clauses.append("status = 'completed'")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM tasks {where_sql} "
            "ORDER BY "
            "CASE status WHEN 'in_progress' THEN 0 WHEN 'pending' THEN 1 "
            "WHEN 'completed' THEN 2 ELSE 3 END ASC, "
            "CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 "
            "WHEN 'medium' THEN 2 ELSE 3 END ASC, "
            "COALESCE(due_at_utc, '9999-12-31') ASC, "
            "created_at DESC LIMIT ?;"
        )
        params.append(limit)

        async with self._db.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def update_task(self, task_id: str, **updates: Any) -> dict[str, Any] | None:
        existing = await self.get_task(task_id)
        if existing is None:
            return None

        fields: dict[str, Any] = {}
        if "title" in updates and updates["title"] is not None:
            clean = str(updates["title"]).strip()
            if not clean:
                raise ValueError("Task title cannot be empty.")
            fields["title"] = clean
        if "description" in updates and updates["description"] is not None:
            fields["description"] = str(updates["description"]).strip()
        if "priority" in updates and updates["priority"] is not None:
            prio = str(updates["priority"]).strip().lower()
            if prio not in VALID_PRIORITIES:
                raise ValueError(f"Invalid priority '{prio}'.")
            fields["priority"] = prio
        if "status" in updates and updates["status"] is not None:
            st = str(updates["status"]).strip().lower()
            if st not in VALID_STATUSES:
                raise ValueError(f"Invalid status '{st}'.")
            fields["status"] = st
            if st == "completed" and existing["status"] != "completed":
                fields["completed_at"] = to_iso_utc(self._now_fn())
            elif st != "completed":
                fields["completed_at"] = None
        if "category" in updates and updates["category"] is not None:
            fields["category"] = str(updates["category"]).strip() or "general"
        if "tags" in updates and updates["tags"] is not None:
            tags_clean = [str(t).strip() for t in updates["tags"] if str(t).strip()]
            fields["tags_json"] = json.dumps(tags_clean)
        if "due_date" in updates:
            fields["due_date"] = updates["due_date"]
        if "due_time" in updates:
            fields["due_time"] = updates["due_time"]
        if "due_at_utc" in updates:
            fields["due_at_utc"] = updates["due_at_utc"]
        if "recurrence" in updates and updates["recurrence"] is not None:
            rec = str(updates["recurrence"]).strip().lower()
            if rec not in VALID_RECURRENCES:
                raise ValueError(f"Invalid recurrence '{rec}'.")
            fields["recurrence"] = rec

        if "due_date" in fields or "due_time" in fields:
            d_val = fields.get("due_date", existing.get("due_date"))
            t_val = fields.get("due_time", existing.get("due_time"))
            if d_val and "due_at_utc" not in fields:
                loc_now = local_now(self._now_fn())
                hh, mm = (18, 0)
                if t_val:
                    parts = str(t_val).split(":", 1)
                    hh, mm = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
                d_obj = dt.date.fromisoformat(str(d_val))
                loc_dt = dt.datetime(
                    d_obj.year, d_obj.month, d_obj.day, hh, mm, tzinfo=loc_now.tzinfo
                )
                fields["due_at_utc"] = to_iso_utc(loc_dt.astimezone(dt.UTC))

        if not fields:
            return existing

        fields["updated_at"] = to_iso_utc(self._now_fn())
        set_clause = ", ".join(f"{col} = ?" for col in fields)
        params = [*fields.values(), task_id]
        async with self._db.connection() as conn:
            await conn.execute(f"UPDATE tasks SET {set_clause} WHERE id = ?;", params)
            await conn.commit()

        updated = await self.get_task(task_id)
        assert updated is not None
        await self._bus.publish("productivity.task_updated", {"action": "updated", "task": updated})
        return updated

    async def find_by_query(
        self, query: str, *, include_completed: bool = False
    ) -> list[dict[str, Any]]:
        clean = query.strip().lower()
        if not clean:
            return []
        tasks = await self.list_tasks(view="all" if include_completed else "pending", limit=200)
        exact = [t for t in tasks if t["title"].lower() == clean]
        if exact:
            return exact
        return [t for t in tasks if clean in t["title"].lower()]

    async def delete_task(self, task_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM tasks WHERE id = ?;", (task_id,))
            await conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            await self._bus.publish(
                "productivity.task_updated",
                {"action": "deleted", "task_id": task_id},
            )
        return deleted

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        tags_raw = str(row["tags_json"] or "[]")
        try:
            tags = list(json.loads(tags_raw))
        except Exception:  # noqa: BLE001
            tags = []
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "description": str(row["description"] or ""),
            "due_date": row["due_date"],
            "due_time": row["due_time"],
            "due_at_utc": row["due_at_utc"],
            "priority": str(row["priority"]),
            "status": str(row["status"]),
            "category": str(row["category"] or "general"),
            "tags": tags,
            "recurrence": str(row["recurrence"] or "none"),
            "recurrence_rule": str(row["recurrence_rule"] or ""),
            "reminder_at_utc": row["reminder_at_utc"],
            "completed_at": row["completed_at"],
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
