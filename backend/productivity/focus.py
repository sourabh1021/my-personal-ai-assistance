"""Focus and Pomodoro study timer service with persistence and statistics."""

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
from productivity.time_parser import from_iso_utc, local_now, to_iso_utc, utc_now

logger = logging.getLogger("jarvis.productivity.focus")

VALID_MODES = frozenset({"pomodoro", "study", "break", "custom"})


class FocusModeService:
    """Manages study/Pomodoro focus sessions, pause/resume, completion alerts, and history."""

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

    async def start(self) -> None:
        """Start completion watcher and check any focus session that expired offline."""
        await self.check_completions()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="jarvis-focus-timer")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._poll_interval)
                await self.check_completions()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Focus timer loop error: %s", exc)

    async def start_session(
        self,
        *,
        subject: str = "Focus Session",
        duration_minutes: int | None = None,
        mode: str = "pomodoro",
        task_id: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        m = mode.strip().lower()
        if m not in VALID_MODES:
            m = "custom"

        if duration_minutes is None:
            prefs = await self._db.get_user_setting("productivity_focus_defaults", {})
            if m == "break":
                duration_minutes = int(prefs.get("short_break_minutes", 5))
            else:
                duration_minutes = int(prefs.get("pomodoro_minutes", 25))
        mins = max(1, min(480, int(duration_minutes)))

        # Complete or pause any active running session cleanly? Pause it rather than losing progress
        active = await self.get_active_session()
        if active is not None:
            await self.pause_session(active["id"])

        sess_id = str(uuid.uuid4())
        now_iso = to_iso_utc(self._now_fn())
        clean_subj = subject.strip() or ("Break" if m == "break" else "Focus Session")

        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO focus_sessions (
                    id, subject, task_id, mode, planned_minutes, elapsed_seconds,
                    status, notes, started_at_utc, last_resumed_at_utc, ended_at_utc,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, 'running', ?, ?, ?, NULL, ?, ?);
                """,
                (
                    sess_id,
                    clean_subj,
                    task_id,
                    m,
                    mins,
                    notes.strip(),
                    now_iso,
                    now_iso,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.commit()

        sess = await self.get_session(sess_id)
        assert sess is not None
        await self._bus.publish(
            "productivity.focus_updated", {"action": "started", "session": sess}
        )
        return sess

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM focus_sessions WHERE id = ?;", (session_id,))
            ).fetchone()
        return self._enrich(row) if row is not None else None

    async def get_active_session(self) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT * FROM focus_sessions WHERE status IN ('running', 'paused') "
                    "ORDER BY started_at_utc DESC LIMIT 1;"
                )
            ).fetchone()
        return self._enrich(row) if row is not None else None

    async def pause_session(self, session_id: str) -> dict[str, Any] | None:
        sess = await self.get_session(session_id)
        if sess is None:
            return None
        if sess["status"] != "running":
            return sess
        now_u = self._now_fn()
        elapsed = int(sess["elapsed_seconds"])
        now_iso = to_iso_utc(now_u)
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE focus_sessions
                SET status = 'paused', elapsed_seconds = ?, last_resumed_at_utc = NULL,
                    updated_at = ?
                WHERE id = ?;
                """,
                (elapsed, now_iso, session_id),
            )
            await conn.commit()
        updated = await self.get_session(session_id)
        assert updated is not None
        await self._bus.publish(
            "productivity.focus_updated", {"action": "paused", "session": updated}
        )
        return updated

    async def resume_session(self, session_id: str) -> dict[str, Any] | None:
        sess = await self.get_session(session_id)
        if sess is None:
            return None
        if sess["status"] == "running":
            return sess
        now_iso = to_iso_utc(self._now_fn())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE focus_sessions
                SET status = 'running', last_resumed_at_utc = ?, updated_at = ?
                WHERE id = ?;
                """,
                (now_iso, now_iso, session_id),
            )
            await conn.commit()
        updated = await self.get_session(session_id)
        assert updated is not None
        await self._bus.publish(
            "productivity.focus_updated", {"action": "resumed", "session": updated}
        )
        return updated

    async def finish_session(
        self, session_id: str, *, status: str = "completed", notes: str | None = None
    ) -> dict[str, Any] | None:
        if status not in {"completed", "cancelled"}:
            raise ValueError(f"Unsupported end status '{status}'.")
        sess = await self.get_session(session_id)
        if sess is None:
            return None
        now_u = self._now_fn()
        elapsed = int(sess["elapsed_seconds"])
        now_iso = to_iso_utc(now_u)
        final_notes = notes.strip() if notes is not None else sess["notes"]
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE focus_sessions
                SET status = ?, elapsed_seconds = ?, last_resumed_at_utc = NULL,
                    ended_at_utc = ?, notes = ?, updated_at = ?
                WHERE id = ?;
                """,
                (status, elapsed, now_iso, final_notes, now_iso, session_id),
            )
            await conn.commit()
        updated = await self.get_session(session_id)
        assert updated is not None
        if status == "completed":
            done_mins = round(updated["elapsed_seconds"] / 60, 1)
            await self._notifications.notify(
                source_type="focus_session",
                source_id=session_id,
                title=f"Focus Complete: {updated['subject']}",
                body=f"Finished {done_mins} minutes ({updated['mode']}).",
                dedupe_key=f"focus:{session_id}:done",
                now_utc=now_iso,
            )
            await self._bus.publish("productivity.focus_completed", {"session": updated})
        await self._bus.publish(
            "productivity.focus_updated", {"action": status, "session": updated}
        )
        return updated

    async def check_completions(self) -> list[dict[str, Any]]:
        """Complete running sessions whose elapsed focus time reached planned_minutes."""
        now_u = self._now_fn()
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute("SELECT * FROM focus_sessions WHERE status = 'running';")
            ).fetchall()
        completed: list[dict[str, Any]] = []
        for row in rows:
            sess = self._enrich(row)
            if sess["elapsed_seconds"] >= sess["planned_minutes"] * 60:
                fin = await self.finish_session(sess["id"], status="completed")
                if fin:
                    completed.append(fin)
        _ = now_u
        return completed

    async def list_sessions(self, *, limit: int = 30) -> list[dict[str, Any]]:
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT * FROM focus_sessions ORDER BY started_at_utc DESC LIMIT ?;", (limit,)
                )
            ).fetchall()
        return [self._enrich(r) for r in rows]

    async def stats(self, *, days: int = 7) -> dict[str, Any]:
        loc = local_now(self._now_fn())
        today_str = loc.date().isoformat()
        cutoff = to_iso_utc((loc - dt.timedelta(days=max(1, days))).astimezone(dt.UTC))
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT * FROM focus_sessions WHERE started_at_utc >= ? "
                    "AND status IN ('completed', 'running', 'paused') "
                    "ORDER BY started_at_utc DESC;",
                    (cutoff,),
                )
            ).fetchall()
        total_sec = 0
        today_sec = 0
        completed_count = 0
        for r in rows:
            s = self._enrich(r)
            if s["mode"] == "break":
                continue
            total_sec += s["elapsed_seconds"]
            if from_iso_utc(s["started_at_utc"]).astimezone().date().isoformat() == today_str:
                today_sec += s["elapsed_seconds"]
            if s["status"] == "completed":
                completed_count += 1
        return {
            "days": days,
            "today_focus_minutes": round(today_sec / 60.0, 1),
            "period_focus_minutes": round(total_sec / 60.0, 1),
            "period_focus_hours": round(total_sec / 3600.0, 2),
            "completed_sessions": completed_count,
        }

    def _compute_elapsed(self, sess: dict[str, Any], now_u: dt.datetime) -> int:
        base = int(sess["elapsed_seconds"])
        if sess["status"] == "running" and sess["last_resumed_at_utc"]:
            resumed = from_iso_utc(str(sess["last_resumed_at_utc"]))
            delta = max(0, int((now_u - resumed).total_seconds()))
            return base + delta
        return base

    def _enrich(self, row: Any) -> dict[str, Any]:
        base = {
            "id": str(row["id"]),
            "subject": str(row["subject"]),
            "task_id": row["task_id"],
            "mode": str(row["mode"]),
            "planned_minutes": int(row["planned_minutes"]),
            "elapsed_seconds": int(row["elapsed_seconds"]),
            "status": str(row["status"]),
            "notes": str(row["notes"] or ""),
            "started_at_utc": str(row["started_at_utc"]),
            "last_resumed_at_utc": row["last_resumed_at_utc"],
            "ended_at_utc": row["ended_at_utc"],
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
        cur_elapsed = self._compute_elapsed(base, self._now_fn())
        base["elapsed_seconds"] = cur_elapsed
        planned_sec = max(60, base["planned_minutes"] * 60)
        base["remaining_seconds"] = max(0, planned_sec - cur_elapsed)
        base["progress_percent"] = min(100, int(round((cur_elapsed / planned_sec) * 100.0)))
        return base
