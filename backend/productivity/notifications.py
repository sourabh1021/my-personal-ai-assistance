"""Deduplicated persistent notification manager wired to EventBus and voice safety rules."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from core.events import EventBus
from memory.database import Database
from productivity.time_parser import to_iso_utc, utc_now

logger = logging.getLogger("jarvis.productivity.notifications")

_SENSITIVE_VALUE_RE = re.compile(
    r"(?i)\b(password|passcode|pin|secret|api[_\s-]?key|token|otp|cvv)\s*[:=]\s*\S+"
)


def _sanitize_notification_text(text: str) -> str:
    """Redact accidental secret/credential assignments before persisting or displaying alerts."""
    return _SENSITIVE_VALUE_RE.sub(r"\1: [REDACTED]", text)


class NotificationService:
    """Delivers and tracks deduplicated productivity notifications without interrupting TTS."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        state_machine: Any | None = None,
        speech_callback: Any | None = None,
        delivery_hook: Any | None = None,
    ) -> None:
        self._db = database
        self._bus = event_bus
        self._state = state_machine
        self._speech_cb = speech_callback
        self._delivery_hook = delivery_hook

    async def get_preferences(self) -> dict[str, Any]:
        """Read notification preferences safely from productivity_preferences / user_settings."""
        defaults: dict[str, Any] = {
            "enabled": True,
            "voice_announcements_enabled": False,
            "desktop_toasts_enabled": True,
            "deadline_lead_minutes": 15,
            "auto_morning_briefing": False,
        }
        stored = await self._db.get_user_setting("productivity_notifications", {})
        if isinstance(stored, dict):
            defaults.update(stored)
        return defaults

    async def update_preferences(self, updates: dict[str, Any]) -> dict[str, Any]:
        prefs = await self.get_preferences()
        for key in (
            "enabled",
            "voice_announcements_enabled",
            "desktop_toasts_enabled",
            "deadline_lead_minutes",
            "auto_morning_briefing",
        ):
            if key in updates and updates[key] is not None:
                prefs[key] = updates[key]
        await self._db.set_user_setting("productivity_notifications", prefs)
        await self._bus.publish("productivity.preferences_updated", {"notifications": prefs})
        return prefs

    async def notify(
        self,
        *,
        source_type: str,
        source_id: str,
        title: str,
        body: str,
        dedupe_key: str,
        now_utc: str | None = None,
    ) -> dict[str, Any] | None:
        """Persist and broadcast a notification once per dedupe_key."""
        prefs = await self.get_preferences()
        if not prefs.get("enabled", True):
            logger.info(
                "Notification suppressed by preference: source_type=%s source_id=%s",
                source_type,
                source_id,
            )
            return None

        delivered_at = now_utc or to_iso_utc(utc_now())
        rec_id = str(uuid.uuid4())
        clean_title = _sanitize_notification_text(title.strip()) or "JARVIS Notification"
        clean_body = _sanitize_notification_text(body.strip()) or clean_title

        async with self._db.connection() as conn:
            existing = await (
                await conn.execute(
                    "SELECT id FROM notification_records WHERE dedupe_key = ?;",
                    (dedupe_key,),
                )
            ).fetchone()
            if existing is not None:
                logger.info(
                    "Duplicate notification skipped: source_type=%s dedupe_key=%s",
                    source_type,
                    dedupe_key,
                )
                return None

            should_speak = False
            if prefs.get("voice_announcements_enabled") and self._speech_cb is not None:
                # Never interrupt active TTS playback
                state_val = str(getattr(getattr(self._state, "state", None), "value", ""))
                if state_val != "speaking":
                    should_speak = True

            await conn.execute(
                """
                INSERT INTO notification_records (
                    id, source_type, source_id, dedupe_key, title, body, status, spoken,
                    delivered_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'unread', ?, ?);
                """,
                (
                    rec_id,
                    source_type,
                    source_id,
                    dedupe_key,
                    clean_title,
                    clean_body,
                    1 if should_speak else 0,
                    delivered_at,
                ),
            )
            await conn.commit()

        record = {
            "id": rec_id,
            "source_type": source_type,
            "source_id": source_id,
            "dedupe_key": dedupe_key,
            "title": clean_title,
            "body": clean_body,
            "status": "unread",
            "spoken": should_speak,
            "delivered_at_utc": delivered_at,
            "desktop_toast": bool(prefs.get("desktop_toasts_enabled", True)),
        }

        await self._bus.publish("productivity.notification", {"notification": record})
        logger.info(
            "Notification dispatched: id=%s source_type=%s desktop_toast=%s spoken=%s",
            rec_id,
            source_type,
            record["desktop_toast"],
            should_speak,
        )
        if callable(self._delivery_hook):
            try:
                maybe = self._delivery_hook(record)
                if hasattr(maybe, "__await__"):
                    await maybe
            except Exception as exc:  # noqa: BLE001
                logger.warning("Notification delivery hook error: %s", exc)

        if should_speak and callable(self._speech_cb):
            try:
                maybe_speak = self._speech_cb(f"{clean_title}. {clean_body}")
                if hasattr(maybe_speak, "__await__"):
                    await maybe_speak
            except Exception as exc:  # noqa: BLE001
                logger.warning("Voice notification announcement error: %s", exc)
        return record

    async def list_notifications(
        self, *, unread_only: bool = False, limit: int = 50
    ) -> list[dict[str, Any]]:
        where = "WHERE status = 'unread'" if unread_only else ""
        sql = (
            f"SELECT * FROM notification_records {where} "
            "ORDER BY delivered_at_utc DESC LIMIT ?;"
        )
        async with self._db.connection() as conn:
            rows = await (await conn.execute(sql, (limit,))).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def update_status(self, notification_id: str, status: str) -> dict[str, Any] | None:
        if status not in {"unread", "acknowledged", "snoozed", "dismissed"}:
            raise ValueError(f"Unsupported notification status: {status}")
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "UPDATE notification_records SET status = ? WHERE id = ?;",
                (status, notification_id),
            )
            if cur.rowcount == 0:
                return None
            await conn.commit()
            row = await (
                await conn.execute(
                    "SELECT * FROM notification_records WHERE id = ?;", (notification_id,)
                )
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "source_type": str(row["source_type"]),
            "source_id": str(row["source_id"]),
            "dedupe_key": str(row["dedupe_key"]),
            "title": str(row["title"]),
            "body": str(row["body"]),
            "status": str(row["status"]),
            "spoken": bool(row["spoken"]),
            "delivered_at_utc": str(row["delivered_at_utc"]),
        }
