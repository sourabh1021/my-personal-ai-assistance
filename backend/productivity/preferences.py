"""Controlled personal context and productivity preference storage."""

from __future__ import annotations

import json
import re
from typing import Any

from core.events import EventBus
from memory.database import Database
from memory.long_term_memory import LongTermMemory
from productivity.time_parser import to_iso_utc, utc_now

_SECRET_PATTERN = re.compile(
    r"(?:^|[\s_.-])(?:password|passcode|pin|secret|api[_\s]?key|token|otp|cvv|credit[_\s]?card)(?:$|[\s_.-])",
    re.IGNORECASE,
)

DEFAULT_PRODUCTIVITY_PREFS: dict[str, Any] = {
    "work_start_hour": 9,
    "work_end_hour": 18,
    "preferred_study_time": "19:00",
    "pomodoro_minutes": 25,
    "short_break_minutes": 5,
    "long_break_minutes": 15,
    "response_style": "balanced",
    "auto_morning_briefing": False,
}


class PersonalContextService:
    """Stores structured preferences & consented personal facts cleanly without secret leakage."""

    def __init__(
        self,
        *,
        database: Database,
        event_bus: EventBus,
        long_term_memory: LongTermMemory | None = None,
    ) -> None:
        self._db = database
        self._bus = event_bus
        self._ltm = long_term_memory

    @staticmethod
    def contains_secret_like_content(text: str) -> bool:
        return bool(_SECRET_PATTERN.search(text))

    async def get_all_preferences(self) -> dict[str, Any]:
        prefs = dict(DEFAULT_PRODUCTIVITY_PREFS)
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute("SELECT key, value_json FROM productivity_preferences;")
            ).fetchall()
        for row in rows:
            try:
                prefs[str(row["key"])] = json.loads(str(row["value_json"]))
            except Exception:  # noqa: BLE001
                continue
        return prefs

    async def set_preference(
        self,
        *,
        key: str,
        value: Any,
        category: str = "productivity",
        consent_given: bool = True,
        save_note_memory: str | None = None,
    ) -> dict[str, Any]:
        if not consent_given:
            raise ValueError("Explicit consent is required to save personal preferences.")
        clean_key = re.sub(r"[^a-zA-Z0-9_.-]", "_", key.strip()).lower()
        if not clean_key:
            raise ValueError("Preference key cannot be empty.")
        raw_str = f"{clean_key} {value} {save_note_memory or ''}"
        if self.contains_secret_like_content(raw_str):
            raise ValueError(
                "JARVIS never stores passwords, tokens, API keys, or sensitive credentials."
            )

        now_iso = to_iso_utc(utc_now())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO productivity_preferences (key, value_json, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    category = excluded.category,
                    updated_at = excluded.updated_at;
                """,
                (clean_key, json.dumps(value), category.strip() or "productivity", now_iso),
            )
            await conn.commit()

        # Keep focus defaults mirrored where focus service checks
        if clean_key in {"pomodoro_minutes", "short_break_minutes", "long_break_minutes"}:
            f_defs = await self._db.get_user_setting("productivity_focus_defaults", {})
            f_defs[clean_key] = value
            await self._db.set_user_setting("productivity_focus_defaults", f_defs)

        if save_note_memory and self._ltm is not None:
            await self._ltm.save_memory(
                save_note_memory,
                category="preference" if category == "productivity" else category,
                consent_given=True,
            )

        await self._bus.publish(
            "productivity.preferences_updated",
            {"key": clean_key, "value": value},
        )
        return await self.get_all_preferences()

    async def delete_preference(self, key: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM productivity_preferences WHERE key = ?;", (key,)
            )
            await conn.commit()
            return cur.rowcount > 0

    async def summarize_personal_context(self) -> dict[str, Any]:
        prefs = await self.get_all_preferences()
        memories: list[dict[str, Any]] = []
        if self._ltm is not None:
            memories = await self._ltm.list_memories(limit=25)
        kept_cats = {"preference", "project", "workflow", "personal"}
        return {
            "structured_preferences": prefs,
            "approved_memories": [m for m in memories if m["category"] in kept_cats],
        }
