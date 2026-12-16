"""Structured personal notes & knowledge manager integrated with consented LongTermMemory."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from core.events import EventBus
from memory.database import Database
from memory.long_term_memory import LongTermMemory, MemoryValidationError
from productivity.time_parser import to_iso_utc, utc_now


class NotesManager:
    """Manages structured notes cleanly distinct from conversation history & long-term memory."""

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

    async def create_note(
        self,
        *,
        title: str,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        pinned: bool = False,
        save_to_memory: bool = False,
        memory_consent_given: bool = False,
    ) -> dict[str, Any]:
        clean_content = content.strip()
        fallback_title = clean_content[:48].rstrip() + ("..." if len(clean_content) > 48 else "")
        clean_title = title.strip() or fallback_title
        if not clean_title or not clean_content:
            raise ValueError("Note title and content cannot be empty.")

        linked_memory_id: int | None = None
        if save_to_memory:
            if not memory_consent_given:
                raise MemoryValidationError(
                    "Explicit user consent is required to link a note to long-term memory."
                )
            if self._ltm is not None:
                mem_cat = (
                    category
                    if category in {"preference", "project", "personal", "fact", "workflow"}
                    else "general"
                )
                mem = await self._ltm.save_memory(
                    f"{clean_title}: {clean_content}",
                    category=mem_cat,
                    consent_given=True,
                )
                linked_memory_id = int(mem["id"])

        note_id = str(uuid.uuid4())
        now_iso = to_iso_utc(utc_now())
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]

        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO notes (
                    id, title, content, category, tags_json, pinned, archived,
                    linked_memory_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?);
                """,
                (
                    note_id,
                    clean_title,
                    clean_content,
                    category.strip() or "general",
                    json.dumps(clean_tags),
                    1 if pinned else 0,
                    linked_memory_id,
                    now_iso,
                    now_iso,
                ),
            )
            await conn.commit()

        note = await self.get_note(note_id)
        assert note is not None
        await self._bus.publish("productivity.note_updated", {"action": "created", "note": note})
        return note

    async def get_note(self, note_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM notes WHERE id = ?;", (note_id,))
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    async def list_notes(
        self,
        *,
        search: str = "",
        category: str | None = None,
        pinned_only: bool = False,
        include_archived: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if search.strip():
            return await self._search_notes(
                search.strip(),
                category=category,
                pinned_only=pinned_only,
                include_archived=include_archived,
                limit=limit,
            )

        clauses: list[str] = []
        params: list[Any] = []
        if not include_archived:
            clauses.append("archived = 0")
        if pinned_only:
            clauses.append("pinned = 1")
        if category:
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM notes {where_sql} ORDER BY pinned DESC, updated_at DESC LIMIT ?;"
        params.append(limit)
        async with self._db.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def _search_notes(
        self,
        query: str,
        *,
        category: str | None,
        pinned_only: bool,
        include_archived: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        tokens = re.findall(r"[a-zA-Z0-9\u0900-\u097F_-]+", query.lower())
        clauses = []
        params: list[Any] = []
        if not include_archived:
            clauses.append("n.archived = 0")
        if pinned_only:
            clauses.append("n.pinned = 1")
        if category:
            clauses.append("LOWER(n.category) = LOWER(?)")
            params.append(category.strip())

        if tokens:
            fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:10])
            extra = f"AND {' AND '.join(clauses)}" if clauses else ""
            sql = (
                "SELECT n.* FROM notes n "
                "JOIN notes_fts ON n.rowid = notes_fts.rowid "
                f"WHERE notes_fts MATCH ? {extra} "
                "ORDER BY n.pinned DESC, n.updated_at DESC LIMIT ?;"
            )
            try:
                async with self._db.connection() as conn:
                    rows = await (await conn.execute(sql, [fts_expr, *params, limit])).fetchall()
                if rows:
                    return [self._row_to_dict(r) for r in rows]
            except Exception:  # noqa: BLE001
                pass

        like = f"%{query}%"
        like_clauses = [
            "(n.title LIKE ? OR n.content LIKE ? OR n.category LIKE ? OR n.tags_json LIKE ?)",
            *clauses,
        ]
        sql = (
            f"SELECT n.* FROM notes n WHERE {' AND '.join(like_clauses)} "
            "ORDER BY n.pinned DESC, n.updated_at DESC LIMIT ?;"
        )
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(sql, [like, like, like, like, *params, limit])
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def update_note(self, note_id: str, **updates: Any) -> dict[str, Any] | None:
        existing = await self.get_note(note_id)
        if existing is None:
            return None
        fields: dict[str, Any] = {}
        if "title" in updates and updates["title"] is not None:
            clean = str(updates["title"]).strip()
            if not clean:
                raise ValueError("Note title cannot be empty.")
            fields["title"] = clean
        if "content" in updates and updates["content"] is not None:
            clean_c = str(updates["content"]).strip()
            if not clean_c:
                raise ValueError("Note content cannot be empty.")
            fields["content"] = clean_c
        if "category" in updates and updates["category"] is not None:
            fields["category"] = str(updates["category"]).strip() or "general"
        if "tags" in updates and updates["tags"] is not None:
            fields["tags_json"] = json.dumps(
                [str(t).strip() for t in updates["tags"] if str(t).strip()]
            )
        if "pinned" in updates and updates["pinned"] is not None:
            fields["pinned"] = 1 if updates["pinned"] else 0
        if "archived" in updates and updates["archived"] is not None:
            fields["archived"] = 1 if updates["archived"] else 0

        if not fields:
            return existing
        fields["updated_at"] = to_iso_utc(utc_now())
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        async with self._db.connection() as conn:
            await conn.execute(
                f"UPDATE notes SET {set_clause} WHERE id = ?;", [*fields.values(), note_id]
            )
            await conn.commit()
        updated = await self.get_note(note_id)
        assert updated is not None
        await self._bus.publish("productivity.note_updated", {"action": "updated", "note": updated})
        return updated

    async def delete_note(self, note_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM notes WHERE id = ?;", (note_id,))
            await conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            await self._bus.publish(
                "productivity.note_updated",
                {"action": "deleted", "note_id": note_id},
            )
        return deleted

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        try:
            tags = list(json.loads(str(row["tags_json"] or "[]")))
        except Exception:  # noqa: BLE001
            tags = []
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "content": str(row["content"]),
            "category": str(row["category"] or "general"),
            "tags": tags,
            "pinned": bool(row["pinned"]),
            "archived": bool(row["archived"]),
            "linked_memory_id": row["linked_memory_id"],
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
