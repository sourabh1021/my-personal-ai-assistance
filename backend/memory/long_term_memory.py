"""Consented long-term memory persistence with CRUD and full-text search."""

import re
from enum import StrEnum
from typing import Any

from sqlalchemy import func, select

from core.errors import JarvisError
from memory.database import Database
from memory.models import MemoryModel


class MemoryCategory(StrEnum):
    """Supported long-term memory categories."""

    PREFERENCE = "preference"
    PROJECT = "project"
    PERSONAL = "personal"
    FACT = "fact"
    WORKFLOW = "workflow"
    GENERAL = "general"


class MemoryValidationError(JarvisError):
    """Raised when memory consent or content requirements are not met."""


STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "am",
    "was",
    "were",
    "my",
    "your",
    "our",
    "that",
    "this",
    "what",
    "which",
    "who",
    "about",
    "remember",
    "please",
    "tell",
    "me",
    "jarvis",
    "for",
    "with",
    "in",
    "on",
    "to",
    "of",
    "and",
    "or",
    "kya",
    "hai",
    "hain",
    "hoon",
    "mera",
    "meri",
    "mere",
    "tum",
    "tumhara",
    "aap",
    "aapka",
    "ko",
    "ka",
    "ki",
    "ke",
    "mein",
    "par",
    "pe",
    "se",
    "aur",
    "yaad",
    "rakho",
    "batao",
    "क्या",
    "है",
    "हैं",
    "हूँ",
    "मेरा",
    "मेरी",
    "मेरे",
    "को",
    "का",
    "की",
    "के",
    "में",
    "पर",
    "से",
    "और",
    "याद",
    "रखो",
    "बताओ",
}

_CROSS_LINGUAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "naam": ("name",),
    "नाम": ("name",),
    "name": ("naam", "नाम"),
    "shehar": ("city", "live"),
    "shahar": ("city", "live"),
    "शहर": ("city", "live"),
    "city": ("shehar", "शहर"),
    "kaam": ("work", "job", "project"),
    "काम": ("work", "job", "project"),
    "bhasha": ("language",),
    "भाषा": ("language",),
    "language": ("bhasha", "भाषा"),
    "pasand": ("prefer", "favorite", "like"),
    "pasandida": ("prefer", "favorite", "like"),
    "पसंद": ("prefer", "favorite", "like"),
    "पसंदीदा": ("prefer", "favorite", "like"),
    "favorite": ("pasand", "pasandida"),
    "प्रोजेक्ट": ("project",),
    "ईमेल": ("email",),
    "janmdin": ("birthday",),
    "जन्मदिन": ("birthday",),
}


def extract_keywords(text: str) -> str:
    """Extract normalized multilingual search keywords (Latin + Devanagari) from text."""
    tokens = re.findall(r"[a-zA-Z0-9\u0900-\u097F._-]+", text.lower())
    unique: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and tok not in STOPWORDS and tok not in unique:
            unique.append(tok)
    return " ".join(unique[:24])


def infer_category(content: str, explicit: str | None = None) -> MemoryCategory:
    """Resolve explicit category or infer a reasonable default from content."""
    if explicit:
        return MemoryCategory(explicit.lower())
    lower = content.lower()
    if any(w in lower for w in ("project", "repo", "codebase", "app", "jarvis")):
        return MemoryCategory.PROJECT
    if any(w in lower for w in ("prefer", "favorite", "like", "dislike", "always use")):
        return MemoryCategory.PREFERENCE
    if any(w in lower for w in ("workflow", "schedule", "routine", "every day")):
        return MemoryCategory.WORKFLOW
    if any(w in lower for w in ("name is", "birthday", "live in", "i am", "email")):
        return MemoryCategory.PERSONAL
    return MemoryCategory.FACT


def _memory_to_dict(mem: MemoryModel) -> dict[str, Any]:
    return {
        "id": mem.id,
        "category": mem.category,
        "content": mem.content,
        "keywords": mem.keywords,
        "source_conversation_id": mem.source_conversation_id,
        "consent_given": bool(mem.consent_given),
        "importance": mem.importance,
        "created_at": mem.created_at,
        "updated_at": mem.updated_at,
    }


class LongTermMemory:
    """CRUD and search service for explicitly consented long-term memories."""

    def __init__(self, database: Database) -> None:
        self._db = database

    async def save_memory(
        self,
        content: str,
        *,
        category: str | None = None,
        consent_given: bool = True,
        importance: int = 6,
        source_conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a new long-term memory only when explicit user consent is present."""
        if not consent_given:
            raise MemoryValidationError(
                "Long-term memory cannot be saved without explicit user consent."
            )
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            raise MemoryValidationError("Memory content cannot be empty.")

        resolved_category = infer_category(cleaned, category)
        bounded_importance = max(1, min(10, importance))
        keywords = extract_keywords(cleaned)

        async with self._db.session() as session:
            async with session.begin():
                entry = MemoryModel(
                    category=resolved_category.value,
                    content=cleaned,
                    keywords=keywords,
                    source_conversation_id=source_conversation_id,
                    consent_given=1,
                    importance=bounded_importance,
                )
                session.add(entry)
            await session.refresh(entry)
            return _memory_to_dict(entry)

    async def get_memory(self, memory_id: int) -> dict[str, Any] | None:
        """Fetch a single memory by ID."""
        async with self._db.session() as session:
            entry = await session.get(MemoryModel, memory_id)
            return _memory_to_dict(entry) if entry else None

    async def list_memories(
        self,
        *,
        category: str | None = None,
        query: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List memories, optionally filtered by category and text search."""
        cleaned_q = query.strip()
        if cleaned_q:
            return await self.search_memories(cleaned_q, category=category, limit=limit)

        async with self._db.session() as session:
            stmt = select(MemoryModel).where(MemoryModel.consent_given == 1)
            if category:
                stmt = stmt.where(MemoryModel.category == MemoryCategory(category).value)
            stmt = stmt.order_by(MemoryModel.updated_at.desc(), MemoryModel.id.desc()).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [_memory_to_dict(m) for m in rows]

    async def search_memories(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memories using SQLite FTS5 with safe LIKE fallback."""
        cleaned = query.strip()
        if not cleaned:
            return await self.list_memories(category=category, limit=limit)

        tokens = re.findall(r"[a-zA-Z0-9\u0900-\u097F._-]+", cleaned.lower())
        meaningful = [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]
        base_terms = meaningful or tokens
        expanded_terms: list[str] = []
        for term in base_terms:
            if term not in expanded_terms:
                expanded_terms.append(term)
            for syn in _CROSS_LINGUAL_SYNONYMS.get(term, ()):
                if syn not in expanded_terms:
                    expanded_terms.append(syn)
        search_terms = expanded_terms

        matched_ids: list[int] = []
        if search_terms:
            fts_expr = " OR ".join(f'"{t}"*' for t in search_terms[:8])
            async with self._db.connection() as conn:
                try:
                    rows = await (
                        await conn.execute(
                            """
                            SELECT m.id
                            FROM memories_fts f
                            JOIN memories m ON m.id = f.rowid
                            WHERE memories_fts MATCH ? AND m.consent_given = 1
                            ORDER BY bm25(memories_fts), m.importance DESC, m.updated_at DESC
                            LIMIT ?;
                            """,
                            (fts_expr, limit),
                        )
                    ).fetchall()
                    matched_ids = [int(r["id"]) for r in rows]
                except Exception:  # noqa: BLE001
                    matched_ids = []

        async with self._db.session() as session:
            if matched_ids:
                stmt = select(MemoryModel).where(MemoryModel.id.in_(matched_ids))
                if category:
                    stmt = stmt.where(MemoryModel.category == MemoryCategory(category).value)
                rows = (await session.execute(stmt)).scalars().all()
                by_id = {m.id: _memory_to_dict(m) for m in rows}
                return [by_id[mid] for mid in matched_ids if mid in by_id]

            # Fallback substring/token LIKE search
            stmt = select(MemoryModel).where(MemoryModel.consent_given == 1)
            if category:
                stmt = stmt.where(MemoryModel.category == MemoryCategory(category).value)
            if search_terms:
                cond = None
                for term in search_terms[:5]:
                    clause = MemoryModel.content.ilike(f"%{term}%") | MemoryModel.keywords.ilike(
                        f"%{term}%"
                    )
                    cond = clause if cond is None else (cond | clause)
                if cond is not None:
                    stmt = stmt.where(cond)
            stmt = stmt.order_by(
                MemoryModel.importance.desc(), MemoryModel.updated_at.desc()
            ).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [_memory_to_dict(m) for m in rows]

    async def update_memory(
        self,
        memory_id: int,
        *,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
    ) -> dict[str, Any] | None:
        """Update an existing memory record and refresh its updated_at timestamp."""
        async with self._db.session() as session:
            async with session.begin():
                entry = await session.get(MemoryModel, memory_id)
                if entry is None:
                    return None
                if content is not None:
                    cleaned = " ".join(content.strip().split())
                    if not cleaned:
                        raise MemoryValidationError("Updated memory content cannot be empty.")
                    entry.content = cleaned
                    entry.keywords = extract_keywords(cleaned)
                if category is not None:
                    entry.category = MemoryCategory(category.lower()).value
                if importance is not None:
                    entry.importance = max(1, min(10, importance))
                entry.updated_at = (
                    await session.execute(select(func.datetime("now")))
                ).scalar_one()
            await session.refresh(entry)
            return _memory_to_dict(entry)

    async def delete_memory(self, memory_id: int) -> bool:
        """Permanently delete a memory record from SQLite (and FTS5 index via trigger)."""
        async with self._db.session() as session:
            async with session.begin():
                entry = await session.get(MemoryModel, memory_id)
                if entry is None:
                    return False
                await session.delete(entry)
            return True
