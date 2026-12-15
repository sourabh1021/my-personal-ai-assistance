"""Session-scoped visual memory, provenance tracking, reference resolution, and consent."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from memory.database import Database
from memory.long_term_memory import LongTermMemory
from vision.documents import DocumentService, DocumentValidationError
from vision.image_understanding import ImageUnderstandingError, ImageUnderstandingService
from vision.screenshot import ScreenshotService, VisionCaptureError

logger = logging.getLogger("jarvis.vision.visual_memory")

VisualSourceType = Literal[
    "screenshot",
    "uploaded_image",
    "document_ocr",
    "object_detection",
    "scene_recognition",
    "webcam_snapshot",
]

VISUAL_ID_RE = re.compile(r"^[a-f0-9-]{8,40}$")
DEFAULT_RETENTION_MINUTES = 120
MAX_VISUAL_SESSION_ITEMS = 25


class VisualMemoryError(ValueError):
    """Raised when a visual context operation or reference resolution fails."""


@dataclass(slots=True)
class VisualReferenceResolution:
    """Result of resolving a natural-language reference ('this image', 'earlier screenshot')."""

    status: Literal["resolved", "ambiguous", "expired", "deleted", "none"]
    item: dict[str, Any] | None = None
    secondary_item: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _format_iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _parse_row(row: Any) -> dict[str, Any]:
    counts: dict[str, int] = {}
    provenance: dict[str, Any] = {}
    try:
        counts = json.loads(row["object_counts_json"] or "{}")
    except json.JSONDecodeError:
        counts = {}
    try:
        provenance = json.loads(row["provenance_json"] or "{}")
    except json.JSONDecodeError:
        provenance = {}

    saved_id = row["saved_memory_id"]
    return {
        "id": str(row["id"]),
        "conversation_id": row["conversation_id"],
        "source_type": str(row["source_type"]),
        "source_ref_id": str(row["source_ref_id"] or ""),
        "title": str(row["title"] or ""),
        "thumbnail_url": str(row["thumbnail_url"] or ""),
        "width": int(row["width"] or 0),
        "height": int(row["height"] or 0),
        "ocr_summary": str(row["ocr_summary"] or ""),
        "ocr_confidence": row["ocr_confidence"],
        "object_summary": str(row["object_summary"] or ""),
        "object_counts": counts,
        "scene_category": str(row["scene_category"] or ""),
        "scene_confidence": row["scene_confidence"],
        "user_question": str(row["user_question"] or ""),
        "analysis_summary": str(row["analysis_summary"] or ""),
        "provenance": provenance,
        "saved_memory_id": int(saved_id) if saved_id is not None else None,
        "is_temporary": True,
        "saved_to_long_term": saved_id is not None,
        "expires_at": str(row["expires_at"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


class VisualMemoryService:
    """Manages SQLite-backed temporary visual context with provenance and explicit consent."""

    def __init__(
        self,
        database: Database,
        long_term_memory: LongTermMemory,
        *,
        screenshot_service: ScreenshotService | None = None,
        image_understanding: ImageUnderstandingService | None = None,
        document_service: DocumentService | None = None,
        retention_minutes: int = DEFAULT_RETENTION_MINUTES,
        max_items: int = MAX_VISUAL_SESSION_ITEMS,
    ) -> None:
        self._db = database
        self._ltm = long_term_memory
        self._screenshots = screenshot_service
        self._images = image_understanding
        self._documents = document_service
        self._retention_minutes = max(1, retention_minutes)
        self._max_items = max(5, max_items)
        # In-memory session tombstones so deleted/expired explanations remain accurate
        self._recent_expired_count = 0
        self._deleted_source_refs: set[str] = set()
        self._last_loss_reason: Literal["none", "deleted", "expired"] = "none"

    async def purge_expired(self, *, now: datetime | None = None) -> int:
        """Remove expired temporary visual context records from SQLite."""
        cutoff = _format_iso(now or _utc_now())
        async with self._db.connection() as conn:
            cursor = await conn.execute(
                "DELETE FROM visual_context_items WHERE expires_at <= ?;",
                (cutoff,),
            )
            await conn.commit()
            removed = int(cursor.rowcount or 0)
            if removed > 0:
                self._recent_expired_count += removed
                self._last_loss_reason = "expired"
            return removed

    def _source_exists(self, source_type: str, source_ref_id: str) -> bool:
        if not source_ref_id:
            return True
        if source_ref_id in self._deleted_source_refs:
            return False
        if source_type == "screenshot" and self._screenshots is not None:
            try:
                self._screenshots.get_record(source_ref_id)
                return True
            except VisionCaptureError:
                return False
        if source_type in {"uploaded_image", "object_detection", "scene_recognition"}:
            if self._images is not None:
                try:
                    self._images.get_record(source_ref_id)
                    return True
                except ImageUnderstandingError:
                    pass
            if self._screenshots is not None:
                try:
                    self._screenshots.get_record(source_ref_id)
                    return True
                except VisionCaptureError:
                    return False
        if source_type == "document_ocr" and self._documents is not None:
            try:
                self._documents.get_record(source_ref_id)
                return True
            except DocumentValidationError:
                return False
        return True

    def get_source_image_bytes(self, item: dict[str, Any]) -> bytes | None:
        """Resolve backing file bytes safely when still present on disk (never webcam)."""
        ref_id = str(item.get("source_ref_id") or "")
        src_type = str(item.get("source_type") or "")
        if not ref_id or ref_id in self._deleted_source_refs:
            return None

        if src_type == "screenshot" and self._screenshots is not None:
            try:
                return self._screenshots.get_image_bytes(ref_id)
            except VisionCaptureError:
                return None

        if self._images is not None:
            try:
                return self._images.get_image_bytes(ref_id)
            except ImageUnderstandingError:
                pass
        if self._screenshots is not None:
            try:
                return self._screenshots.get_image_bytes(ref_id)
            except VisionCaptureError:
                pass
        return None

    async def record_context(
        self,
        *,
        source_type: VisualSourceType,
        source_ref_id: str = "",
        conversation_id: str | None = None,
        title: str = "",
        thumbnail_url: str = "",
        width: int = 0,
        height: int = 0,
        ocr_summary: str = "",
        ocr_confidence: float | None = None,
        object_summary: str = "",
        object_counts: dict[str, int] | None = None,
        scene_category: str = "",
        scene_confidence: float | None = None,
        user_question: str = "",
        analysis_summary: str = "",
        provenance: dict[str, Any] | None = None,
        ttl_minutes: int | None = None,
    ) -> dict[str, Any]:
        """Store or merge lightweight temporary visual metadata for current session."""
        await self.purge_expired()
        now_dt = _utc_now()
        ttl = max(1, ttl_minutes if ttl_minutes is not None else self._retention_minutes)
        now_iso = _format_iso(now_dt)
        exp_iso = _format_iso(now_dt + timedelta(minutes=ttl))

        counts_json = json.dumps(object_counts or {})
        prov_payload = dict(provenance or {})
        if ocr_summary:
            prov_payload["direct_extracted_text"] = True
        if object_summary or object_counts:
            prov_payload["local_object_detection"] = True
        if scene_category:
            prov_payload["local_scene_classification"] = True
        if analysis_summary:
            prov_payload["cloud_ai_interpretation"] = prov_payload.get(
                "cloud_ai_interpretation", True
            )
        prov_json = json.dumps(prov_payload)

        item_id = str(uuid.uuid4())
        async with self._db.connection() as conn:
            # Update latest record in same session if attaching enrichment to same source_ref_id
            existing_id: str | None = None
            if source_ref_id:
                cur = await conn.execute(
                    """
                    SELECT id, ocr_summary, object_summary, scene_category,
                           analysis_summary, object_counts_json, provenance_json
                    FROM visual_context_items
                    WHERE source_ref_id = ?
                      AND (conversation_id IS ? OR ? IS NULL)
                    ORDER BY created_at DESC LIMIT 1;
                    """,
                    (source_ref_id, conversation_id, conversation_id),
                )
                row = await cur.fetchone()
                if row is not None:
                    existing_id = str(row["id"])
                    merged_ocr = ocr_summary or str(row["ocr_summary"] or "")
                    merged_obj = object_summary or str(row["object_summary"] or "")
                    merged_scene = scene_category or str(row["scene_category"] or "")
                    merged_ans = analysis_summary or str(row["analysis_summary"] or "")
                    merged_counts = (
                        counts_json
                        if object_counts
                        else str(row["object_counts_json"] or "{}")
                    )
                    try:
                        prev_prov = json.loads(row["provenance_json"] or "{}")
                    except json.JSONDecodeError:
                        prev_prov = {}
                    prev_prov.update(prov_payload)
                    await conn.execute(
                        """
                        UPDATE visual_context_items
                        SET title = COALESCE(NULLIF(?, ''), title),
                            ocr_summary = ?,
                            ocr_confidence = COALESCE(?, ocr_confidence),
                            object_summary = ?,
                            object_counts_json = ?,
                            scene_category = ?,
                            scene_confidence = COALESCE(?, scene_confidence),
                            user_question = COALESCE(NULLIF(?, ''), user_question),
                            analysis_summary = ?,
                            provenance_json = ?,
                            expires_at = ?,
                            updated_at = ?
                        WHERE id = ?;
                        """,
                        (
                            title,
                            merged_ocr,
                            ocr_confidence,
                            merged_obj,
                            merged_counts,
                            merged_scene,
                            scene_confidence,
                            user_question,
                            merged_ans,
                            json.dumps(prev_prov),
                            exp_iso,
                            now_iso,
                            existing_id,
                        ),
                    )
                    await conn.commit()
                    return await self.get_item(existing_id)  # type: ignore[return-value]

            await conn.execute(
                """
                INSERT INTO visual_context_items (
                    id, conversation_id, source_type, source_ref_id, title,
                    thumbnail_url, width, height, ocr_summary, ocr_confidence,
                    object_summary, object_counts_json, scene_category,
                    scene_confidence, user_question, analysis_summary,
                    provenance_json, expires_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    item_id,
                    conversation_id,
                    source_type,
                    source_ref_id,
                    title[:160],
                    thumbnail_url,
                    width,
                    height,
                    ocr_summary[:3000],
                    ocr_confidence,
                    object_summary[:1000],
                    counts_json,
                    scene_category[:160],
                    scene_confidence,
                    user_question[:600],
                    analysis_summary[:3000],
                    prov_json,
                    exp_iso,
                    now_iso,
                    now_iso,
                ),
            )
            # Keep total session records bounded cleanly
            await conn.execute(
                """
                DELETE FROM visual_context_items
                WHERE id NOT IN (
                    SELECT id FROM visual_context_items
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                );
                """,
                (self._max_items,),
            )
            await conn.commit()

        self._deleted_source_refs.discard(source_ref_id)
        self._last_loss_reason = "none"
        item = await self.get_item(item_id)
        assert item is not None
        return item

    async def get_item(self, item_id: str) -> dict[str, Any] | None:
        if not VISUAL_ID_RE.match(item_id):
            return None
        await self.purge_expired()
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM visual_context_items WHERE id = ?;", (item_id,)
            )
            row = await cur.fetchone()
        if row is None:
            return None
        parsed = _parse_row(row)
        if parsed["source_ref_id"] and not self._source_exists(
            parsed["source_type"], parsed["source_ref_id"]
        ):
            await self.delete_item(parsed["id"])
            return None
        return parsed

    async def list_context(
        self,
        *,
        conversation_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List non-expired visual items newest-first, pruning deleted backing refs."""
        await self.purge_expired()
        async with self._db.connection() as conn:
            if conversation_id:
                cur = await conn.execute(
                    """
                    SELECT * FROM visual_context_items
                    WHERE conversation_id = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (conversation_id, limit),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM visual_context_items
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?;
                    """,
                    (limit,),
                )
            rows = await cur.fetchall()

        valid: list[dict[str, Any]] = []
        stale_ids: list[str] = []
        for row in rows:
            item = _parse_row(row)
            if item["source_ref_id"] and not self._source_exists(
                item["source_type"], item["source_ref_id"]
            ):
                stale_ids.append(item["id"])
                continue
            valid.append(item)

        if stale_ids:
            async with self._db.connection() as conn:
                for sid in stale_ids:
                    await conn.execute(
                        "DELETE FROM visual_context_items WHERE id = ?;", (sid,)
                    )
                await conn.commit()
        return valid

    async def search_context(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search temporary visual session items by keyword across titles and provenance."""
        items = await self.list_context(conversation_id=conversation_id, limit=50)
        tokens = [
            t
            for t in re.findall(r"[a-z0-9]{2,}", query.lower())
            if t not in {"the", "this", "that"}
        ]
        if not tokens:
            return items[:limit]

        scored: list[tuple[int, dict[str, Any]]] = []
        for item in items:
            haystack = " ".join(
                [
                    item["title"],
                    item["source_type"],
                    item["ocr_summary"],
                    item["object_summary"],
                    item["scene_category"],
                    item["user_question"],
                    item["analysis_summary"],
                ]
            ).lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _sc, item in scored[:limit]]

    async def resolve_reference(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
    ) -> VisualReferenceResolution:
        """Resolve deictic references ('this', 'earlier screenshot', 'that diagram') safely."""
        lower = query.lower().strip()
        scoped_items = (
            await self.list_context(conversation_id=conversation_id, limit=25)
            if conversation_id
            else []
        )
        all_items = await self.list_context(conversation_id=None, limit=25)
        items = scoped_items if scoped_items else all_items

        if not items:
            if self._last_loss_reason == "expired" or (
                self._recent_expired_count > 0 and not self._deleted_source_refs
            ):
                return VisualReferenceResolution(
                    status="expired",
                    message=(
                        "Your temporary visual context expired under retention policy. "
                        "Please upload or capture the image again."
                    ),
                )
            if self._last_loss_reason == "deleted" or self._deleted_source_refs:
                return VisualReferenceResolution(
                    status="deleted",
                    message=(
                        "The previously referenced image or document was deleted and is no "
                        "longer available. Please upload or capture a new one."
                    ),
                )
            return VisualReferenceResolution(
                status="none",
                message=(
                    "There is no active image, screenshot, or visual context in this session yet."
                ),
            )

        wants_compare = any(
            kw in lower for kw in ("compare", "changed between", "difference", "vs ", "versus")
        )
        wants_screenshot = "screenshot" in lower or "screen" in lower
        wants_previous = any(kw in lower for kw in ("previous", "earlier", "before", "last"))

        if wants_compare:
            pool = (
                [i for i in items if i["source_type"] == "screenshot"]
                if wants_screenshot
                else items
            )
            if len(pool) < 2:
                return VisualReferenceResolution(
                    status="none",
                    item=pool[0] if pool else None,
                    message=(
                        "At least two recent images or screenshots are needed to compare. "
                        "Please capture or upload another image."
                    ),
                )
            return VisualReferenceResolution(
                status="resolved",
                item=pool[0],
                secondary_item=pool[1],
            )

        if wants_screenshot:
            shots = [i for i in items if i["source_type"] == "screenshot"]
            if not shots:
                return VisualReferenceResolution(
                    status="none",
                    message="No recent screenshot is available in visual memory.",
                )
            if wants_previous and "this" not in lower and len(shots) >= 2:
                return VisualReferenceResolution(
                    status="resolved", item=shots[0], candidates=shots[:3]
                )
            return VisualReferenceResolution(status="resolved", item=shots[0])

        # Specific noun cue (diagram, chart, invoice, photo, object, etc.)
        cue_tokens = [
            tok
            for tok in (
                "diagram",
                "chart",
                "graph",
                "invoice",
                "receipt",
                "table",
                "document",
                "pdf",
                "webcam",
                "snapshot",
            )
            if tok in lower
        ]
        if cue_tokens:
            matches = await self.search_context(
                " ".join(cue_tokens),
                conversation_id=conversation_id if scoped_items else None,
                limit=5,
            )
            if len(matches) == 1:
                return VisualReferenceResolution(status="resolved", item=matches[0])
            if len(matches) >= 2:
                # Require clarification if user asks ambiguously ("earlier") without recency cue
                if "earlier" in lower and "just" not in lower:
                    return VisualReferenceResolution(
                        status="ambiguous",
                        candidates=matches[:3],
                        message=(
                            "I found multiple matching visuals in this session ("
                            + ", ".join(
                                f"{idx + 1}. {m['title'] or m['source_type']}"
                                for idx, m in enumerate(matches[:3])
                            )
                            + "). Which one do you want me to use?"
                        ),
                    )
                return VisualReferenceResolution(status="resolved", item=matches[0])

        # Explicit immediate deictic ("this", "next to", "just showed") -> latest active item
        return VisualReferenceResolution(status="resolved", item=items[0])

    async def link_conversation(self, item_id: str, conversation_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE visual_context_items
                SET conversation_id = ?, updated_at = ?
                WHERE id = ?;
                """,
                (conversation_id, _format_iso(_utc_now()), item_id),
            )
            await conn.commit()
        return await self.get_item(item_id)

    async def save_to_long_term_memory(
        self,
        item_id: str,
        *,
        user_confirmed: bool,
        custom_note: str = "",
        category: str = "fact",
    ) -> dict[str, Any]:
        """Promote one privacy-safe visual summary to LongTermMemory ONLY with explicit consent."""
        if not user_confirmed:
            raise VisualMemoryError(
                "Explicit user confirmation is required before saving visual summaries to "
                "permanent long-term memory."
            )
        item = await self.get_item(item_id)
        if item is None:
            raise VisualMemoryError("Visual context item not found or has already expired.")

        parts: list[str] = []
        label = item["title"] or item["source_type"].replace("_", " ")
        parts.append(f"Visual summary ({label}):")
        if custom_note.strip():
            parts.append(custom_note.strip())
        if item["analysis_summary"]:
            parts.append(item["analysis_summary"][:400])
        elif item["ocr_summary"]:
            parts.append(f"Extracted text: {item['ocr_summary'][:350]}")
        elif item["object_summary"]:
            parts.append(f"Detected objects: {item['object_summary'][:250]}")
        if item["scene_category"]:
            parts.append(f"Scene: {item['scene_category']}.")

        summary_text = " ".join(parts).strip()
        saved_mem = await self._ltm.save_memory(
            summary_text,
            category=category,
            source_conversation_id=item["conversation_id"],
            consent_given=True,
            importance=6,
        )
        mem_id = int(saved_mem["id"])
        async with self._db.connection() as conn:
            await conn.execute(
                """
                UPDATE visual_context_items
                SET saved_memory_id = ?, updated_at = ?
                WHERE id = ?;
                """,
                (mem_id, _format_iso(_utc_now()), item_id),
            )
            await conn.commit()
        updated = await self.get_item(item_id)
        return {"item": updated, "memory": saved_mem}

    async def remove_by_source_ref(self, source_ref_id: str) -> int:
        """Delete visual context references immediately when underlying image/doc is deleted."""
        if not source_ref_id:
            return 0
        self._deleted_source_refs.add(source_ref_id)
        self._last_loss_reason = "deleted"
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM visual_context_items WHERE source_ref_id = ?;",
                (source_ref_id,),
            )
            await conn.commit()
            return int(cur.rowcount or 0)

    async def clear_by_source_types(self, source_types: tuple[str, ...]) -> int:
        """Remove visual memory entries matching cleared storage categories."""
        if not source_types:
            return 0
        placeholders = ", ".join("?" for _ in source_types)
        async with self._db.connection() as conn:
            cur = await conn.execute(
                (
                    "SELECT source_ref_id FROM visual_context_items "
                    f"WHERE source_type IN ({placeholders});"
                ),
                source_types,
            )
            rows = await cur.fetchall()
            for row in rows:
                ref = str(row["source_ref_id"] or "")
                if ref:
                    self._deleted_source_refs.add(ref)
            del_cur = await conn.execute(
                f"DELETE FROM visual_context_items WHERE source_type IN ({placeholders});",
                source_types,
            )
            await conn.commit()
            return int(del_cur.rowcount or 0)

    async def delete_item(self, item_id: str) -> bool:
        if not VISUAL_ID_RE.match(item_id):
            raise VisualMemoryError("Invalid visual context identifier.")
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM visual_context_items WHERE id = ?;", (item_id,)
            )
            await conn.commit()
            return int(cur.rowcount or 0) > 0

    async def clear_session(self, *, conversation_id: str | None = None) -> int:
        """Clear temporary visual context without deleting conversations or long-term memories."""
        async with self._db.connection() as conn:
            if conversation_id:
                cur = await conn.execute(
                    "DELETE FROM visual_context_items WHERE conversation_id = ?;",
                    (conversation_id,),
                )
            else:
                cur = await conn.execute("DELETE FROM visual_context_items;")
            await conn.commit()
            return int(cur.rowcount or 0)

    @staticmethod
    def format_for_prompt(item: dict[str, Any]) -> str:
        """Format provenance-separated visual metadata safely for conversation grounding."""
        lines = [
            "Verified Temporary Visual Session Context (separate observed facts from AI summary):",
            f"- Item ID: {item['id']} | Source: {item['source_type']} | Title: {item['title']}",
            f"- Resolution: {item['width']}x{item['height']} | Timestamp: {item['created_at']}",
        ]
        if item["ocr_summary"]:
            conf_str = (
                f" (confidence {item['ocr_confidence']:.1f}%)"
                if item.get("ocr_confidence") is not None
                else ""
            )
            lines.append(f"- [Directly Extracted OCR Text{conf_str}]: {item['ocr_summary'][:800]}")
        if item["object_summary"] or item.get("object_counts"):
            obj_val = item["object_summary"] or item["object_counts"]
            lines.append(f"- [Locally Detected Objects (YOLOX-S)]: {obj_val}")
        if item["scene_category"]:
            sc_conf = (
                f" ({float(item['scene_confidence']) * 100:.1f}%)"
                if item.get("scene_confidence") is not None
                else ""
            )
            lines.append(
                f"- [Local Scene Prediction (Places365)]{sc_conf}: {item['scene_category']}"
            )
        if item["analysis_summary"]:
            summary_snip = item["analysis_summary"][:900]
            lines.append(
                f"- [Prior Cloud AI Interpretation - NOT raw telemetry]: {summary_snip}"
            )
        return "\n".join(lines)
