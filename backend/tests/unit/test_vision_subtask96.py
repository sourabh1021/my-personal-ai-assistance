"""Unit tests for Phase 9 Subtask 9.6: Visual Memory & Contextual Analysis."""

from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import PermissionDeniedError, build_default_tool_registry
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory
from memory.retrieval import MemoryRetriever
from security.audit_log import AuditLogger
from security.permissions import PermissionManager
from vision.image_understanding import ImageUnderstandingService
from vision.vision_provider import VisionProvider
from vision.visual_memory import VisualMemoryError, VisualMemoryService


def _make_png(
    width: int = 120,
    height: int = 90,
    color: tuple[int, int, int] = (40, 120, 200),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_migration_v3_and_visual_memory_ttl_and_deletion_sync(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "jarvis_96.db")
        first = await run_migrations(db)
        assert 3 in first
        assert await run_migrations(db) == []

        ltm = LongTermMemory(db)
        vp = VisionProvider(api_key="")
        img_svc = ImageUnderstandingService(tmp_path / "captures", vp)
        vm = VisualMemoryService(db, ltm, image_understanding=img_svc, retention_minutes=60)

        rec = img_svc.store_upload(
            filename="desk.png", content_type="image/png", raw_bytes=_make_png()
        )
        item = await vm.record_context(
            source_type="uploaded_image",
            source_ref_id=rec.id,
            title="desk.png",
            width=120,
            height=90,
            object_summary="1 laptop, 1 cup",
            object_counts={"laptop": 1, "cup": 1},
            analysis_summary="Laptop beside white ceramic coffee cup.",
        )
        assert item["is_temporary"] is True
        assert item["saved_to_long_term"] is False

        # Deleting the underlying image immediately invalidates visual memory item
        assert img_svc.delete_image(rec.id) is True
        await vm.remove_by_source_ref(rec.id)
        assert await vm.get_item(item["id"]) is None
        res_del = await vm.resolve_reference("What was in that image?")
        assert res_del.status == "deleted"

        # Expired temporary items are purged honestly
        temp_item = await vm.record_context(
            source_type="screenshot",
            title="Old Screenshot",
            analysis_summary="Desktop window",
        )
        past = (datetime.now(UTC) - timedelta(hours=3)).isoformat(timespec="seconds")
        async with db.connection() as conn:
            await conn.execute(
                "UPDATE visual_context_items SET expires_at = ? WHERE id = ?;",
                (past, temp_item["id"]),
            )
            await conn.commit()

        res_exp = await vm.resolve_reference("Explain this screenshot")
        assert res_exp.status == "expired"
        await db.dispose()

    asyncio.run(_run())


def test_visual_reference_resolution_ambiguity_and_compare(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "jarvis_96_ref.db")
        await run_migrations(db)
        ltm = LongTermMemory(db)
        vm = VisualMemoryService(db, ltm)

        cstore = ConversationMemory(db)
        conv = await cstore.create_conversation("Architecture discussion")
        conv_id = conv["id"]

        d1 = await vm.record_context(
            source_type="uploaded_image",
            source_ref_id="ref-1",
            conversation_id=conv_id,
            title="architecture_diagram_v1.png",
            analysis_summary="Service diagram showing API gateway.",
        )
        d2 = await vm.record_context(
            source_type="uploaded_image",
            source_ref_id="ref-2",
            conversation_id=conv_id,
            title="network_diagram_v2.png",
            analysis_summary="Updated architecture diagram with Redis cache.",
        )

        ambiguous = await vm.resolve_reference(
            "Explain the earlier diagram", conversation_id=conv_id
        )
        assert ambiguous.status == "ambiguous"
        assert len(ambiguous.candidates) == 2

        latest = await vm.resolve_reference(
            "Explain the diagram I just showed you", conversation_id=conv_id
        )
        assert latest.status == "resolved"
        assert latest.item is not None
        assert latest.item["id"] == d2["id"]

        cmp_res = await vm.resolve_reference("Compare these two images", conversation_id=conv_id)
        assert cmp_res.status == "resolved"
        assert cmp_res.item is not None and cmp_res.secondary_item is not None
        assert {cmp_res.item["id"], cmp_res.secondary_item["id"]} == {d1["id"], d2["id"]}
        await db.dispose()

    asyncio.run(_run())


def test_visual_memory_consent_promotion_and_session_clear_safety(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "jarvis_96_consent.db")
        await run_migrations(db)
        cstore = ConversationMemory(db)
        ltm = LongTermMemory(db)
        vm = VisualMemoryService(db, ltm)

        conv = await cstore.create_conversation("Receipt check")
        await cstore.add_message(conv["id"], "user", "Check this receipt.")
        item = await vm.record_context(
            source_type="document_ocr",
            source_ref_id="doc-11",
            conversation_id=conv["id"],
            title="receipt.png",
            ocr_summary="Total Due: $42.50 | Acme Hardware",
            ocr_confidence=94.0,
            analysis_summary="Hardware purchase receipt for $42.50.",
        )

        # Rejected without explicit consent
        with pytest.raises(VisualMemoryError):
            await vm.save_to_long_term_memory(item["id"], user_confirmed=False)
        assert await ltm.list_memories() == []

        # Succeeds only when user_confirmed=True and stores text summary only
        promoted = await vm.save_to_long_term_memory(
            item["id"],
            user_confirmed=True,
            custom_note="March supplies invoice",
            category="fact",
        )
        assert promoted["item"]["saved_to_long_term"] is True
        saved_all = await ltm.list_memories()
        assert len(saved_all) == 1
        assert "March supplies invoice" in saved_all[0]["content"]
        assert "captures" not in saved_all[0]["content"].lower()

        # Clearing visual session preserves conversations & long-term memory
        cleared = await vm.clear_session()
        assert cleared == 1
        assert await vm.list_context() == []
        assert len(await cstore.list_messages(conv["id"])) == 1
        assert len(await ltm.list_memories()) == 1
        await db.dispose()

    asyncio.run(_run())


def test_intent_recognizer_and_tool_registry_visual_memory(tmp_path: Path) -> None:
    recognizer = IntentRecognizer()

    async def _run() -> None:
        assert (
            await recognizer.recognize("What was in the previous screenshot?")
        ).intent == IntentType.VISUAL_CONTEXT_RETRIEVE
        assert (
            await recognizer.recognize("Search visual memory for receipt")
        ).intent == IntentType.VISUAL_CONTEXT_SEARCH
        assert (
            await recognizer.recognize("Compare this with the previous screenshot")
        ).intent == IntentType.VISUAL_CONTEXT_COMPARE
        assert (
            await recognizer.recognize("Save this visual summary to long-term memory")
        ).intent == IntentType.VISUAL_MEMORY_SAVE
        assert (
            await recognizer.recognize("Clear visual memory")
        ).intent == IntentType.VISUAL_MEMORY_CLEAR

        db = Database(tmp_path / "jarvis_96_tools.db")
        await run_migrations(db)
        ltm = LongTermMemory(db)
        vm = VisualMemoryService(db, ltm)
        await vm.record_context(
            source_type="screenshot",
            source_ref_id="shot-1",
            title="IDE Error Window",
            ocr_summary="TypeError: unsupported operand",
        )

        perms = PermissionManager()
        audit = AuditLogger(db)
        registry = build_default_tool_registry(
            perms, audit, long_term_memory=ltm, visual_memory=vm
        )

        got = await registry.execute(
            "visual_context_retrieve", {"query": "previous screenshot"}, user_confirmed=False
        )
        assert got.success is True
        assert "IDE Error Window" in got.message

        found = await registry.execute(
            "visual_context_search", {"query": "TypeError"}, user_confirmed=False
        )
        assert found.success is True
        assert found.data["count"] == 1

        with pytest.raises(PermissionDeniedError):
            await registry.execute(
                "visual_memory_save", {"user_confirmed": True}, user_confirmed=False
            )

        saved = await registry.execute(
            "visual_memory_save", {"user_confirmed": True}, user_confirmed=True
        )
        assert saved.success is True

        cleared = await registry.execute("visual_memory_clear", {}, user_confirmed=False)
        assert cleared.success is True
        assert cleared.data["cleared"] == 1
        await db.dispose()

    asyncio.run(_run())


def test_conversation_engine_visual_followup_with_provenance(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "jarvis_96_conv.db")
        await run_migrations(db)
        cstore = ConversationMemory(db)
        ltm = LongTermMemory(db)
        vm = VisualMemoryService(db, ltm)

        captured_prompts: list[str] = []

        class _FakeGroq(GroqClient):
            @property
            def is_configured(self) -> bool:
                return True

            async def chat_completion(self, messages, *, temperature=0.35, max_tokens=700):
                for m in messages:
                    captured_prompts.append(str(m.get("content", "")))
                return "Based on the scene summary, the notebook sits beside the laptop.", "mock"

        groq = _FakeGroq(api_key="gsk_fake_test")
        perms = PermissionManager()
        registry = build_default_tool_registry(
            perms, AuditLogger(db), long_term_memory=ltm, visual_memory=vm
        )
        event_bus = EventBus()
        engine = ConversationEngine(
            groq_client=groq,
            intent_recognizer=IntentRecognizer(),
            planner=ActionPlanner(registry),
            tool_registry=registry,
            response_generator=ResponseGenerator(),
            conversations=cstore,
            state_machine=AssistantStateMachine(event_bus),
            event_bus=event_bus,
            memory_retriever=MemoryRetriever(ltm),
            visual_memory=vm,
            permissions=perms,
        )

        conv = await cstore.create_conversation("Desk QA")
        await vm.record_context(
            source_type="object_detection",
            source_ref_id="det-1",
            conversation_id=conv["id"],
            title="desk_photo.png",
            object_summary="1 laptop, 1 book",
            object_counts={"laptop": 1, "book": 1},
            ocr_summary="Sprint Notes",
            analysis_summary="A blue notebook is resting right beside a silver laptop.",
        )

        turn = await engine.process_user_message(
            "What is next to the laptop in this image?",
            conversation_id=conv["id"],
        )
        assert "notebook" in str(turn.assistant_message.get("content", "")).lower()
        joined = "\n".join(captured_prompts)
        assert "[Directly Extracted OCR Text]" in joined
        assert "[Locally Detected Objects (YOLOX-S)]" in joined
        assert "[Prior Cloud AI Interpretation" in joined
        await db.dispose()

    asyncio.run(_run())
