"""Unit tests for Phase 9 Subtask 9.7: Voice-Controlled Vision Integration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import ToolOutput, build_default_tool_registry
from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory
from memory.retrieval import MemoryRetriever
from security.audit_log import AuditLogger
from security.permissions import PermissionManager
from vision.document_qa import DocumentAnalyzer
from vision.documents import DocumentService
from vision.object_detection import ObjectDetectionService
from vision.ocr import OcrService
from vision.screenshot import MonitorBounds, ScreenshotService
from vision.vision_provider import VisionProvider
from vision.visual_memory import VisualMemoryService


def _png_image(w: int = 200, h: int = 120) -> Image.Image:
    return Image.new("RGB", (w, h), (40, 80, 140))


@pytest.mark.parametrize(
    ("utterance", "expected_intent"),
    [
        ("Jarvis, look at my screen.", IntentType.IMAGE_ANALYSIS),
        ("Take a screenshot and explain what is open.", IntentType.IMAGE_ANALYSIS),
        ("Read the text on my screen.", IntentType.OCR),
        ("Read the visible text.", IntentType.OCR),
        ("Extract text from this image.", IntentType.OCR),
        ("What is this image showing?", IntentType.IMAGE_QUESTION_ANSWER),
        ("Detect the objects in this picture.", IntentType.OBJECT_DETECT),
        ("How many objects are visible?", IntentType.OBJECT_DETECT),
        ("How many people are visible?", IntentType.OBJECT_COUNT),
        ("How many faces are visible?", IntentType.FACE_DETECT),
        ("Explain this chart.", IntentType.IMAGE_DESCRIBE),
        ("Read this document and summarize it.", IntentType.DOCUMENT_ANALYZE),
        ("What is the total amount in this invoice?", IntentType.DOCUMENT_ANALYZE),
        ("Compare this screenshot with the previous one.", IntentType.VISUAL_CONTEXT_COMPARE),
        ("What was in the image I showed you earlier?", IntentType.VISUAL_CONTEXT_RETRIEVE),
        ("What did I show you earlier?", IntentType.VISUAL_CONTEXT_RETRIEVE),
        ("Remember this visual summary.", IntentType.VISUAL_MEMORY_SAVE),
        ("Clear visual memory.", IntentType.VISUAL_MEMORY_CLEAR),
        ("Start webcam.", IntentType.CAMERA),
        ("Stop webcam.", IntentType.WEBCAM_STOP),
        ("What is quantum computing?", IntentType.CHAT),
        ("Explain Python decorators.", IntentType.CHAT),
    ],
)
def test_voice_to_vision_intent_classification_all_commands(
    utterance: str, expected_intent: IntentType
) -> None:
    async def _run() -> None:
        res = await IntentRecognizer().recognize(utterance)
        assert res.intent == expected_intent

    asyncio.run(_run())


def test_tts_concise_spoken_summary_avoids_raw_ocr_and_technical_dumps() -> None:
    rg = ResponseGenerator()

    ocr_out = ToolOutput(
        success=True,
        implemented=True,
        message="Extracted 80 words (avg confidence 91.2%): LINE1 " + ("word " * 120),
        data={"ocr": {"word_count": 80, "text": "Invoice #1042 Total $55.00 " + ("extra " * 60)}},
    )
    spoken_ocr = rg.to_spoken_summary("ocr_extract", ocr_out)
    assert "extracted 80 words" in spoken_ocr.lower()
    assert len(spoken_ocr) < 320
    assert "91.2%" not in spoken_ocr

    det_out = ToolOutput(
        success=True,
        implemented=True,
        message="Detected 3 objects using yolox_s on DmlExecutionProvider (42.1 ms)...",
        data={"total_count": 3, "counts_by_class": {"person": 1, "laptop": 1, "cup": 1}},
    )
    spoken_det = rg.to_spoken_summary("object_detect", det_out)
    assert "DmlExecutionProvider" not in spoken_det
    assert "1 cup" in spoken_det and "1 laptop" in spoken_det and "1 person" in spoken_det

    doc_out = ToolOutput(
        success=True,
        implemented=True,
        message=(
            "### Observed Extracted Content\n"
            "- **Total**: `$120.00` (Page 1)\n"
            "### AI Interpretation & Summary\n"
            "The invoice is paid in full."
        ),
        data={},
    )
    spoken_doc = rg.to_spoken_summary("document_analyze", doc_out)
    assert "**" not in spoken_doc
    assert "#" not in spoken_doc
    assert "invoice is paid in full" in spoken_doc.lower()

    mem_out = ToolOutput(
        success=True,
        implemented=True,
        message="Verified Temporary Visual Session Context | Item ID: 1234-5678",
        data={
            "item": {
                "title": "desk.png",
                "source_type": "object_detection",
                "object_summary": "1 laptop, 1 cup",
                "scene_category": "Home Office",
            }
        },
    )
    spoken_mem = rg.to_spoken_summary("visual_context_retrieve", mem_out)
    assert "Item ID" not in spoken_mem
    assert "desk.png" in spoken_mem
    assert "1 laptop, 1 cup" in spoken_mem


def test_voice_to_vision_conversation_permissions_confirmation_and_events(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "jarvis_97.db")
        await run_migrations(db)
        cstore = ConversationMemory(db)
        ltm = LongTermMemory(db)
        bus = EventBus()
        events: list[tuple[str, dict]] = []

        class _FakeGroq(GroqClient):
            @property
            def is_configured(self) -> bool:
                return True

        fake_sdk = SimpleNamespace(
            models=SimpleNamespace(
                list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen/qwen3.8-27b")])
            ),
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content="VS Code is open showing an ImportError."
                                )
                            )
                        ]
                    )
                )
            ),
        )
        vp = VisionProvider(
            api_key="gsk_test_97",
            preferred_model="qwen/qwen3.8-27b",
            client_factory=lambda **_: fake_sdk,
        )
        vp._verified = True  # noqa: SLF001
        vp._active_model = "qwen/qwen3.8-27b"  # noqa: SLF001

        capture_calls: list[str] = []
        raw_shot = _png_image()

        def _fake_grab(_l: int, _t: int, _w: int, _h: int) -> Image.Image:
            capture_calls.append("grab")
            return raw_shot.copy()

        shot_svc = ScreenshotService(
            tmp_path / "captures",
            grabber=_fake_grab,
            monitors_fn=lambda: [MonitorBounds(1, 0, 0, 200, 120, False)],
        )
        ocr_svc = OcrService(tesseract_cmd=None)
        doc_svc = DocumentService(tmp_path / "captures", ocr_svc)
        groq = _FakeGroq(api_key="gsk_test_97")
        doc_qa = DocumentAnalyzer(groq)
        obj_det = ObjectDetectionService(tmp_path / "captures", tmp_path / "missing_models")
        vm = VisualMemoryService(db, ltm, screenshot_service=shot_svc, document_service=doc_svc)

        perms = PermissionManager()
        registry = build_default_tool_registry(
            perms,
            AuditLogger(db),
            long_term_memory=ltm,
            screenshot_service=shot_svc,
            vision_provider=vp,
            ocr_service=ocr_svc,
            document_service=doc_svc,
            document_analyzer=doc_qa,
            object_detector=obj_det,
            visual_memory=vm,
        )

        engine = ConversationEngine(
            groq_client=groq,
            intent_recognizer=IntentRecognizer(groq),
            planner=ActionPlanner(registry),
            tool_registry=registry,
            response_generator=ResponseGenerator(),
            conversations=cstore,
            state_machine=AssistantStateMachine(bus),
            event_bus=bus,
            memory_retriever=MemoryRetriever(ltm),
            visual_memory=vm,
            permissions=perms,
        )

        async def _collect() -> None:
            async for ev in bus.subscribe():
                events.append((ev.type, ev.payload))

        sub_task = asyncio.create_task(_collect())
        await asyncio.sleep(0)

        try:
            # 1. Unconfirmed voice screen analysis asks permission cleanly without capturing screen
            turn1 = await engine.process_user_message(
                "Jarvis, look at my screen.", input_mode="voice"
            )
            await asyncio.sleep(0)
            assert capture_calls == []
            assert turn1.error_code == "permission_denied"
            assert "requires your confirmation" in turn1.spoken_text.lower()
            assert any(t == "vision.permission_required" for t, _ in events)

            # 2. Saying 'confirm' runs pending screen analysis once and records visual memory
            events.clear()
            turn2 = await engine.process_user_message(
                "confirm", conversation_id=turn1.conversation_id, input_mode="voice"
            )
            await asyncio.sleep(0)
            assert len(capture_calls) == 1
            assert "VS Code is open" in turn2.spoken_text
            assert any(
                t == "vision.operation_status" and p.get("active") is True for t, p in events
            )
            assert any(t == "voice.vision_transcript" for t, _ in events)

            # 3. Follow-up screen question reuses the captured screenshot instead of capturing again
            turn3 = await engine.process_user_message(
                "Explain this error.",
                conversation_id=turn1.conversation_id,
                input_mode="voice",
                user_confirmed=True,
            )
            assert len(capture_calls) == 1  # No duplicate capture!
            assert "VS Code" in turn3.spoken_text

            # 4. Missing document request guides user honestly rather than fabricating content
            turn4 = await engine.process_user_message(
                "Read this document and summarize it.",
                conversation_id=turn1.conversation_id,
                input_mode="voice",
                user_confirmed=True,
            )
            assert "no document or pdf" in turn4.spoken_text.lower()
        finally:
            sub_task.cancel()
            await db.dispose()

    asyncio.run(_run())


def test_voice_manager_interrupt_stops_speaking_cleanly(tmp_path: Path) -> None:
    from voice.voice_manager import VoiceManager

    bus = EventBus()
    sm = AssistantStateMachine(bus)
    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path / "missing_vosk",
        enable_f5_tts=False,
    )
    vm.interrupt_speech(reason="voice.barge_in")
    assert vm.status()["is_speaking"] is False
    assert sm.state in {AssistantState.IDLE, AssistantState.INTERRUPTED}
