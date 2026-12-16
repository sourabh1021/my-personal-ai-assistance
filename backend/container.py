"""Shared dependency container initialized during FastAPI lifespan."""

import asyncio
import logging
from dataclasses import dataclass

from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentResult, IntentType
from ai_engine.language_manager import LanguageManager, analyze_utterance_language
from ai_engine.model_config import resolve_chat_model_config
from ai_engine.planner import ActionPlanner, PlanValidationError, build_command_representation
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import ToolRegistry, build_default_tool_registry
from automation.app_launcher import AppLauncher
from automation.browser import BrowserAutomation
from automation.file_manager import FileManager
from automation.media_control import MediaController
from automation.platform_registry import PlatformRegistry
from automation.system import SystemControlManager
from config import Settings
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory
from memory.retrieval import MemoryRetriever
from productivity.manager import ProductivityManager
from security.audit_log import AuditLogger
from security.permissions import PermissionManager, RiskLevel
from vision.document_qa import DocumentAnalyzer
from vision.documents import DocumentService
from vision.face_detection import FaceDetectionService
from vision.image_understanding import ImageUnderstandingService
from vision.object_detection import ObjectDetectionService
from vision.ocr import OcrService
from vision.scene_recognition import SceneRecognitionService
from vision.screenshot import ScreenshotService
from vision.vision_provider import VisionProvider
from vision.visual_memory import VisualMemoryService
from vision.webcam import WebcamService
from voice.voice_manager import VoiceManager


@dataclass(slots=True)
class AppContainer:
    """Holds initialized backend services."""

    settings: Settings
    event_bus: EventBus
    state_machine: AssistantStateMachine
    database: Database
    conversations: ConversationMemory
    long_term_memory: LongTermMemory
    memory_retriever: MemoryRetriever
    permissions: PermissionManager
    audit_logger: AuditLogger
    platform_registry: PlatformRegistry
    app_launcher: AppLauncher
    browser_automation: BrowserAutomation
    file_manager: FileManager
    media_controller: MediaController
    system_manager: SystemControlManager
    screenshot_service: ScreenshotService
    vision_provider: VisionProvider
    ocr_service: OcrService
    document_service: DocumentService
    document_analyzer: DocumentAnalyzer
    image_understanding: ImageUnderstandingService
    object_detector: ObjectDetectionService
    scene_recognizer: SceneRecognitionService
    face_detector: FaceDetectionService
    webcam_service: WebcamService
    visual_memory: VisualMemoryService
    productivity: ProductivityManager
    tool_registry: ToolRegistry
    groq_client: GroqClient
    language_manager: LanguageManager
    intent_recognizer: IntentRecognizer
    action_planner: ActionPlanner
    conversation_engine: ConversationEngine
    voice_manager: VoiceManager
    cloud_verify_task: asyncio.Task[None] | None = None

    async def shutdown_background_tasks(self) -> None:
        """Cancel and await any background startup verification tasks cleanly."""
        task = self.cloud_verify_task
        self.cloud_verify_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)
        if name not in {"image_understanding", "screenshot_service", "document_service"}:
            return
        try:
            vm = object.__getattribute__(self, "visual_memory")
        except AttributeError:
            return
        if name == "image_understanding":
            vm._images = value
        elif name == "screenshot_service":
            vm._screenshots = value
        elif name == "document_service":
            vm._documents = value


async def build_container(
    settings: Settings,
    *,
    groq_client_override: GroqClient | None = None,
    voice_manager_override: VoiceManager | None = None,
) -> AppContainer:
    """Create runtime folders, run migrations, and instantiate services."""
    settings.ensure_directories()
    database = Database(settings.db_path)
    await run_migrations(database)

    event_bus = EventBus()
    state_machine = AssistantStateMachine(event_bus)
    conversations = ConversationMemory(database)
    long_term_memory = LongTermMemory(database)
    memory_retriever = MemoryRetriever(long_term_memory)
    permissions = PermissionManager()
    audit_logger = AuditLogger(database)
    platform_registry = PlatformRegistry(custom_file=settings.db_path.parent / "platforms.json")
    app_launcher = AppLauncher()
    browser_automation = BrowserAutomation(platform_registry=platform_registry)
    file_manager = FileManager()
    media_controller = MediaController(browser=browser_automation)
    screenshot_service = ScreenshotService(settings.captures_dir)
    vision_provider = VisionProvider(
        api_key="" if settings.env == "test" else settings.groq_api_key,
        preferred_model=settings.vision_model,
    )
    ocr_service = OcrService(settings.resolved_tesseract_cmd)
    document_service = DocumentService(settings.captures_dir, ocr_service)
    image_understanding = ImageUnderstandingService(settings.captures_dir, vision_provider)
    object_detector = ObjectDetectionService(
        settings.captures_dir,
        settings.vision_models_dir,
        default_device=settings.detection_device,
    )
    scene_recognizer = SceneRecognitionService(
        settings.vision_models_dir,
        default_device=settings.detection_device,
    )
    face_detector = FaceDetectionService(
        settings.vision_models_dir,
        default_device=settings.detection_device,
    )
    webcam_service = WebcamService(face_detector)
    webcam_service.bind_loop(asyncio.get_running_loop())
    visual_memory = VisualMemoryService(
        database=database,
        long_term_memory=long_term_memory,
        screenshot_service=screenshot_service,
        image_understanding=image_understanding,
        document_service=document_service,
    )
    persisted_primary = await database.get_user_setting("groq_model", None)
    persisted_fallback = await database.get_user_setting("groq_fallback_model", None)
    resolved_models = resolve_chat_model_config(
        persisted_primary=str(persisted_primary) if persisted_primary else None,
        persisted_fallback=str(persisted_fallback) if persisted_fallback else None,
        env_primary=settings.groq_model,
        env_fallback=settings.groq_fallback_model,
    )
    migration_notices = list(
        dict.fromkeys([*settings.model_migration_notices, *resolved_models.migrations])
    )
    if resolved_models.persisted_primary_needs_migration:
        await database.set_user_setting("groq_model", resolved_models.primary_model)
    if resolved_models.persisted_fallback_needs_migration:
        await database.set_user_setting("groq_fallback_model", resolved_models.fallback_model)
    if migration_notices:
        container_logger = logging.getLogger("jarvis.container")
        for notice in migration_notices:
            container_logger.warning("%s", notice)

    groq_client = groq_client_override or GroqClient(
        api_key=settings.groq_api_key,
        preferred_model=resolved_models.primary_model,
        fallback_model=resolved_models.fallback_model,
        migration_notices=migration_notices,
    )
    document_analyzer = DocumentAnalyzer(groq_client)
    system_manager = SystemControlManager(media_controller=media_controller)
    productivity = ProductivityManager(
        database=database,
        event_bus=event_bus,
        long_term_memory=long_term_memory,
        state_machine=state_machine,
    )

    tool_registry = build_default_tool_registry(
        permissions,
        audit_logger,
        long_term_memory=long_term_memory,
        app_launcher=app_launcher,
        browser_automation=browser_automation,
        file_manager=file_manager,
        media_controller=media_controller,
        screenshot_service=screenshot_service,
        vision_provider=vision_provider,
        ocr_service=ocr_service,
        document_service=document_service,
        document_analyzer=document_analyzer,
        image_understanding=image_understanding,
        object_detector=object_detector,
        scene_recognizer=scene_recognizer,
        webcam_service=webcam_service,
        visual_memory=visual_memory,
        system_manager=system_manager,
        productivity_manager=productivity,
    )

    persisted_lang_pref = await database.get_user_setting(
        "language_preference", settings.language_preference
    )
    language_manager = LanguageManager(
        preference=str(persisted_lang_pref or settings.language_preference)  # type: ignore[arg-type]
    )
    intent_recognizer = IntentRecognizer(
        groq_client,
        platform_registry=platform_registry,
        app_launcher=app_launcher,
    )
    action_planner = ActionPlanner(tool_registry)
    conversation_engine = ConversationEngine(
        groq_client=groq_client,
        intent_recognizer=intent_recognizer,
        planner=action_planner,
        tool_registry=tool_registry,
        response_generator=ResponseGenerator(),
        conversations=conversations,
        state_machine=state_machine,
        event_bus=event_bus,
        memory_retriever=memory_retriever,
        media_controller=media_controller,
        visual_memory=visual_memory,
        image_understanding=image_understanding,
        permissions=permissions,
        language_manager=language_manager,
    )

    persisted_auto_greeting = await database.get_user_setting(
        "auto_startup_greeting", settings.auto_startup_greeting
    )
    persisted_vocab = await database.get_user_setting("custom_vocabulary", [])
    env_vocab = [v.strip() for v in settings.stt_custom_vocabulary_raw.split(",") if v.strip()]
    merged_vocab = list(dict.fromkeys([*(persisted_vocab or []), *env_vocab]))

    voice_manager = voice_manager_override or VoiceManager(
        event_bus=event_bus,
        state_machine=state_machine,
        vosk_model_dir=settings.vosk_model_dir,
        wake_word=settings.wake_word,
        sensitivity=settings.wake_sensitivity,
        conversation_timeout=settings.conversation_timeout,
        device_index=settings.voice_device_index,
        tts_rate=settings.tts_rate,
        tts_volume=settings.tts_volume,
        tts_voice=settings.tts_voice,
        tts_provider="sapi5" if settings.env == "test" else settings.tts_provider,
        tts_output_device_index=settings.tts_output_device_index,
        enable_f5_tts=settings.env != "test",
        groq_api_key="" if settings.env == "test" else settings.groq_api_key,
        stt_primary_model=settings.stt_primary_model,
        stt_secondary_model=settings.stt_secondary_model,
        stt_language=(
            language_manager.preference
            if settings.stt_language == "auto"
            else settings.stt_language
        ),
        language_manager=language_manager,
        vad_model_path=settings.vad_model_path,
        vad_threshold=settings.vad_threshold,
        vad_pre_roll_ms=settings.vad_pre_roll_ms,
        vad_post_roll_ms=settings.vad_post_roll_ms,
        vad_min_speech_ms=settings.vad_min_speech_ms,
        vad_short_silence_ms=settings.vad_short_silence_ms,
        vad_long_silence_ms=settings.vad_long_silence_ms,
        auto_startup_greeting=bool(persisted_auto_greeting),
        auto_listen_after_greeting=(settings.env != "test"),
        custom_vocabulary=merged_vocab,
        defer_audio_models=(settings.env != "test"),
    )
    import os

    launch_id = os.environ.get("JARVIS_APP_LAUNCH_ID", "").strip()
    if launch_id:
        last_greeted = await database.get_user_setting("last_greeted_launch_id", "")
        if last_greeted == launch_id:
            voice_manager.mark_session_greeted(launch_id)

    async def handle_voice_command(transcript: str) -> str:
        turn = await conversation_engine.process_user_message(
            transcript,
            input_mode="voice",
            stt_detected_language=voice_manager.last_detected_language,
            stt_confidence=voice_manager.last_language_confidence,
            stt_is_code_switched=voice_manager.last_is_code_switched,
            stt_uncertain=voice_manager.last_stt_uncertain,
            stt_transcript_candidates=voice_manager.last_stt_candidates or None,
            stt_audio_quality_ok=voice_manager.last_stt_audio_quality_ok,
            stt_reliability=voice_manager.last_stt_reliability,
        )
        voice_manager.record_turn_diagnostics(
            intent=turn.intent.intent.value,
            target=turn.target_extracted,
            planned_action=turn.plan.actions[0].tool_name if turn.plan.actions else None,
            execution_result=turn.action_status,
            error_category=turn.error_category,
            timings=turn.timings,
        )
        return turn.spoken_text or str(turn.assistant_message.get("content", ""))

    async def handle_voice_command_streamed(transcript: str, on_first_token, on_sentence) -> str:
        turn = await conversation_engine.process_user_message(
            transcript,
            input_mode="voice",
            stt_detected_language=voice_manager.last_detected_language,
            stt_confidence=voice_manager.last_language_confidence,
            stt_is_code_switched=voice_manager.last_is_code_switched,
            stt_uncertain=voice_manager.last_stt_uncertain,
            stt_transcript_candidates=voice_manager.last_stt_candidates or None,
            stt_audio_quality_ok=voice_manager.last_stt_audio_quality_ok,
            stt_reliability=voice_manager.last_stt_reliability,
            on_first_token=on_first_token,
            on_sentence=on_sentence,
        )
        voice_manager.record_turn_diagnostics(
            intent=turn.intent.intent.value,
            target=turn.target_extracted,
            planned_action=turn.plan.actions[0].tool_name if turn.plan.actions else None,
            execution_result=turn.action_status,
            error_category=turn.error_category,
            timings=turn.timings,
        )
        return turn.spoken_text or str(turn.assistant_message.get("content", ""))

    def preview_mic_test_transcript(
        transcript: str, stt_meta: dict[str, object]
    ) -> dict[str, object]:
        lang_res = analyze_utterance_language(
            transcript,
            stt_detected_language=(
                str(stt_meta["detected_language"]) if stt_meta.get("detected_language") else None
            ),
            stt_is_code_switched=bool(stt_meta.get("is_code_switched")),
        )
        intent_res = intent_recognizer.classify_by_rules(transcript)
        if intent_res is None:
            intent_res = IntentResult(
                intent=IntentType.CHAT,
                confidence=0.85,
                parameters={"topic": transcript},
                source="fallback",
            )
        try:
            plan = action_planner.build_plan(intent_res)
        except PlanValidationError:
            plan = action_planner.build_plan(
                IntentResult(
                    intent=IntentType.CHAT, confidence=0.5, parameters={}, source="fallback"
                )
            )
        tool_spec = (
            tool_registry.get(plan.actions[0].tool_name)
            if (plan.mode == "action" and plan.actions)
            else None
        )
        confirm_req = bool(
            tool_spec is not None
            and tool_spec.risk_level in {RiskLevel.SENSITIVE, RiskLevel.CRITICAL}
        )
        raw_cands = stt_meta.get("transcript_candidates")
        cands = list(raw_cands) if isinstance(raw_cands, list) else None
        cmd_repr = build_command_representation(
            intent_res,
            plan,
            language=lang_res.detected_language,
            audio_quality_ok=bool(stt_meta.get("audio_quality_ok", True)),
            transcription_reliability=str(stt_meta.get("reliability") or "high"),
            transcript_candidates=cands,
            confirmation_required=confirm_req,
        )
        return {
            "detected_language": lang_res.detected_language,
            "detected_intent": cmd_repr.intent,
            "identified_target": cmd_repr.target,
            "parameters": cmd_repr.parameters,
            "planned_action": cmd_repr.action or "chat",
            "safe_to_execute": bool(
                cmd_repr.confidence_assessment.overall_actionable
                and not cmd_repr.confirmation_required
            ),
            "confirmation_required": cmd_repr.confirmation_required,
            "uncertainty_reason": cmd_repr.confidence_assessment.uncertainty_reason,
        }

    voice_manager.bind_loop(asyncio.get_running_loop())
    voice_manager.set_command_callback(handle_voice_command)
    voice_manager.set_stream_command_callback(handle_voice_command_streamed)
    voice_manager.set_mic_test_preview_callback(preview_mic_test_transcript)

    if settings.voice_auto_start and settings.env != "test":
        loop = asyncio.get_running_loop()
        voice_manager.start(loop, continuous=False)

    voice_manager.mark_backend_ready()
    await productivity.start()

    async def _verify_cloud_providers_bg() -> None:
        if groq_client.is_configured:
            try:
                await groq_client.verify_models()
            except Exception as exc:  # noqa: BLE001
                logging.getLogger("jarvis.startup").debug("Groq startup verify failed: %s", exc)
        if vision_provider.is_configured:
            try:
                await vision_provider.verify()
            except Exception as exc:  # noqa: BLE001
                logging.getLogger("jarvis.startup").debug("Vision startup verify failed: %s", exc)

    cloud_verify_task: asyncio.Task[None] | None = None
    if settings.env != "test" and (groq_client.is_configured or vision_provider.is_configured):
        cloud_verify_task = asyncio.create_task(
            _verify_cloud_providers_bg(), name="jarvis-cloud-verify"
        )

    return AppContainer(
        settings=settings,
        event_bus=event_bus,
        state_machine=state_machine,
        database=database,
        conversations=conversations,
        long_term_memory=long_term_memory,
        memory_retriever=memory_retriever,
        permissions=permissions,
        audit_logger=audit_logger,
        platform_registry=platform_registry,
        app_launcher=app_launcher,
        browser_automation=browser_automation,
        file_manager=file_manager,
        media_controller=media_controller,
        system_manager=system_manager,
        screenshot_service=screenshot_service,
        vision_provider=vision_provider,
        ocr_service=ocr_service,
        document_service=document_service,
        document_analyzer=document_analyzer,
        image_understanding=image_understanding,
        object_detector=object_detector,
        scene_recognizer=scene_recognizer,
        face_detector=face_detector,
        webcam_service=webcam_service,
        visual_memory=visual_memory,
        productivity=productivity,
        tool_registry=tool_registry,
        groq_client=groq_client,
        language_manager=language_manager,
        intent_recognizer=intent_recognizer,
        action_planner=action_planner,
        conversation_engine=conversation_engine,
        voice_manager=voice_manager,
        cloud_verify_task=cloud_verify_task,
    )
