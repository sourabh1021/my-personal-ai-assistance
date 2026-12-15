"""Multi-turn conversation engine coordinating intent, planning, tools, and Groq."""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_engine.contextual_results import SessionResultStore
from ai_engine.groq_client import AIServiceError, GroqClient
from ai_engine.intent import IntentRecognizer, IntentResult, IntentType
from ai_engine.planner import ActionPlan, ActionPlanner, PlanValidationError
from ai_engine.prompts import SYSTEM_CONVERSATION_PROMPT
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import ToolRegistry
from core.errors import PermissionDeniedError, ToolExecutionError
from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine
from memory.conversation_memory import ConversationMemory
from memory.retrieval import MemoryRetriever
from security.permissions import RiskLevel

logger = logging.getLogger("jarvis.ai.conversation")

SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+|\n+")
VISUAL_FOLLOWUP_RE = re.compile(
    r"\b(what is this|what'?s this|next to|beside|in this|previous screenshot|"
    r"earlier screenshot|that diagram|that chart|earlier image|last image|"
    r"just showed|uploaded earlier|were visible earlier|object|scene|diagram|chart)\b",
    re.IGNORECASE,
)
VISUAL_PIXEL_QA_RE = re.compile(
    r"\b(next to|beside|color|wear|wearing|left of|right of|on the|behind|"
    r"inside|explain|describe|what is this|what'?s happening)\b",
    re.IGNORECASE,
)
VOICE_CONFIRM_RE = re.compile(
    r"^(?:yes,?\s*)?(?:confirm|allow(?:\s+once)?|proceed|go ahead|approve|yes)$",
    re.IGNORECASE,
)
VOICE_CANCEL_RE = re.compile(
    r"^(?:no,?\s*)?(?:cancel|deny|never ?mind|don'?t|do not)$",
    re.IGNORECASE,
)

VISION_OPERATION_LABELS: dict[str, str] = {
    "screenshot_capture": "Capturing screen...",
    "ocr_extract": "Extracting text...",
    "object_detect": "Detecting objects...",
    "object_count": "Detecting objects...",
    "scene_recognize": "Detecting objects...",
    "face_detect": "Detecting faces...",
    "camera_capture": "Starting webcam...",
    "webcam_stop": "Stopping webcam...",
    "image_analyze": "Capturing and analyzing screen...",
    "image_describe": "Analyzing image...",
    "image_question_answer": "Analyzing image...",
    "image_compare": "Analyzing image...",
    "document_analyze": "Analyzing document...",
    "visual_context_retrieve": "Retrieving visual context...",
    "visual_context_search": "Retrieving visual context...",
    "visual_context_compare": "Retrieving visual context...",
    "visual_memory_save": "Saving visual summary...",
    "visual_memory_clear": "Clearing visual session...",
}


@dataclass(slots=True)
class TurnResult:
    """Complete result of handling a single user turn."""

    conversation_id: str
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    intent: IntentResult
    plan: ActionPlan
    model_used: str | None = None
    error_code: str | None = None
    spoken_text: str = ""
    timings: dict[str, float] = field(default_factory=dict)


class ConversationEngine:
    """Processes user turns through the full JARVIS AI 3.0 pipeline."""

    def __init__(
        self,
        *,
        groq_client: GroqClient,
        intent_recognizer: IntentRecognizer,
        planner: ActionPlanner,
        tool_registry: ToolRegistry,
        response_generator: ResponseGenerator,
        conversations: ConversationMemory,
        state_machine: AssistantStateMachine,
        event_bus: EventBus,
        memory_retriever: MemoryRetriever | None = None,
        media_controller: Any = None,
        visual_memory: Any = None,
        image_understanding: Any = None,
        permissions: Any = None,
        session_results: SessionResultStore | None = None,
        context_limit: int = 12,
    ) -> None:
        self._groq = groq_client
        self._intent = intent_recognizer
        self._planner = planner
        self._tools = tool_registry
        self._responder = response_generator
        self._conversations = conversations
        self._state = state_machine
        self._bus = event_bus
        self._retriever = memory_retriever
        self._media = media_controller
        self._visual_memory = visual_memory
        self._image_understanding = image_understanding
        self._permissions = permissions
        self._session_results = session_results or SessionResultStore()
        self._context_limit = context_limit
        self._turn_lock = asyncio.Lock()
        self._pending_confirmation: dict[str, Any] | None = None

    @property
    def session_results(self) -> SessionResultStore:
        """Per-conversation store of selectable search results."""
        return self._session_results

    async def process_user_message(
        self,
        content: str,
        *,
        conversation_id: str | None = None,
        input_mode: str = "text",
        user_confirmed: bool = False,
        on_first_token: Callable[[], Awaitable[None] | None] | None = None,
        on_sentence: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> TurnResult:
        """Run normalization, intent, planning, execution/chat, and persistence."""
        async with self._turn_lock:
            return await self._process_turn_locked(
                content,
                conversation_id=conversation_id,
                input_mode=input_mode,
                user_confirmed=user_confirmed,
                on_first_token=on_first_token,
                on_sentence=on_sentence,
            )

    @staticmethod
    async def _maybe_await(cb_res: Awaitable[None] | None) -> None:
        if cb_res is not None:
            await cb_res

    async def _sync_visual_tool_memory(
        self,
        tool_name: str,
        output: Any,
        *,
        user_question: str,
        conv_id: str,
    ) -> None:
        """Record temporary visual session context whenever a vision tool succeeds."""
        if self._visual_memory is None or not getattr(output, "success", False):
            return
        data = getattr(output, "data", {}) or {}
        try:
            if tool_name == "screenshot_capture" and isinstance(data.get("screenshot"), dict):
                shot = data["screenshot"]
                await self._visual_memory.record_context(
                    source_type="screenshot",
                    source_ref_id=str(shot.get("id", "")),
                    conversation_id=conv_id,
                    title=str(shot.get("window_title") or "Desktop Screenshot"),
                    thumbnail_url=str(shot.get("image_url") or ""),
                    width=int(shot.get("width") or 0),
                    height=int(shot.get("height") or 0),
                    user_question=user_question,
                )
            elif tool_name == "image_analyze" and isinstance(data.get("screenshot"), dict):
                shot = data["screenshot"]
                await self._visual_memory.record_context(
                    source_type="screenshot",
                    source_ref_id=str(shot.get("id", "")),
                    conversation_id=conv_id,
                    title=str(shot.get("window_title") or "Analyzed Screen"),
                    thumbnail_url=str(shot.get("image_url") or ""),
                    width=int(shot.get("width") or 0),
                    height=int(shot.get("height") or 0),
                    user_question=user_question,
                    analysis_summary=str(output.message or ""),
                    provenance={"cloud_ai_interpretation": True},
                )
            elif tool_name == "ocr_extract" and isinstance(data.get("screenshot"), dict):
                shot = data["screenshot"]
                ocr_data = data.get("ocr") or {}
                await self._visual_memory.record_context(
                    source_type="screenshot",
                    source_ref_id=str(shot.get("id", "")),
                    conversation_id=conv_id,
                    title=f"OCR ({shot.get('window_title') or 'Screenshot'})",
                    thumbnail_url=str(shot.get("image_url") or ""),
                    width=int(shot.get("width") or 0),
                    height=int(shot.get("height") or 0),
                    ocr_summary=str(ocr_data.get("text") or ""),
                    ocr_confidence=ocr_data.get("mean_confidence"),
                    user_question=user_question,
                    provenance={"cloud_ai_interpretation": False},
                )
            elif tool_name in {"image_describe", "image_question_answer"}:
                summary_txt = str(data.get("raw_answer") or output.message or "")
                await self._visual_memory.record_context(
                    source_type="uploaded_image",
                    conversation_id=conv_id,
                    title=f"Image Analysis ({data.get('mode', 'qa')})",
                    width=int(data.get("width") or 0),
                    height=int(data.get("height") or 0),
                    user_question=user_question,
                    analysis_summary=summary_txt,
                    provenance={"cloud_ai_interpretation": True},
                )
            elif tool_name in {"object_detect", "object_count"} and data.get("counts_by_class"):
                counts = data.get("counts_by_class") or {}
                summary_obj = ", ".join(f"{cnt} {cls}" for cls, cnt in counts.items())
                await self._visual_memory.record_context(
                    source_type="object_detection",
                    conversation_id=conv_id,
                    title=str(data.get("source_name") or "Object Detection"),
                    thumbnail_url=str(data.get("preview_url") or ""),
                    width=int(data.get("image_width") or 0),
                    height=int(data.get("image_height") or 0),
                    object_summary=summary_obj,
                    object_counts=counts,
                    user_question=user_question,
                    provenance={"cloud_ai_interpretation": False},
                )
            elif tool_name == "document_analyze" and isinstance(data.get("document"), dict):
                doc_meta = data["document"]
                await self._visual_memory.record_context(
                    source_type="document_ocr",
                    source_ref_id=str(doc_meta.get("id", "")),
                    conversation_id=conv_id,
                    title=str(doc_meta.get("filename") or "Uploaded Document"),
                    thumbnail_url=f"/api/vision/documents/{doc_meta.get('id', '')}/preview?page=1",
                    user_question=user_question,
                    analysis_summary=str(output.message or ""),
                    provenance={"cloud_ai_interpretation": True},
                )
            elif tool_name == "scene_recognize" and data.get("primary_scene"):
                await self._visual_memory.record_context(
                    source_type="scene_recognition",
                    conversation_id=conv_id,
                    title=f"Scene: {data.get('primary_scene')}",
                    scene_category=str(data.get("primary_scene") or ""),
                    scene_confidence=data.get("confidence"),
                    user_question=user_question,
                    provenance={"cloud_ai_interpretation": False},
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to record visual session context: %s", exc)

    async def _stream_groq_with_sentences(
        self,
        llm_messages: list[dict[str, str]],
        *,
        t_ai_start: float,
        timings: dict[str, float],
        on_first_token: Callable[[], Awaitable[None] | None] | None,
        on_sentence: Callable[[str], Awaitable[None] | None],
    ) -> tuple[str, str | None]:
        full_chunks: list[str] = []
        sent_buf = ""
        model_used: str | None = None
        first_token_seen = False
        first_sentence_seen = False

        async for delta, model_name in self._groq.stream_chat_completion(llm_messages):
            if model_used is None:
                model_used = model_name
            if not first_token_seen and delta.strip():
                first_token_seen = True
                timings["ai_ttfb_ms"] = round((time.perf_counter() - t_ai_start) * 1000.0, 1)
                if on_first_token is not None:
                    await self._maybe_await(on_first_token())

            full_chunks.append(delta)
            sent_buf += delta

            # Split at real sentence boundaries, or early clause boundary for Chunk 0
            search_pos = 0
            while True:
                m = SENTENCE_BOUNDARY_RE.search(sent_buf, pos=search_pos)
                if not m and not first_sentence_seen and len(sent_buf) >= 24:
                    clause_m = re.search(r"[,;:]\s+", sent_buf[14:])
                    if clause_m:
                        # Offset match back into full sent_buf
                        split_at = 14 + clause_m.start() + 1
                        candidate = sent_buf[:split_at].strip()
                        remainder = sent_buf[split_at:]
                        if candidate:
                            sent_buf = remainder
                            search_pos = 0
                            first_sentence_seen = True
                            timings["first_sentence_ms"] = round(
                                (time.perf_counter() - t_ai_start) * 1000.0, 1
                            )
                            await self._maybe_await(on_sentence(candidate))
                            continue
                if not m:
                    break
                candidate = sent_buf[: m.start()].strip()
                remainder = sent_buf[m.end() :]
                if len(candidate) < 16:
                    if not remainder:
                        break
                    # Advance past short lead-in ("Sure!", heading) so it joins the next sentence
                    search_pos = m.end()
                    continue
                sent_buf = remainder
                search_pos = 0
                if candidate:
                    if not first_sentence_seen:
                        first_sentence_seen = True
                        timings["first_sentence_ms"] = round(
                            (time.perf_counter() - t_ai_start) * 1000.0, 1
                        )
                    await self._maybe_await(on_sentence(candidate))

        tail = sent_buf.strip()
        if tail:
            if not first_sentence_seen:
                first_sentence_seen = True
                timings["first_sentence_ms"] = round((time.perf_counter() - t_ai_start) * 1000.0, 1)
            await self._maybe_await(on_sentence(tail))

        return "".join(full_chunks).strip(), model_used

    async def _process_turn_locked(
        self,
        content: str,
        *,
        conversation_id: str | None,
        input_mode: str,
        user_confirmed: bool,
        on_first_token: Callable[[], Awaitable[None] | None] | None,
        on_sentence: Callable[[str], Awaitable[None] | None] | None,
    ) -> TurnResult:
        t_turn_start = time.perf_counter()
        timings: dict[str, float] = {}

        if conversation_id:
            conv_id = conversation_id
        else:
            conv = await self._conversations.get_or_create_active_conversation()
            conv_id = str(conv["id"])

        user_msg = await self._conversations.add_message(
            conversation_id=conv_id,
            role="user",
            content=content,
            input_mode=input_mode,
        )
        await self._bus.publish("chat.message", {"message": user_msg})
        await self._state.begin_processing(reason="turn.processing")

        model_used: str | None = None
        error_code: str | None = None
        action_status: str | None = None
        spoken_text: str = ""
        effective_content = content
        effective_confirmed = user_confirmed
        cancel_reply: str | None = None
        visual_source_title: str = ""
        executed_tool_name: str | None = None

        if not user_confirmed and self._pending_confirmation is not None:
            pending = self._pending_confirmation
            trimmed_cmd = content.strip().rstrip(".!?")
            if time.monotonic() <= float(pending["expires_at"]) and VOICE_CONFIRM_RE.match(
                trimmed_cmd
            ):
                self._pending_confirmation = None
                effective_content = str(pending["content"])
                effective_confirmed = True
            elif VOICE_CANCEL_RE.match(trimmed_cmd):
                self._pending_confirmation = None
                cancel_reply = "Cancelled. No screen, camera, or sensitive visual action was run."
            else:
                self._pending_confirmation = None

        try:
            if cancel_reply is not None:
                intent_result = IntentResult(intent=IntentType.CHAT, confidence=1.0, source="rule")
                plan = ActionPlan(mode="chat", intent=IntentType.CHAT, actions=[])
                reply_text = cancel_reply
                spoken_text = cancel_reply
                action_status = "cancelled"
                if on_sentence is not None:
                    await self._maybe_await(on_sentence(spoken_text))
                assistant_msg = await self._conversations.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=reply_text,
                    action_status=action_status,
                    input_mode=input_mode,
                )
                await self._bus.publish("chat.message", {"message": assistant_msg})
                if input_mode != "voice" and self._state.state != AssistantState.SPEAKING:
                    await self._state.transition(AssistantState.IDLE, reason="turn.cancelled")
                timings["turn_total_ms"] = round((time.perf_counter() - t_turn_start) * 1000.0, 1)
                return TurnResult(
                    conversation_id=conv_id,
                    user_message=user_msg,
                    assistant_message=assistant_msg,
                    intent=intent_result,
                    plan=plan,
                    spoken_text=spoken_text,
                    timings=timings,
                )

            t_int0 = time.perf_counter()
            intent_result = await self._intent.recognize(effective_content)
            timings["intent_ms"] = round((time.perf_counter() - t_int0) * 1000.0, 1)

            await self._bus.publish(
                "ai.intent",
                {
                    "intent": intent_result.intent.value,
                    "confidence": intent_result.confidence,
                    "source": intent_result.source,
                    "parameters": intent_result.parameters,
                },
            )

            plan = self._planner.build_plan(intent_result)
            await self._bus.publish("ai.plan", plan.model_dump())

            if plan.mode == "action":
                await self._state.transition(
                    AssistantState.EXECUTING_ACTION, reason=plan.actions[0].tool_name
                )
                action = plan.actions[0]
                target_tool_name = action.tool_name
                tool_args = dict(action.arguments)
                contextual_resolution_msg: str | None = None

                # Resolve contextual ordinal / positional selection BEFORE fallback or generic tools
                if target_tool_name in {"context_select", "file_select"}:
                    sel_res = self._session_results.resolve_selection(
                        conv_id,
                        position=tool_args.get("index"),
                        is_last=bool(tool_args.get("is_last")),
                        is_previous_result=bool(tool_args.get("is_previous")),
                        preferred_type=tool_args.get("preferred_type"),
                    )
                    if sel_res.status == "resolved" and sel_res.item is not None:
                        sel_item = sel_res.item
                        if sel_item.result_type in {"file", "folder", "document"}:
                            open_target_path = (
                                str(
                                    sel_item.metadata.get("parent_dir")
                                    or Path(sel_item.target).parent
                                )
                                if tool_args.get("open_containing")
                                else sel_item.target
                            )
                            target_tool_name = "file_open"
                            tool_args = {"target": open_target_path}
                        elif sel_item.result_type == "youtube":
                            target_tool_name = "youtube_select"
                            tool_args = {
                                "title": sel_item.display_name,
                                "url": sel_item.target,
                                "channel": str(sel_item.metadata.get("channel") or "YouTube"),
                                "index": sel_item.position,
                            }
                        elif sel_item.result_type == "application":
                            target_tool_name = "open_app"
                            tool_args = {"app_name": sel_item.target}
                        elif sel_item.result_type == "website":
                            target_tool_name = "open_platform"
                            tool_args = {"target": sel_item.target}
                    elif (
                        sel_res.status in {"expired", "out_of_range", "ambiguous"}
                        or target_tool_name == "context_select"
                    ):
                        contextual_resolution_msg = sel_res.message

                executed_tool_name = target_tool_name
                is_vision_tool = target_tool_name in VISION_OPERATION_LABELS

                if contextual_resolution_msg is not None:
                    reply_text = contextual_resolution_msg
                    spoken_text = contextual_resolution_msg
                    action_status = "clarification_needed"
                else:
                    # Reuse an already captured session screenshot for pure follow-up questions
                    if (
                        target_tool_name == "image_analyze"
                        and not tool_args.get("screenshot_id")
                        and self._visual_memory is not None
                        and not re.search(
                            r"\b(look at my screen|take a screenshot|capture|new screenshot)\b",
                            effective_content,
                            re.IGNORECASE,
                        )
                    ):
                        recent_shots = [
                            it
                            for it in await self._visual_memory.list_context(
                                conversation_id=conv_id, limit=5
                            )
                            if it.get("source_type") == "screenshot" and it.get("source_ref_id")
                        ]
                        if recent_shots:
                            tool_args["screenshot_id"] = str(recent_shots[0]["source_ref_id"])
                            visual_source_title = str(recent_shots[0].get("title") or "")

                    if is_vision_tool:
                        await self._bus.publish(
                            "vision.operation_status",
                            {
                                "active": True,
                                "tool": target_tool_name,
                                "label": VISION_OPERATION_LABELS[target_tool_name],
                                "source_title": visual_source_title,
                                "command": effective_content,
                            },
                        )
                    t_vis0 = time.perf_counter()
                    try:
                        output = await self._tools.execute(
                            target_tool_name,
                            tool_args,
                            conversation_id=conv_id,
                            user_confirmed=effective_confirmed,
                        )
                        if is_vision_tool:
                            timings["vision_ms"] = round((time.perf_counter() - t_vis0) * 1000.0, 1)
                        reply_text = self._responder.from_tool_output(target_tool_name, output)
                        spoken_text = self._responder.to_spoken_summary(
                            target_tool_name, output, reply_text
                        )
                        if isinstance(output.data, dict):
                            shot_meta = output.data.get("screenshot")
                            doc_meta = output.data.get("document")
                            if isinstance(shot_meta, dict):
                                visual_source_title = str(
                                    shot_meta.get("window_title") or "Screenshot"
                                )
                            elif isinstance(doc_meta, dict):
                                visual_source_title = str(
                                    doc_meta.get("filename") or "Document"
                                )
                            elif output.data.get("source_name"):
                                visual_source_title = str(output.data.get("source_name"))
                        if not output.implemented:
                            action_status = "planned_upcoming_phase"
                        elif output.success:
                            action_status = "executed"
                            self._session_results.record_from_tool_output(
                                conversation_id=conv_id,
                                tool_name=target_tool_name,
                                arguments=tool_args,
                                output=output,
                            )
                            await self._sync_visual_tool_memory(
                                target_tool_name,
                                output,
                                user_question=effective_content,
                                conv_id=conv_id,
                            )
                        else:
                            action_status = "execution_failed"
                    except PermissionDeniedError as exc:
                        fallback_handled = False
                        if (
                            target_tool_name
                            in {"image_analyze", "image_question_answer", "image_describe"}
                            and self._visual_memory is not None
                        ):
                            vis_res = await self._visual_memory.resolve_reference(
                                effective_content, conversation_id=conv_id
                            )
                            if vis_res.status in {"ambiguous", "expired", "deleted"}:
                                reply_text = vis_res.message
                                spoken_text = reply_text
                                action_status = (
                                    "clarification_needed"
                                    if vis_res.status == "ambiguous"
                                    else "visual_unavailable"
                                )
                                fallback_handled = True
                            elif (
                                vis_res.status == "resolved"
                                and vis_res.item is not None
                                and any(
                                    vis_res.item.get(k)
                                    for k in (
                                        "analysis_summary",
                                        "ocr_summary",
                                        "object_summary",
                                        "scene_category",
                                    )
                                )
                                and self._groq.is_configured
                            ):
                                try:
                                    ctx_prompt = self._visual_memory.format_for_prompt(vis_res.item)
                                    visual_source_title = str(
                                        vis_res.item.get("title") or vis_res.item.get("source_type")
                                    )
                                    reply_text, model_used = await self._groq.chat_completion(
                                        [
                                            {
                                                "role": "system",
                                                "content": (
                                                    f"{SYSTEM_CONVERSATION_PROMPT}\n\n"
                                                    "Answer using ONLY the stored temporary visual "
                                                    "session context below (raw pixels were NOT "
                                                    "re-uploaded because cloud image access was "
                                                    "not confirmed).\n\n"
                                                    f"{ctx_prompt}"
                                                ),
                                            },
                                            {"role": "user", "content": effective_content},
                                        ],
                                        temperature=0.25,
                                        max_tokens=1400,
                                    )
                                    spoken_text = reply_text
                                    action_status = f"visual_memory_chat:{model_used}"
                                    fallback_handled = True
                                except AIServiceError:
                                    fallback_handled = False
                        if not fallback_handled:
                            reply_text = self._responder.from_permission_denial(
                                target_tool_name, str(exc)
                            )
                            if is_vision_tool:
                                self._pending_confirmation = {
                                    "content": effective_content,
                                    "tool_name": target_tool_name,
                                    "expires_at": time.monotonic() + 25.0,
                                }
                                spoken_text = self._responder.from_voice_permission_request(
                                    target_tool_name, str(exc)
                                )
                                await self._bus.publish(
                                    "vision.permission_required",
                                    {
                                        "tool_name": target_tool_name,
                                        "command": effective_content,
                                        "reason": str(exc),
                                    },
                                )
                            else:
                                spoken_text = reply_text
                            action_status = "permission_denied"
                            error_code = "permission_denied"
                    except ToolExecutionError as exc:
                        reply_text = f"Action '{target_tool_name}' failed: {exc}"
                        spoken_text = reply_text
                        action_status = "tool_error"
                        error_code = "tool_error"
                    finally:
                        if is_vision_tool:
                            await self._bus.publish(
                                "vision.operation_status",
                                {
                                    "active": False,
                                    "tool": target_tool_name,
                                    "label": "Preparing response...",
                                    "source_title": visual_source_title,
                                    "command": effective_content,
                                },
                            )
                speech_out = spoken_text or reply_text
                if on_sentence is not None and speech_out:
                    await self._maybe_await(on_sentence(speech_out))
            else:
                if intent_result.parameters.get("contextual_action") == "search_last_artist":
                    media_stat = self._media.status() if self._media is not None else {}
                    last_vid = (
                        media_stat.get("last_video")
                        if isinstance(media_stat, dict)
                        else None
                    )
                    artist_q = ""
                    if isinstance(last_vid, dict):
                        ch = str(last_vid.get("channel") or "").strip()
                        title = str(last_vid.get("title") or "").strip()
                        artist_q = ch if ch and ch.lower() != "youtube" else title
                    if artist_q:
                        out = await self._tools.execute(
                            "youtube_search",
                            {"query": artist_q},
                            conversation_id=conv_id,
                            user_confirmed=user_confirmed,
                        )
                        self._session_results.record_from_tool_output(
                            conversation_id=conv_id,
                            tool_name="youtube_search",
                            arguments={"query": artist_q},
                            output=out,
                        )
                        reply_text = self._responder.from_tool_output("youtube_search", out)
                        action_status = "executed" if out.success else "execution_failed"
                    else:
                        reply_text = (
                            "No recent song or artist has been played in this session yet. "
                            "Tell me which artist you want me to search on YouTube."
                        )
                        action_status = "clarification_needed"
                    if on_sentence is not None:
                        await self._maybe_await(on_sentence(reply_text))
                elif intent_result.parameters.get("clarify"):
                    raw_clarify = intent_result.parameters.get("clarify_message") or ""
                    custom_clarify = str(raw_clarify).strip()
                    proposed = str(intent_result.parameters.get("proposed_intent", "action"))
                    if custom_clarify:
                        reply_text = custom_clarify
                    elif proposed in {"youtube_play", "youtube_search"}:
                        reply_text = (
                            "I didn't catch the song or video name you want me to play. "
                            "Could you please repeat it?"
                        )
                    else:
                        reply_text = (
                            "I didn't catch all the details for that request. "
                            "Could you please repeat or clarify?"
                        )
                    action_status = "clarification_needed"
                    if on_sentence is not None:
                        await self._maybe_await(on_sentence(reply_text))
                else:
                    # Overlap history lookup and long-term memory retrieval concurrently
                    t_ctx0 = time.perf_counter()
                    if self._retriever is not None:
                        history, relevant_memories = await asyncio.gather(
                            self._conversations.get_recent_context(
                                conv_id, limit=self._context_limit
                            ),
                            self._retriever.retrieve_for_query(content, limit=5),
                        )
                    else:
                        history = await self._conversations.get_recent_context(
                            conv_id, limit=self._context_limit
                        )
                        relevant_memories = []
                    timings["context_ms"] = round((time.perf_counter() - t_ctx0) * 1000.0, 1)

                    system_prompt = SYSTEM_CONVERSATION_PROMPT
                    if self._media is not None:
                        ms = self._media.status()
                        lv = ms.get("last_video")
                        if lv or ms.get("playback_state") != "stopped":
                            lv_title = lv.get("title") if isinstance(lv, dict) else "none"
                            lv_ch = lv.get("channel") if isinstance(lv, dict) else "unknown"
                            vol_val = ms.get("volume_percent")
                            mute_val = ms.get("muted")
                            system_prompt = (
                                f"{system_prompt}\n\nVerified Media Session State:\n"
                                f"- playback_state: {ms.get('playback_state')}\n"
                                f"- last_video: {lv_title} (channel: {lv_ch})\n"
                                f"- volume_percent: {vol_val}, muted: {mute_val}\n"
                                "- Note: YouTube opened in browser; you cannot hear "
                                "speaker output."
                            )
                    memory_block = MemoryRetriever.format_for_prompt(relevant_memories)
                    if memory_block:
                        system_prompt = f"{system_prompt}\n\n{memory_block}"

                    visual_reply_handled = False
                    if self._visual_memory is not None and VISUAL_FOLLOWUP_RE.search(content):
                        vis_res = await self._visual_memory.resolve_reference(
                            content, conversation_id=conv_id
                        )
                        if vis_res.status in {"ambiguous", "expired", "deleted"}:
                            reply_text = vis_res.message
                            action_status = (
                                "clarification_needed"
                                if vis_res.status == "ambiguous"
                                else "visual_unavailable"
                            )
                            visual_reply_handled = True
                            if on_sentence is not None and reply_text:
                                await self._maybe_await(on_sentence(reply_text))
                        elif vis_res.status == "resolved" and vis_res.item is not None:
                            item = vis_res.item
                            raw_bytes = self._visual_memory.get_source_image_bytes(item)
                            vlm_allowed = (
                                user_confirmed
                                or (
                                    self._permissions is not None
                                    and self._permissions.evaluate(
                                        "image_analyze",
                                        RiskLevel.SENSITIVE,
                                        user_confirmed=False,
                                    ).allowed
                                )
                            )
                            if (
                                raw_bytes is not None
                                and self._image_understanding is not None
                                and vlm_allowed
                                and VISUAL_PIXEL_QA_RE.search(content)
                            ):
                                ctx_hint = (
                                    f"{self._visual_memory.format_for_prompt(item)}\n\n"
                                    f"Follow-up question about this image: {content}"
                                )
                                await self._state.transition(
                                    AssistantState.THINKING, reason="visual_qa.thinking"
                                )
                                vlm_out = await self._image_understanding.analyze_bytes(
                                    raw_bytes,
                                    mode="qa",
                                    question=ctx_hint,
                                    image_id=(
                                        item["source_ref_id"]
                                        if item["source_type"] == "uploaded_image"
                                        else None
                                    ),
                                )
                                if vlm_out.success:
                                    reply_text = vlm_out.raw_answer
                                    model_used = vlm_out.model_used
                                    action_status = f"visual_followup:{model_used}"
                                    visual_reply_handled = True
                                    await self._visual_memory.record_context(
                                        source_type=item["source_type"],
                                        source_ref_id=item["source_ref_id"],
                                        conversation_id=conv_id,
                                        user_question=content,
                                        analysis_summary=reply_text,
                                        provenance={"cloud_ai_interpretation": True},
                                    )
                                    if on_sentence is not None and reply_text:
                                        await self._maybe_await(on_sentence(reply_text))
                            if not visual_reply_handled:
                                system_prompt = (
                                    f"{system_prompt}\n\n"
                                    f"{self._visual_memory.format_for_prompt(item)}"
                                )

                    if not visual_reply_handled:
                        llm_messages = [{"role": "system", "content": system_prompt}]
                        for msg in history:
                            role = msg["role"]
                            if role in {"user", "assistant"}:
                                llm_messages.append({"role": role, "content": msg["content"]})

                        t_ai_start = time.perf_counter()
                        await self._state.transition(
                            AssistantState.THINKING, reason="ai.thinking"
                        )
                        try:
                            if on_sentence is not None:
                                reply_text, model_used = await self._stream_groq_with_sentences(
                                    llm_messages,
                                    t_ai_start=t_ai_start,
                                    timings=timings,
                                    on_first_token=on_first_token,
                                    on_sentence=on_sentence,
                                )
                            else:
                                reply_text, model_used = await self._groq.chat_completion(
                                    llm_messages
                                )
                            elapsed_ai = (time.perf_counter() - t_ai_start) * 1000.0
                            timings["ai_total_ms"] = round(elapsed_ai, 1)
                            action_status = f"ai_chat:{model_used}"
                        except AIServiceError as exc:
                            reply_text = self._responder.from_ai_error(exc)
                            action_status = f"ai_error:{exc.error_code}"
                            error_code = exc.error_code
                            if on_sentence is not None and reply_text:
                                await self._maybe_await(on_sentence(reply_text))

            assistant_msg = await self._conversations.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=reply_text,
                action_status=action_status,
                input_mode=input_mode,
            )
            await self._bus.publish("chat.message", {"message": assistant_msg})
            if input_mode == "voice" or (
                executed_tool_name is not None and executed_tool_name in VISION_OPERATION_LABELS
            ):
                await self._bus.publish(
                    "voice.vision_transcript",
                    {
                        "recognized_text": content,
                        "assistant_text": reply_text,
                        "spoken_text": spoken_text or reply_text,
                        "intent": intent_result.intent.value,
                        "tool_name": executed_tool_name,
                        "source_title": visual_source_title,
                        "action_status": action_status,
                        "timings": timings,
                    },
                )
            timings["turn_total_ms"] = round((time.perf_counter() - t_turn_start) * 1000.0, 1)
            logger.info(
                "Turn [%s] complete timings=%s",
                input_mode,
                timings,
            )
            if input_mode != "voice":
                # Preserve SPEAKING if a streaming voice session is already active
                if self._state.state not in {AssistantState.SPEAKING, AssistantState.IDLE}:
                    await self._state.transition(
                        AssistantState.IDLE, reason="turn.complete", force=True
                    )

            return TurnResult(
                conversation_id=conv_id,
                user_message=user_msg,
                assistant_message=assistant_msg,
                intent=intent_result,
                plan=plan,
                model_used=model_used,
                error_code=error_code,
                spoken_text=spoken_text or reply_text,
                timings=timings,
            )
        except PlanValidationError as exc:
            logger.warning("Action plan rejected before execution: %s", exc)
            reply_text = (
                "I couldn't confirm the required parameters for that action. "
                "Could you please repeat or clarify what you want me to do?"
            )
            assistant_msg = await self._conversations.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=reply_text,
                action_status="plan_rejected",
                input_mode=input_mode,
            )
            await self._bus.publish("chat.message", {"message": assistant_msg})
            if on_sentence is not None:
                await self._maybe_await(on_sentence(reply_text))
            if input_mode != "voice" and self._state.state != AssistantState.SPEAKING:
                await self._state.transition(AssistantState.IDLE, reason="plan.clarify", force=True)
            timings["turn_total_ms"] = round((time.perf_counter() - t_turn_start) * 1000.0, 1)
            return TurnResult(
                conversation_id=conv_id,
                user_message=user_msg,
                assistant_message=assistant_msg,
                intent=intent_result,
                plan=ActionPlan(mode="chat", intent=IntentType.CHAT, actions=[]),
                model_used=None,
                error_code="invalid_action_arguments",
                timings=timings,
            )
        except Exception as exc:
            logger.exception("Unexpected error during conversation turn: %s", exc)
            if self._state.state in {
                AssistantState.PROCESSING,
                AssistantState.THINKING,
                AssistantState.EXECUTING_ACTION,
            }:
                await self._state.transition(
                    AssistantState.ERROR, reason="turn.unexpected_error", force=True
                )
            raise
