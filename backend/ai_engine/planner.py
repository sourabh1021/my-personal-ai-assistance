"""Structured action planner validating intents against registered tool schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_engine.intent import IntentResult, IntentType
from ai_engine.tool_registry import ToolRegistry
from core.errors import JarvisError


class PlanValidationError(JarvisError):
    """Raised when a proposed action plan fails schema or allowlist checks."""


class ConfidenceAssessment(BaseModel):
    """Multi-dimensional quality and confidence assessment for a voice/text turn."""

    model_config = ConfigDict(extra="forbid")

    audio_quality: Literal["high", "medium", "low"] = "high"
    transcription_reliability: Literal["high", "medium", "low"] = "high"
    language_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    intent_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    target_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    overall_actionable: bool = True
    uncertainty_reason: str | None = None


class CommandRepresentation(BaseModel):
    """Structured internal command representation prior to execution."""

    model_config = ConfigDict(extra="forbid")

    intent: str
    action: str | None = None
    target: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    language: str = "en"
    confidence_assessment: ConfidenceAssessment
    context_dependency: bool = False
    confirmation_required: bool = False


def extract_primary_target(parameters: dict[str, Any]) -> str | None:
    """Extract the human-meaningful target entity or action verb from intent parameters."""
    for key in ("app_name", "target", "query", "title", "platform", "url", "topic"):
        val = parameters.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if "index" in parameters and parameters["index"] is not None:
        return f"result #{parameters['index']}"
    if parameters.get("is_last"):
        return "last result"
    if parameters.get("is_previous"):
        return "previous result"
    if "action" in parameters and parameters["action"] is not None:
        return str(parameters["action"]).strip()
    return None


_CONTEXT_DEPENDENT_INTENTS: frozenset[IntentType] = frozenset(
    {
        IntentType.CONTEXT_SELECT,
        IntentType.FILE_SELECT,
        IntentType.VISUAL_CONTEXT_RETRIEVE,
        IntentType.VISUAL_CONTEXT_SEARCH,
        IntentType.VISUAL_CONTEXT_COMPARE,
    }
)


def build_command_representation(
    intent_result: IntentResult,
    plan: "ActionPlan",
    *,
    language: str,
    language_confidence: float | None = None,
    audio_quality_ok: bool = True,
    transcription_reliability: str = "high",
    transcript_candidates: list[str] | None = None,
    confirmation_required: bool = False,
) -> CommandRepresentation:
    """Build a structured CommandRepresentation and uncertainty verdict for the turn."""
    planned_action = plan.actions[0] if (plan.mode == "action" and plan.actions) else None
    action_name = planned_action.tool_name if planned_action is not None else None
    params = (
        dict(planned_action.arguments)
        if planned_action is not None
        else dict(intent_result.parameters)
    )
    target = extract_primary_target(params)

    audio_q: Literal["high", "medium", "low"] = "high" if audio_quality_ok else "low"
    rel_norm: Literal["high", "medium", "low"] = (
        transcription_reliability
        if transcription_reliability in {"high", "medium", "low"}
        else "high"
    )
    if transcript_candidates and len(transcript_candidates) >= 2 and rel_norm == "high":
        rel_norm = "medium"

    needs_explicit_target = action_name in {
        "open_app",
        "open_platform",
        "search_platform",
        "google_search",
        "youtube_search",
        "file_search",
        "file_open",
    }
    target_conf = 0.35 if (needs_explicit_target and not target) else 1.0
    if action_name in {"context_select", "file_select"} and target is None:
        target_conf = 0.45

    context_dep = (
        intent_result.intent in _CONTEXT_DEPENDENT_INTENTS
        or (intent_result.intent == IntentType.IMAGE_QUESTION_ANSWER and not params.get("image_id"))
        or (intent_result.intent == IntentType.IMAGE_ANALYSIS and not params.get("screenshot_id"))
    )

    uncertainty_reason: str | None = None
    actionable = True
    if not audio_quality_ok:
        actionable = False
        uncertainty_reason = "low_audio_quality"
    elif transcript_candidates and len(transcript_candidates) >= 2 and plan.mode == "action":
        actionable = False
        uncertainty_reason = "ambiguous_transcription"
    elif rel_norm == "low" and plan.mode == "action":
        actionable = False
        uncertainty_reason = "low_transcription_reliability"
    elif float(intent_result.confidence) < 0.55 and plan.mode == "action":
        actionable = False
        uncertainty_reason = "ambiguous_intent"
    elif target_conf < 0.5 and plan.mode == "action":
        actionable = False
        uncertainty_reason = "missing_target"

    assessment = ConfidenceAssessment(
        audio_quality=audio_q,
        transcription_reliability=rel_norm,
        language_confidence=language_confidence,
        intent_confidence=round(float(intent_result.confidence), 3),
        target_confidence=target_conf,
        overall_actionable=actionable,
        uncertainty_reason=uncertainty_reason,
    )
    return CommandRepresentation(
        intent=intent_result.intent.value,
        action=action_name,
        target=target,
        parameters=params,
        language=language,
        confidence_assessment=assessment,
        context_dependency=context_dep,
        confirmation_required=confirmation_required,
    )


class PlannedAction(BaseModel):
    """Single validated tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = Field(default="", max_length=256)


class ActionPlan(BaseModel):
    """Strict separation between pure conversation and tool-based actions."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["chat", "action"]
    intent: IntentType
    actions: list[PlannedAction] = Field(default_factory=list)
    response_hint: str = ""


INTENT_TO_TOOL: dict[IntentType, str] = {
    IntentType.TIME: "get_current_time",
    IntentType.DATE: "get_current_date",
    IntentType.OPEN_PLATFORM: "open_platform",
    IntentType.SEARCH_PLATFORM: "search_platform",
    IntentType.ASK_AI_PLATFORM: "search_platform",
    IntentType.OPEN_DESKTOP_APP: "open_app",
    IntentType.SEARCH_WEB: "google_search",
    IntentType.OPEN_APP: "open_app",
    IntentType.OPEN_WEBSITE: "open_platform",
    IntentType.GOOGLE_SEARCH: "google_search",
    IntentType.YOUTUBE_SEARCH: "youtube_search",
    IntentType.YOUTUBE_PLAY: "youtube_play",
    IntentType.YOUTUBE_CONTROL: "media_control",
    IntentType.MEDIA_CONTROL: "media_control",
    IntentType.FILE_SEARCH: "file_search",
    IntentType.FILE_OPEN: "file_open",
    IntentType.FILE_SELECT: "file_select",
    IntentType.CONTEXT_SELECT: "context_select",
    IntentType.SYSTEM_INFO: "system_info",
    IntentType.SYSTEM_CONTROL: "system_control",
    IntentType.VOLUME_STATUS: "volume_status",
    IntentType.BRIGHTNESS_CONTROL: "brightness_control",
    IntentType.BATTERY_STATUS: "battery_status",
    IntentType.POWER_CONTROL: "power_action",
    IntentType.WIFI_CONTROL: "wifi_control",
    IntentType.BLUETOOTH_CONTROL: "bluetooth_control",
    IntentType.PROCESS_CONTROL: "process_list",
    IntentType.SCREENSHOT: "screenshot_capture",
    IntentType.CAMERA: "camera_capture",
    IntentType.WEBCAM_STOP: "webcam_stop",
    IntentType.FACE_DETECT: "face_detect",
    IntentType.VISUAL_CONTEXT_RETRIEVE: "visual_context_retrieve",
    IntentType.VISUAL_CONTEXT_SEARCH: "visual_context_search",
    IntentType.VISUAL_CONTEXT_COMPARE: "visual_context_compare",
    IntentType.VISUAL_MEMORY_SAVE: "visual_memory_save",
    IntentType.VISUAL_MEMORY_CLEAR: "visual_memory_clear",
    IntentType.OCR: "ocr_extract",
    IntentType.DOCUMENT_ANALYZE: "document_analyze",
    IntentType.IMAGE_ANALYSIS: "image_analyze",
    IntentType.IMAGE_DESCRIBE: "image_describe",
    IntentType.IMAGE_QUESTION_ANSWER: "image_question_answer",
    IntentType.IMAGE_COMPARE: "image_compare",
    IntentType.OBJECT_DETECT: "object_detect",
    IntentType.OBJECT_COUNT: "object_count",
    IntentType.SCENE_RECOGNIZE: "scene_recognize",
    IntentType.NOTE: "note_manage",
    IntentType.TASK: "task_manage",
    IntentType.REMINDER: "reminder_manage",
    IntentType.CALENDAR: "calendar_manage",
    IntentType.FOCUS_MODE: "focus_manage",
    IntentType.DAILY_PLAN: "daily_plan",
    IntentType.DAILY_BRIEFING: "daily_briefing",
    IntentType.PREFERENCE_MANAGE: "preference_manage",
    IntentType.EMAIL_DRAFT: "email_draft",
    IntentType.MEMORY_SAVE: "memory_save",
    IntentType.MEMORY_RETRIEVE: "memory_retrieve",
    IntentType.MEMORY_UPDATE: "memory_update",
    IntentType.MEMORY_DELETE: "memory_delete",
}

FORBIDDEN_TOOL_PATTERNS = (
    "shell",
    "powershell",
    "exec",
    "eval",
    "subprocess",
    "arbitrary",
    "raw_cmd",
)


class ActionPlanner:
    """Produces and validates structured ActionPlan objects."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def build_plan(self, intent_result: IntentResult) -> ActionPlan:
        """Map a recognized intent into a validated chat or action plan."""
        if intent_result.intent == IntentType.CHAT:
            return ActionPlan(
                mode="chat",
                intent=IntentType.CHAT,
                actions=[],
                response_hint="Respond conversationally using Groq with session context.",
            )

        tool_name = INTENT_TO_TOOL.get(intent_result.intent)
        if tool_name is None:
            return ActionPlan(
                mode="chat",
                intent=intent_result.intent,
                actions=[],
                response_hint="No direct tool mapped; answer conversationally.",
            )

        action_args = dict(intent_result.parameters)
        if intent_result.intent == IntentType.POWER_CONTROL:
            act = str(action_args.get("action") or "status").lower()
            if act == "status":
                tool_name = "power_status"
                action_args = {}
            elif act == "lock":
                tool_name = "power_lock"
                action_args = {}
            elif act == "cancel_shutdown":
                tool_name = "power_cancel_shutdown"
                action_args = {}
            else:
                tool_name = "power_action"
        elif intent_result.intent == IntentType.WIFI_CONTROL:
            act = str(action_args.get("action") or "status").lower()
            if act == "status":
                tool_name = "wifi_status"
                action_args = {}
            elif act == "list":
                tool_name = "wifi_list"
                action_args = {}
            elif act == "enable":
                tool_name = "wifi_enable"
                action_args = {}
            else:
                tool_name = "wifi_control"
        elif intent_result.intent == IntentType.BLUETOOTH_CONTROL:
            act = str(action_args.get("action") or "status").lower()
            if act == "status":
                tool_name = "bluetooth_status"
                action_args = {}
            elif act == "list":
                tool_name = "bluetooth_list"
                action_args = {}
            elif act == "enable":
                tool_name = "bluetooth_enable"
                action_args = {}
            else:
                tool_name = "bluetooth_control"
        elif intent_result.intent == IntentType.PROCESS_CONTROL:
            act = str(action_args.get("action") or "list").lower()
            if act == "list":
                tool_name = "process_list"
                action_args = {}
            elif act == "active":
                tool_name = "active_application"
                action_args = {}
            elif act in {"focus", "minimize", "maximize"}:
                tool_name = "window_control"
            else:
                tool_name = "process_close"
                action_args = {
                    "target": str(action_args.get("target") or ""),
                    "force": bool(action_args.get("force", False)),
                }
        elif (
            intent_result.intent == IntentType.TASK
            and str(action_args.get("action") or "").lower() == "delete"
        ):
            tool_name = "task_delete"
            action_args = {
                k: v for k, v in action_args.items() if k in {"task_id", "query"} and v is not None
            }
        elif (
            intent_result.intent == IntentType.REMINDER
            and str(action_args.get("action") or "").lower() == "delete"
        ):
            tool_name = "reminder_delete"
            action_args = {
                k: v
                for k, v in action_args.items()
                if k in {"reminder_id", "query"} and v is not None
            }
        elif (
            intent_result.intent == IntentType.NOTE
            and str(action_args.get("action") or "").lower() == "delete"
        ):
            tool_name = "note_delete"
            action_args = {
                k: v for k, v in action_args.items() if k in {"note_id", "query"} and v is not None
            }
        elif (
            intent_result.intent == IntentType.CALENDAR
            and str(action_args.get("action") or "").lower() == "delete"
        ):
            tool_name = "calendar_delete"
            action_args = {
                k: v for k, v in action_args.items() if k in {"event_id", "query"} and v is not None
            }
        elif (
            intent_result.intent == IntentType.DAILY_PLAN
            and str(action_args.get("action") or "").lower() == "apply_deferral"
        ):
            tool_name = "schedule_apply"
            action_args = {"action": "defer_low_priority"}
        elif (
            intent_result.intent == IntentType.EMAIL_DRAFT
            and str(action_args.get("action") or "").lower() == "send"
        ):
            tool_name = "email_send"
            action_args = {
                k: v
                for k, v in action_args.items()
                if k in {"draft_id", "recipient", "subject", "body"} and v is not None
            }
        if tool_name in {"youtube_play", "youtube_search"}:
            action_args.pop("any_song", None)
        action = PlannedAction(
            tool_name=tool_name,
            arguments=action_args,
            summary=f"Execute {tool_name} for intent {intent_result.intent.value}",
        )
        return self.validate_plan(
            ActionPlan(
                mode="action",
                intent=intent_result.intent,
                actions=[action],
            )
        )

    def validate_plan(self, plan: ActionPlan) -> ActionPlan:
        """Enforce ToolRegistry allowlist and per-tool Pydantic argument schemas."""
        if plan.mode == "chat":
            if plan.actions:
                raise PlanValidationError("Chat mode plan must not contain executable actions.")
            return plan

        if not plan.actions:
            raise PlanValidationError("Action mode plan must include at least one action.")

        validated_actions: list[PlannedAction] = []
        for action in plan.actions:
            lowered = action.tool_name.lower()
            if any(bad in lowered for bad in FORBIDDEN_TOOL_PATTERNS):
                raise PlanValidationError(
                    f"Blocked forbidden arbitrary-execution tool '{action.tool_name}'."
                )

            tool_spec = self._registry.get(action.tool_name)
            if tool_spec is None:
                raise PlanValidationError(
                    f"Tool '{action.tool_name}' is not registered in ToolRegistry."
                )

            try:
                parsed_args = tool_spec.input_schema.model_validate(action.arguments)
            except ValidationError as exc:
                raise PlanValidationError(
                    f"Invalid arguments for tool '{action.tool_name}': {exc}"
                ) from exc

            validated_actions.append(
                PlannedAction(
                    tool_name=action.tool_name,
                    arguments=parsed_args.model_dump(),
                    summary=action.summary,
                )
            )

        return ActionPlan(
            mode="action",
            intent=plan.intent,
            actions=validated_actions,
            response_hint=plan.response_hint,
        )
