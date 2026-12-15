"""Structured action planner validating intents against registered tool schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_engine.intent import IntentResult, IntentType
from ai_engine.tool_registry import ToolRegistry
from core.errors import JarvisError


class PlanValidationError(JarvisError):
    """Raised when a proposed action plan fails schema or allowlist checks."""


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
        if tool_name == "youtube_play":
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
