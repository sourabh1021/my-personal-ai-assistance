"""Controlled ToolRegistry enforcing schemas, permissions, and audit logging."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from automation.app_launcher import AppLauncher
from automation.browser import BrowserAutomation
from automation.file_manager import FileManager
from automation.media_control import MediaController
from core.errors import PermissionDeniedError, ToolExecutionError
from memory.long_term_memory import LongTermMemory, MemoryValidationError
from security.audit_log import AuditLogger
from security.permissions import PermissionManager, RiskLevel
from vision.document_qa import DocumentAnalyzer, DocumentTaskType
from vision.documents import DocumentService, DocumentValidationError
from vision.image_understanding import (
    ImageAnalysisMode,
    ImageUnderstandingError,
    ImageUnderstandingService,
)
from vision.object_detection import (
    DevicePreference,
    ObjectDetectionError,
    ObjectDetectionService,
)
from vision.ocr import OcrError, OcrService
from vision.scene_recognition import SceneRecognitionError, SceneRecognitionService
from vision.screenshot import ScreenRegion, ScreenshotService, VisionCaptureError
from vision.vision_provider import VisionProvider
from vision.visual_memory import VisualMemoryError, VisualMemoryService
from vision.webcam import WebcamError, WebcamService


class ToolOutput(BaseModel):
    """Standard validated output schema for all registered tools."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    implemented: bool = True
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


ToolHandler = Callable[[BaseModel], Awaitable[ToolOutput]]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Registered tool contract."""

    name: str
    description: str
    risk_level: RiskLevel
    input_schema: type[BaseModel]
    handler: ToolHandler
    implemented: bool = True


class EmptyInput(BaseModel):
    """Schema for parameterless tools."""

    model_config = ConfigDict(extra="forbid")


class AppOpenInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    app_name: str = Field(min_length=1, max_length=120)


class TargetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(min_length=1, max_length=512)


class QueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=512)


class MediaControlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(
        pattern=(
            "^(pause|resume|next|previous|stop|volume_up|volume_down|volume_set|"
            "mute|unmute|play_another|replay|repeat_on|repeat_off|"
            "seek_forward|seek_backward)$"
        )
    )
    volume_percent: int | None = Field(default=None, ge=0, le=100)


class YouTubeSelectInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=300)
    url: str = Field(min_length=10, max_length=512)
    channel: str = Field(default="YouTube", max_length=200)
    index: int = Field(default=1, ge=1, le=50)


class ContextSelectInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int | None = Field(default=None, ge=1, le=50)
    is_last: bool = False
    is_previous: bool = False
    open_containing: bool = False
    preferred_type: str | None = None
    action_verb: str = "open"


class PlatformSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    platform: str = Field(min_length=1, max_length=120)
    query: str = Field(min_length=1, max_length=512)


class FileSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", max_length=256)
    extension: str | None = None
    root: str | None = None


class FileSelectInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(ge=1, le=50)
    open_containing: bool = False


class FileDeleteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=512)


class SystemControlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_command: str = Field(min_length=1, max_length=256)


class OptionalQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = ""


class MemorySaveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=2000)
    category: str | None = None


class MemoryRetrieveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=512)


class MemoryUpdateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_id: int = Field(ge=1)
    content: str = Field(min_length=1, max_length=2000)
    category: str | None = None


class MemoryDeleteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_id: int | None = Field(default=None, ge=1)
    query: str | None = None


class ScreenshotCaptureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = "capture"
    mode: Literal["full", "window", "region"] = "full"
    region: dict[str, int] | None = None


class ImageAnalyzeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = "screen"
    query: str = Field(
        default="Describe what is currently visible on this screen.",
        min_length=1,
        max_length=1000,
    )
    screenshot_id: str | None = None
    mode: Literal["full", "window"] = "full"


class OcrExtractInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = "screen"
    screenshot_id: str | None = None
    image_id: str | None = None
    mode: Literal["full", "window"] = "full"
    language: str = "eng"


class DocumentAnalyzeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str | None = None
    task: DocumentTaskType = "qa"
    question: str = Field(default="", max_length=1000)


class ImageDescribeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str | None = None
    screenshot_id: str | None = None
    mode: Literal["describe", "objects", "scene", "chart_diagram", "screenshot"] = "describe"
    question: str = Field(default="", max_length=1000)


class ImageQuestionAnswerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str | None = None
    screenshot_id: str | None = None
    question: str = Field(min_length=1, max_length=1000)


class ImageCompareInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_image_id: str | None = None
    secondary_image_id: str | None = None
    primary_screenshot_id: str | None = None
    secondary_screenshot_id: str | None = None
    question: str = Field(
        default="What changed or differs between these two images?",
        max_length=1000,
    )


class ObjectDetectInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str | None = None
    screenshot_id: str | None = None
    prefer_screenshot: bool = False
    confidence_threshold: float = Field(default=0.4, ge=0.05, le=0.95)
    class_filter: list[str] = Field(default_factory=list)
    device: DevicePreference | None = None


class ObjectCountInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_class: str = Field(min_length=1, max_length=64)
    image_id: str | None = None
    screenshot_id: str | None = None
    confidence_threshold: float = Field(default=0.4, ge=0.05, le=0.95)
    device: DevicePreference | None = None


class SceneRecognizeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str | None = None
    screenshot_id: str | None = None
    device: DevicePreference | None = None


class CameraCaptureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["start", "capture", "status"] = "start"
    device_index: int = Field(default=0, ge=0, le=16)


class WebcamStopInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaceDetectInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VisualContextRetrieveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str | None = None
    conversation_id: str | None = None
    query: str = ""
    limit: int = Field(default=5, ge=1, le=20)


class VisualContextSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=200)
    conversation_id: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


class VisualContextCompareInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_item_id: str | None = None
    secondary_item_id: str | None = None
    conversation_id: str | None = None
    question: str = Field(
        default="Compare these two visuals clearly and explain key differences.",
        min_length=1,
        max_length=500,
    )


class VisualMemorySaveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str | None = None
    conversation_id: str | None = None
    custom_note: str = Field(default="", max_length=400)
    category: Literal["preference", "project", "personal", "fact", "workflow", "general"] = "fact"
    user_confirmed: bool = False


class VisualMemoryClearInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: str | None = None


class GenericActionInput(BaseModel):
    model_config = ConfigDict(extra="allow")


class ToolRegistry:
    """Central registry of authorized tools; prevents arbitrary code execution."""

    def __init__(
        self,
        permissions: PermissionManager,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._permissions = permissions
        self._audit = audit_logger
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        """Register a validated tool contract."""
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        """Lookup tool by exact registered name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """Describe registered tools and their risk levels."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "risk_level": t.risk_level.value,
                "implemented": t.implemented,
            }
            for t in self._tools.values()
        ]

    async def execute(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any],
        *,
        conversation_id: str | None = None,
        user_confirmed: bool = False,
    ) -> ToolOutput:
        """Validate schema, enforce permissions, execute tool, and audit result."""
        definition = self._tools.get(tool_name)
        if definition is None:
            if self._audit is not None:
                await self._audit.record(
                    conversation_id=conversation_id,
                    action_name=tool_name,
                    request_args=raw_arguments,
                    permission_result="blocked",
                    execution_result="skipped",
                    detail="Unregistered tool rejected",
                )
            raise PermissionDeniedError(f"Unauthorized or unknown tool '{tool_name}'.")

        try:
            validated = definition.input_schema.model_validate(raw_arguments)
        except ValidationError as exc:
            if self._audit is not None:
                await self._audit.record(
                    conversation_id=conversation_id,
                    action_name=tool_name,
                    request_args=raw_arguments,
                    permission_result="blocked",
                    execution_result="error",
                    detail=f"Schema validation failed: {exc}",
                )
            raise ToolExecutionError(f"Invalid arguments for '{tool_name}': {exc}") from exc

        decision = self._permissions.evaluate(
            tool_name,
            definition.risk_level,
            user_confirmed=user_confirmed,
        )
        if not decision.allowed:
            if self._audit is not None:
                await self._audit.record(
                    conversation_id=conversation_id,
                    action_name=tool_name,
                    request_args=validated.model_dump(),
                    permission_result=decision.result_code,
                    execution_result="skipped",
                    detail=decision.reason,
                )
            raise PermissionDeniedError(decision.reason)

        try:
            output = await definition.handler(validated)
        except PermissionDeniedError as exc:
            if self._audit is not None:
                await self._audit.record(
                    conversation_id=conversation_id,
                    action_name=tool_name,
                    request_args=validated.model_dump(),
                    permission_result="blocked",
                    execution_result="skipped",
                    detail=str(exc),
                )
            raise
        except Exception as exc:  # noqa: BLE001
            if self._audit is not None:
                await self._audit.record(
                    conversation_id=conversation_id,
                    action_name=tool_name,
                    request_args=validated.model_dump(),
                    permission_result=decision.result_code,
                    execution_result="error",
                    detail=str(exc),
                )
            raise ToolExecutionError(f"Tool '{tool_name}' failed: {exc}") from exc

        if self._audit is not None:
            await self._audit.record(
                conversation_id=conversation_id,
                action_name=tool_name,
                request_args=validated.model_dump(),
                permission_result=decision.result_code,
                execution_result="success" if output.success else "skipped",
                detail=output.message,
            )
        return output


def _planned_module_handler(phase: str, capability: str) -> ToolHandler:
    async def _handler(args: BaseModel) -> ToolOutput:
        return ToolOutput(
            success=False,
            implemented=False,
            message=(
                f"{capability} was planned and validated cleanly, "
                f"but OS execution is scheduled for {phase}."
            ),
            data={"scheduled_phase": phase, "validated_args": args.model_dump()},
        )

    return _handler


async def _get_current_time(_: BaseModel) -> ToolOutput:
    now = datetime.now()
    formatted = now.strftime("%I:%M %p").lstrip("0")
    return ToolOutput(
        success=True,
        implemented=True,
        message=f"The current local time is {formatted}.",
        data={"time": formatted, "iso": now.isoformat()},
    )


async def _get_current_date(_: BaseModel) -> ToolOutput:
    now = datetime.now()
    formatted = now.strftime("%A, %B %d, %Y")
    return ToolOutput(
        success=True,
        implemented=True,
        message=f"Today is {formatted}.",
        data={"date": formatted, "iso": now.date().isoformat()},
    )


def build_default_tool_registry(
    permissions: PermissionManager,
    audit_logger: AuditLogger | None = None,
    long_term_memory: LongTermMemory | None = None,
    app_launcher: AppLauncher | None = None,
    browser_automation: BrowserAutomation | None = None,
    file_manager: FileManager | None = None,
    media_controller: MediaController | None = None,
    screenshot_service: ScreenshotService | None = None,
    vision_provider: VisionProvider | None = None,
    ocr_service: OcrService | None = None,
    document_service: DocumentService | None = None,
    document_analyzer: DocumentAnalyzer | None = None,
    image_understanding: ImageUnderstandingService | None = None,
    object_detector: ObjectDetectionService | None = None,
    scene_recognizer: SceneRecognitionService | None = None,
    webcam_service: WebcamService | None = None,
    visual_memory: VisualMemoryService | None = None,
) -> ToolRegistry:
    """Create ToolRegistry populated with Phases 2-6 tools and future contracts."""
    registry = ToolRegistry(permissions=permissions, audit_logger=audit_logger)

    launcher = app_launcher or AppLauncher()
    browser = browser_automation or BrowserAutomation()
    files = file_manager or FileManager()
    media = media_controller or MediaController(browser=browser)

    registry.register(
        ToolDefinition(
            name="get_current_time",
            description="Return current local system time.",
            risk_level=RiskLevel.READ_ONLY,
            input_schema=EmptyInput,
            handler=_get_current_time,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_current_date",
            description="Return current local calendar date.",
            risk_level=RiskLevel.READ_ONLY,
            input_schema=EmptyInput,
            handler=_get_current_date,
            implemented=True,
        )
    )

    if long_term_memory is not None:

        async def _memory_save(args: BaseModel) -> ToolOutput:
            data = MemorySaveInput.model_validate(args.model_dump())
            try:
                saved = await long_term_memory.save_memory(
                    data.content,
                    category=data.category,
                    consent_given=True,
                )
            except MemoryValidationError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))
            return ToolOutput(
                success=True,
                implemented=True,
                message=f"I'll remember that ({saved['category']}): {saved['content']}",
                data={"memory": saved},
            )

        async def _memory_retrieve(args: BaseModel) -> ToolOutput:
            data = MemoryRetrieveInput.model_validate(args.model_dump())
            matches = await long_term_memory.search_memories(data.query, limit=5)
            if not matches:
                return ToolOutput(
                    success=True,
                    implemented=True,
                    message="I couldn't find any saved long-term memory matching that.",
                    data={"memories": []},
                )
            if len(matches) == 1:
                msg = f"From your saved memory: {matches[0]['content']}"
            else:
                lines = [
                    f"{i + 1}. [{m['category']}] {m['content']}" for i, m in enumerate(matches)
                ]
                msg = "Here is what I remember:\n" + "\n".join(lines)
            return ToolOutput(
                success=True,
                implemented=True,
                message=msg,
                data={"memories": matches},
            )

        async def _memory_update(args: BaseModel) -> ToolOutput:
            data = MemoryUpdateInput.model_validate(args.model_dump())
            updated = await long_term_memory.update_memory(
                data.memory_id,
                content=data.content,
                category=data.category,
            )
            if updated is None:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=f"Memory ID {data.memory_id} was not found.",
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=f"Updated memory #{updated['id']}: {updated['content']}",
                data={"memory": updated},
            )

        async def _memory_delete(args: BaseModel) -> ToolOutput:
            data = MemoryDeleteInput.model_validate(args.model_dump())
            target_id = data.memory_id
            if target_id is None and data.query:
                matches = await long_term_memory.search_memories(data.query, limit=1)
                if matches:
                    target_id = int(matches[0]["id"])
            if target_id is None:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message="No matching memory was found to delete.",
                )
            deleted = await long_term_memory.delete_memory(target_id)
            if not deleted:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=f"Memory ID {target_id} was not found.",
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=f"Deleted memory #{target_id}.",
                data={"deleted_id": target_id},
            )

        registry.register(
            ToolDefinition(
                name="memory_save",
                description="Save explicit long-term memory with user consent.",
                risk_level=RiskLevel.LOW,
                input_schema=MemorySaveInput,
                handler=_memory_save,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="memory_retrieve",
                description="Retrieve saved long-term memories.",
                risk_level=RiskLevel.READ_ONLY,
                input_schema=MemoryRetrieveInput,
                handler=_memory_retrieve,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="memory_update",
                description="Update an existing long-term memory.",
                risk_level=RiskLevel.LOW,
                input_schema=MemoryUpdateInput,
                handler=_memory_update,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="memory_delete",
                description="Delete an existing long-term memory.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=MemoryDeleteInput,
                handler=_memory_delete,
                implemented=True,
            )
        )

    # Phase 5: Real Windows application, browser, and file automation tools
    async def _open_app(args: BaseModel) -> ToolOutput:
        data = AppOpenInput.model_validate(args.model_dump())
        res = launcher.launch(data.app_name)
        return ToolOutput(
            success=res.launched,
            implemented=True,
            message=res.message,
            data={
                "app_id": res.app_id,
                "display_name": res.display_name,
                "target": res.target,
                "pid": res.pid,
            },
        )

    async def _open_website(args: BaseModel) -> ToolOutput:
        data = TargetInput.model_validate(args.model_dump())
        try:
            res = browser.open_website(data.target)
        except PermissionDeniedError as exc:
            # Handle unrecognized platforms honestly without opening arbitrary URLs
            if "not in the approved" in str(exc):
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        f"I could not find '{data.target}' in the approved platform registry or "
                        "installed desktop apps. Please provide its official https:// URL, add it "
                        "in Automation, or ask me to search Google for it."
                    ),
                    data={"action_kind": "not_found", "target": data.target},
                )
            raise
        return ToolOutput(
            success=res.opened,
            implemented=True,
            message=res.message,
            data={
                "action_kind": res.action_kind,
                "platform_id": res.platform_id,
                "label": res.label,
                "url": res.url,
                "requires_login": res.requires_login,
            },
        )

    async def _search_platform(args: BaseModel) -> ToolOutput:
        data = PlatformSearchInput.model_validate(args.model_dump())
        res = browser.search_platform(data.platform, data.query)
        return ToolOutput(
            success=res.opened,
            implemented=True,
            message=res.message,
            data={
                "action_kind": res.action_kind,
                "platform_id": res.platform_id,
                "label": res.label,
                "query": res.query,
                "url": res.url,
                "submitted_automatically": res.submitted_automatically,
                "requires_login": res.requires_login,
            },
        )

    async def _youtube_search(args: BaseModel) -> ToolOutput:
        data = QueryInput.model_validate(args.model_dump())
        res = media.search_youtube(data.query, limit=5)
        search_url = ""
        if res.success:
            yt_entry = browser.registry.get("youtube")
            if yt_entry:
                search_url = yt_entry.build_search_url(data.query) or yt_entry.base_url
                browser._launch_url(search_url)
        return ToolOutput(
            success=res.success,
            implemented=True,
            message=res.message,
            data={
                "url": search_url,
                "results": [
                    {
                        "index": v.index,
                        "title": v.title,
                        "url": v.url,
                        "channel": v.channel,
                        "duration_seconds": v.duration_seconds,
                    }
                    for v in res.results
                ],
            },
        )

    async def _youtube_play(args: BaseModel) -> ToolOutput:
        data = QueryInput.model_validate(args.model_dump())
        res = media.play_youtube(data.query)
        return ToolOutput(
            success=res.success,
            implemented=True,
            message=res.message,
            data={
                "playback_state": res.playback_state,
                "video": (
                    {"title": res.video.title, "url": res.video.url, "channel": res.video.channel}
                    if res.video
                    else None
                ),
            },
        )

    async def _media_control(args: BaseModel) -> ToolOutput:
        data = MediaControlInput.model_validate(args.model_dump())
        res = media.control(data.action, volume_percent=data.volume_percent)
        return ToolOutput(
            success=res.success,
            implemented=True,
            message=res.message,
            data={
                "action": res.action,
                "playback_state": res.playback_state,
                "volume_percent": res.volume_percent,
                "muted": res.muted,
            },
        )

    async def _youtube_select(args: BaseModel) -> ToolOutput:
        from automation.media_control import YouTubeVideo

        data = YouTubeSelectInput.model_validate(args.model_dump())
        if not data.url.startswith(("https://www.youtube.com/", "https://youtu.be/")):
            raise PermissionDeniedError("Blocked non-YouTube video URL in selection.")
        vid = YouTubeVideo(
            index=data.index,
            title=data.title,
            url=data.url,
            channel=data.channel,
            duration_seconds=None,
        )
        res = media.play_video(vid)
        return ToolOutput(
            success=res.success,
            implemented=True,
            message=res.message,
            data={
                "playback_state": res.playback_state,
                "video": (
                    {"title": res.video.title, "url": res.video.url, "channel": res.video.channel}
                    if res.video
                    else None
                ),
            },
        )

    async def _google_search(args: BaseModel) -> ToolOutput:
        data = QueryInput.model_validate(args.model_dump())
        res = browser.google_search(data.query)
        return ToolOutput(
            success=res.opened,
            implemented=True,
            message=res.message,
            data={"label": res.label, "url": res.url},
        )

    async def _file_search(args: BaseModel) -> ToolOutput:
        data = FileSearchInput.model_validate(args.model_dump())
        matches = files.search(data.query, extension=data.extension, root=data.root, limit=10)
        if not matches:
            return ToolOutput(
                success=True,
                implemented=True,
                message="I didn't find any matching files or folders.",
                data={"results": []},
            )
        lines = [f"{m.index}. {m.name} ({'folder' if m.is_dir else 'file'})" for m in matches]
        summary = f"I found {len(matches)} results:\n" + "\n".join(lines)
        return ToolOutput(
            success=True,
            implemented=True,
            message=summary,
            data={
                "results": [
                    {
                        "index": m.index,
                        "name": m.name,
                        "path": m.path,
                        "parent_dir": m.parent_dir,
                        "is_dir": m.is_dir,
                        "size_bytes": m.size_bytes,
                    }
                    for m in matches
                ]
            },
        )

    async def _file_open(args: BaseModel) -> ToolOutput:
        data = TargetInput.model_validate(args.model_dump())
        ok, path_str, msg = files.open_target(data.target)
        return ToolOutput(
            success=ok,
            implemented=True,
            message=msg,
            data={"path": path_str},
        )

    async def _file_select(args: BaseModel) -> ToolOutput:
        data = FileSelectInput.model_validate(args.model_dump())
        ok, match, msg = files.select_result(data.index, open_containing=data.open_containing)
        return ToolOutput(
            success=ok,
            implemented=True,
            message=msg,
            data={"path": match.path if match else ""},
        )

    async def _context_select_fallback(args: BaseModel) -> ToolOutput:
        data = ContextSelectInput.model_validate(args.model_dump())
        if data.index is not None:
            ok, match, msg = files.select_result(
                data.index, open_containing=data.open_containing
            )
            return ToolOutput(
                success=ok,
                implemented=True,
                message=msg,
                data={"path": match.path if match else ""},
            )
        return ToolOutput(
            success=False,
            implemented=True,
            message="There are no recent search results in this conversation to select from.",
        )

    async def _file_delete(args: BaseModel) -> ToolOutput:
        data = FileDeleteInput.model_validate(args.model_dump())
        ok, msg = files.delete_path(data.path, user_confirmed=True)
        return ToolOutput(success=ok, implemented=True, message=msg, data={"path": data.path})

    registry.register(
        ToolDefinition(
            name="open_app",
            description="Launch an allowlisted Windows application.",
            risk_level=RiskLevel.LOW,
            input_schema=AppOpenInput,
            handler=_open_app,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="open_platform",
            description="Open a registered platform or validated official website.",
            risk_level=RiskLevel.LOW,
            input_schema=TargetInput,
            handler=_open_website,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="open_website",
            description="Open a validated website URL.",
            risk_level=RiskLevel.LOW,
            input_schema=TargetInput,
            handler=_open_website,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="search_platform",
            description="Search inside a specific web or AI platform.",
            risk_level=RiskLevel.LOW,
            input_schema=PlatformSearchInput,
            handler=_search_platform,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="youtube_search",
            description="Search YouTube videos via yt-dlp and open search results.",
            risk_level=RiskLevel.LOW,
            input_schema=QueryInput,
            handler=_youtube_search,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="youtube_play",
            description="Play a requested song or video on YouTube.",
            risk_level=RiskLevel.LOW,
            input_schema=QueryInput,
            handler=_youtube_play,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="youtube_select",
            description="Play a specific previously searched YouTube video result.",
            risk_level=RiskLevel.LOW,
            input_schema=YouTubeSelectInput,
            handler=_youtube_select,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="media_control",
            description="Control media playback, volume step, mute, and unmute.",
            risk_level=RiskLevel.LOW,
            input_schema=MediaControlInput,
            handler=_media_control,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="youtube_control",
            description="Control media playback state.",
            risk_level=RiskLevel.LOW,
            input_schema=MediaControlInput,
            handler=_media_control,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="google_search",
            description="Search Google in the default browser.",
            risk_level=RiskLevel.LOW,
            input_schema=QueryInput,
            handler=_google_search,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="file_search",
            description="Search files and folders.",
            risk_level=RiskLevel.READ_ONLY,
            input_schema=FileSearchInput,
            handler=_file_search,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="file_open",
            description="Open a validated file or folder.",
            risk_level=RiskLevel.LOW,
            input_schema=TargetInput,
            handler=_file_open,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="file_select",
            description="Select a numbered file search result.",
            risk_level=RiskLevel.LOW,
            input_schema=FileSelectInput,
            handler=_file_select,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="context_select",
            description="Resolve and execute an ordinal contextual selection from session results.",
            risk_level=RiskLevel.LOW,
            input_schema=ContextSelectInput,
            handler=_context_select_fallback,
            implemented=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="file_delete",
            description="Delete a file after explicit confirmation.",
            risk_level=RiskLevel.CRITICAL,
            input_schema=FileDeleteInput,
            handler=_file_delete,
            implemented=True,
        )
    )

    if screenshot_service is not None:
        async def _screenshot_capture(args: BaseModel) -> ToolOutput:
            data = ScreenshotCaptureInput.model_validate(args.model_dump())
            reg_obj = (
                ScreenRegion(
                    x=int(data.region["x"]),
                    y=int(data.region["y"]),
                    width=int(data.region["width"]),
                    height=int(data.region["height"]),
                )
                if data.region is not None
                else None
            )
            try:
                rec = screenshot_service.capture(mode=data.mode, region=reg_obj)
            except VisionCaptureError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))
            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    f"Captured {rec.mode} screenshot ({rec.width}x{rec.height}) "
                    f"of {rec.window_title}."
                ),
                data={"screenshot": rec.to_public_dict()},
            )

        registry.register(
            ToolDefinition(
                name="screenshot_capture",
                description="Capture full desktop, active window, or selected screen region.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ScreenshotCaptureInput,
                handler=_screenshot_capture,
                implemented=True,
            )
        )

    if screenshot_service is not None and vision_provider is not None:
        async def _image_analyze(args: BaseModel) -> ToolOutput:
            data = ImageAnalyzeInput.model_validate(args.model_dump())
            try:
                if data.screenshot_id:
                    rec = screenshot_service.get_record(data.screenshot_id)
                else:
                    rec = screenshot_service.capture(mode=data.mode)
                raw_bytes = screenshot_service.get_image_bytes(rec.id)
            except VisionCaptureError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            res = await vision_provider.analyze_image(raw_bytes, data.query)
            if not res.success:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=res.error_message or "Screen analysis failed.",
                    data={
                        "screenshot": rec.to_public_dict(),
                        "error_code": res.error_code,
                    },
                )
            updated = screenshot_service.update_analysis(
                rec.id,
                question=data.query,
                answer=res.answer,
                model_used=res.model_used or "",
            )
            return ToolOutput(
                success=True,
                implemented=True,
                message=res.answer,
                data={
                    "screenshot": updated,
                    "model_used": res.model_used,
                    "latency_ms": res.latency_ms,
                },
            )

        registry.register(
            ToolDefinition(
                name="image_analyze",
                description="Capture and analyze screen or screenshot using Vision AI.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ImageAnalyzeInput,
                handler=_image_analyze,
                implemented=True,
            )
        )

    if screenshot_service is not None and ocr_service is not None:

        async def _ocr_extract(args: BaseModel) -> ToolOutput:
            data = OcrExtractInput.model_validate(args.model_dump())
            try:
                if data.image_id and image_understanding is not None:
                    raw_bytes = image_understanding.get_image_bytes(data.image_id)
                    ocr_res = ocr_service.extract_from_bytes(raw_bytes, language=data.language)
                    img_meta = image_understanding.get_record(data.image_id)
                    src_label = f"uploaded image ({img_meta.filename})"
                    rec_dict: dict[str, Any] = img_meta.to_public_dict()
                elif data.target == "image" and image_understanding is not None:
                    imgs = image_understanding.list_images()
                    if not imgs:
                        return ToolOutput(
                            success=False,
                            implemented=True,
                            message=(
                                "No image is uploaded yet. Please upload an image in Vision -> "
                                "Image Understanding or OCR & Documents first."
                            ),
                        )
                    img_id = str(imgs[0]["id"])
                    raw_bytes = image_understanding.get_image_bytes(img_id)
                    ocr_res = ocr_service.extract_from_bytes(raw_bytes, language=data.language)
                    src_label = f"image ({imgs[0]['filename']})"
                    rec_dict = dict(imgs[0])
                else:
                    if data.screenshot_id:
                        rec = screenshot_service.get_record(data.screenshot_id)
                    else:
                        rec = screenshot_service.capture(mode=data.mode)
                    raw_bytes = screenshot_service.get_image_bytes(rec.id)
                    ocr_res = ocr_service.extract_from_bytes(raw_bytes, language=data.language)
                    src_label = f"{rec.mode} capture ({rec.window_title})"
                    rec_dict = rec.to_public_dict()
            except (VisionCaptureError, ImageUnderstandingError, OcrError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            if not ocr_res.text:
                msg = f"No readable text found in {src_label}."
            else:
                preview = ocr_res.text[:600] + ("..." if len(ocr_res.text) > 600 else "")
                msg = (
                    f"Extracted {ocr_res.word_count} word(s) locally via Tesseract "
                    f"(avg confidence {ocr_res.mean_confidence:.1f}%):\n{preview}"
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=msg,
                data={
                    "screenshot": rec_dict if data.target != "image" else None,
                    "source_label": src_label,
                    "ocr": ocr_res.to_dict(include_words=False),
                },
            )

        registry.register(
            ToolDefinition(
                name="ocr_extract",
                description="Extract text locally from screen, screenshot, or image via OCR.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=OcrExtractInput,
                handler=_ocr_extract,
                implemented=True,
            )
        )

    if document_service is not None and document_analyzer is not None:

        async def _document_analyze(args: BaseModel) -> ToolOutput:
            data = DocumentAnalyzeInput.model_validate(args.model_dump())
            try:
                target_id = data.doc_id
                if not target_id:
                    docs = document_service.list_documents()
                    if not docs:
                        return ToolOutput(
                            success=False,
                            implemented=True,
                            message=(
                                "No document or PDF has been uploaded yet. Please open Vision -> "
                                "OCR & Documents to upload a file first."
                            ),
                        )
                    target_id = str(docs[0]["id"])
                rec = document_service.get_record(target_id)
                pages = document_service.get_pages(target_id)
            except DocumentValidationError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            out = await document_analyzer.analyze(
                rec,
                pages,
                task=data.task,
                question=data.question,
            )
            if not out.success:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=out.error_message or "Document analysis failed.",
                    data={"document": rec.to_public_dict(), "error_code": out.error_code},
                )
            document_service.update_ai_result(
                target_id,
                task=data.task,
                answer=out.answer,
                model=out.model_used or "",
            )
            return ToolOutput(
                success=True,
                implemented=True,
                message=out.answer,
                data={
                    "document": rec.to_public_dict(),
                    "task": data.task,
                    "model_used": out.model_used,
                    "sent_chars": out.sent_chars,
                    "truncated": out.truncated,
                },
            )

        registry.register(
            ToolDefinition(
                name="document_analyze",
                description="Read, summarize, or answer questions about an uploaded PDF/document.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=DocumentAnalyzeInput,
                handler=_document_analyze,
                implemented=True,
            )
        )

    if image_understanding is not None:

        def _resolve_single_image(
            image_id: str | None, screenshot_id: str | None
        ) -> tuple[bytes, str | None] | None:
            if image_id:
                return image_understanding.get_image_bytes(image_id), image_id
            if screenshot_id and screenshot_service is not None:
                return screenshot_service.get_image_bytes(screenshot_id), None
            imgs = image_understanding.list_images()
            if imgs:
                iid = str(imgs[0]["id"])
                return image_understanding.get_image_bytes(iid), iid
            if screenshot_service is not None:
                shots = screenshot_service.list_screenshots()
                if shots:
                    return screenshot_service.get_image_bytes(str(shots[0]["id"])), None
            return None

        async def _run_single_understanding(
            *,
            image_id: str | None,
            screenshot_id: str | None,
            mode: ImageAnalysisMode,
            question: str,
        ) -> ToolOutput:
            try:
                resolved = _resolve_single_image(image_id, screenshot_id)
            except (ImageUnderstandingError, VisionCaptureError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))
            if resolved is None:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        "No image or screenshot is selected yet. Please upload an image in "
                        "Vision -> Image Understanding or capture a screenshot first."
                    ),
                )
            raw_bytes, used_img_id = resolved
            out = await image_understanding.analyze_bytes(
                raw_bytes, mode=mode, question=question, image_id=used_img_id
            )
            if not out.success:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=out.error_message or "Image analysis failed.",
                    data=out.to_dict(),
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=out.raw_answer,
                data=out.to_dict(),
            )

        async def _image_describe(args: BaseModel) -> ToolOutput:
            data = ImageDescribeInput.model_validate(args.model_dump())
            return await _run_single_understanding(
                image_id=data.image_id,
                screenshot_id=data.screenshot_id,
                mode=data.mode,
                question=data.question,
            )

        async def _image_qa(args: BaseModel) -> ToolOutput:
            data = ImageQuestionAnswerInput.model_validate(args.model_dump())
            return await _run_single_understanding(
                image_id=data.image_id,
                screenshot_id=data.screenshot_id,
                mode="qa",
                question=data.question,
            )

        async def _image_compare(args: BaseModel) -> ToolOutput:
            data = ImageCompareInput.model_validate(args.model_dump())
            try:
                first: bytes | None = None
                second: bytes | None = None
                primary_id: str | None = None

                if data.primary_image_id:
                    first = image_understanding.get_image_bytes(data.primary_image_id)
                    primary_id = data.primary_image_id
                elif data.primary_screenshot_id and screenshot_service is not None:
                    first = screenshot_service.get_image_bytes(data.primary_screenshot_id)

                if data.secondary_image_id:
                    second = image_understanding.get_image_bytes(data.secondary_image_id)
                elif data.secondary_screenshot_id and screenshot_service is not None:
                    second = screenshot_service.get_image_bytes(data.secondary_screenshot_id)

                if first is None or second is None:
                    imgs = image_understanding.list_images()
                    shots = (
                        screenshot_service.list_screenshots()
                        if screenshot_service is not None
                        else []
                    )
                    if len(imgs) >= 2 and first is None and second is None:
                        primary_id = str(imgs[0]["id"])
                        first = image_understanding.get_image_bytes(primary_id)
                        second = image_understanding.get_image_bytes(str(imgs[1]["id"]))
                    elif len(shots) >= 2 and first is None and second is None:
                        first = screenshot_service.get_image_bytes(str(shots[0]["id"]))
                        second = screenshot_service.get_image_bytes(str(shots[1]["id"]))
            except (ImageUnderstandingError, VisionCaptureError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            if first is None or second is None:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        "Please select or upload two images (or capture two screenshots) "
                        "to compare."
                    ),
                )

            out = await image_understanding.compare_bytes(
                first,
                second,
                question=data.question,
                primary_image_id=primary_id,
            )
            if not out.success:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=out.error_message or "Image comparison failed.",
                    data=out.to_dict(),
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=out.raw_answer,
                data=out.to_dict(),
            )

        registry.register(
            ToolDefinition(
                name="image_describe",
                description="Describe an uploaded image, objects, scene, or diagram.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ImageDescribeInput,
                handler=_image_describe,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="image_question_answer",
                description="Answer a question about an uploaded image or screenshot.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ImageQuestionAnswerInput,
                handler=_image_qa,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="image_compare",
                description="Compare two uploaded images or screenshots visually.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ImageCompareInput,
                handler=_image_compare,
                implemented=True,
            )
        )

    def _resolve_local_vision_image(
        image_id: str | None,
        screenshot_id: str | None,
        *,
        prefer_screenshot: bool = False,
    ) -> tuple[bytes, str] | None:
        if image_id and image_understanding is not None:
            rec = image_understanding.get_record(image_id)
            return image_understanding.get_image_bytes(image_id), rec.filename
        if screenshot_id and screenshot_service is not None:
            rec = screenshot_service.get_record(screenshot_id)
            return screenshot_service.get_image_bytes(screenshot_id), rec.window_title
        if prefer_screenshot and screenshot_service is not None:
            shots = screenshot_service.list_screenshots()
            if shots:
                sid = str(shots[0]["id"])
                return screenshot_service.get_image_bytes(sid), str(
                    shots[0].get("window_title", "screenshot.png")
                )
        if image_understanding is not None:
            imgs = image_understanding.list_images()
            if imgs:
                iid = str(imgs[0]["id"])
                return image_understanding.get_image_bytes(iid), str(imgs[0]["filename"])
        if screenshot_service is not None:
            shots = screenshot_service.list_screenshots()
            if shots:
                sid = str(shots[0]["id"])
                return screenshot_service.get_image_bytes(sid), str(
                    shots[0].get("window_title", "screenshot.png")
                )
        return None

    if object_detector is not None:

        async def _object_detect(args: BaseModel) -> ToolOutput:
            data = ObjectDetectInput.model_validate(args.model_dump())
            try:
                resolved = _resolve_local_vision_image(
                    data.image_id,
                    data.screenshot_id,
                    prefer_screenshot=data.prefer_screenshot,
                )
                if resolved is None:
                    return ToolOutput(
                        success=False,
                        implemented=True,
                        message=(
                            "No uploaded image or captured screenshot is available. "
                            "Please upload an image or capture a screenshot first."
                        ),
                    )
                raw_bytes, src_name = resolved
                rec = object_detector.detect_bytes(
                    raw_bytes,
                    source_name=src_name,
                    confidence_threshold=data.confidence_threshold,
                    class_filter=data.class_filter,
                    device=data.device,
                )
            except (ObjectDetectionError, ImageUnderstandingError, VisionCaptureError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            if rec.total_count == 0:
                msg = (
                    f"No objects detected above {rec.confidence_threshold * 100:.0f}% "
                    f"({rec.execution_provider}, {rec.inference_ms:.1f} ms)."
                )
            else:
                summary_parts = [f"{cnt} {cls}" for cls, cnt in rec.counts_by_class.items()]
                msg = (
                    f"Detected {rec.total_count} object(s) using {rec.model_name} on "
                    f"{rec.execution_provider} ({rec.inference_ms:.1f} ms): "
                    + ", ".join(summary_parts)
                    + "."
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=msg,
                data=rec.to_public_dict(),
            )

        async def _object_count(args: BaseModel) -> ToolOutput:
            data = ObjectCountInput.model_validate(args.model_dump())
            try:
                resolved = _resolve_local_vision_image(data.image_id, data.screenshot_id)
                if resolved is None:
                    return ToolOutput(
                        success=False,
                        implemented=True,
                        message=(
                            "No uploaded image or captured screenshot is available. "
                            "Please upload an image or capture a screenshot first."
                        ),
                    )
                raw_bytes, src_name = resolved
                rec = object_detector.detect_bytes(
                    raw_bytes,
                    source_name=src_name,
                    confidence_threshold=data.confidence_threshold,
                    class_filter=[data.target_class],
                    device=data.device,
                )
            except (ObjectDetectionError, ImageUnderstandingError, VisionCaptureError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    f"Counted {rec.total_count} '{data.target_class}' instance(s) "
                    f"({rec.execution_provider}, {rec.inference_ms:.1f} ms)."
                ),
                data=rec.to_public_dict(),
            )

        registry.register(
            ToolDefinition(
                name="object_detect",
                description="Detect objects, bounding boxes, and counts locally via YOLOX-S.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ObjectDetectInput,
                handler=_object_detect,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="object_count",
                description="Count instances of a target object class locally via YOLOX-S.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=ObjectCountInput,
                handler=_object_count,
                implemented=True,
            )
        )

    if scene_recognizer is not None:

        async def _scene_recognize(args: BaseModel) -> ToolOutput:
            data = SceneRecognizeInput.model_validate(args.model_dump())
            try:
                resolved = _resolve_local_vision_image(data.image_id, data.screenshot_id)
                if resolved is None:
                    return ToolOutput(
                        success=False,
                        implemented=True,
                        message=(
                            "No uploaded image or captured screenshot is available. "
                            "Please upload an image or capture a screenshot first."
                        ),
                    )
                raw_bytes, _ = resolved
                res = scene_recognizer.classify_bytes(raw_bytes, device=data.device)
            except (SceneRecognitionError, ImageUnderstandingError, VisionCaptureError) as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            if not res.success:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=res.error_message or res.explanation,
                    data=res.to_dict(),
                )
            return ToolOutput(
                success=True,
                implemented=True,
                message=res.explanation,
                data=res.to_dict(),
            )

        registry.register(
            ToolDefinition(
                name="scene_recognize",
                description="Classify broad scene category locally via Places365-ResNet18.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=SceneRecognizeInput,
                handler=_scene_recognize,
                implemented=True,
            )
        )

    if webcam_service is not None:

        async def _camera_capture(args: BaseModel) -> ToolOutput:
            data = CameraCaptureInput.model_validate(args.model_dump())
            try:
                devices = await asyncio.to_thread(webcam_service.discover_devices, refresh=False)
                if not devices and data.action == "start":
                    # Attempt explicit probe once before failing clearly
                    devices = await asyncio.to_thread(
                        webcam_service.discover_devices, refresh=True
                    )
                    if not devices:
                        return ToolOutput(
                            success=False,
                            implemented=True,
                            message=(
                                "No connected webcam was detected on this computer. "
                                "Connect a camera or check Windows camera privacy permissions."
                            ),
                        )
                status = await asyncio.to_thread(
                    webcam_service.start, device_index=data.device_index
                )
            except WebcamError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))

            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    f"Webcam '{status['device_name']}' is now active "
                    f"({status['resolution']['width']}x{status['resolution']['height']})."
                ),
                data=status,
            )

        async def _webcam_stop(_args: BaseModel) -> ToolOutput:
            status = await asyncio.to_thread(webcam_service.stop)
            return ToolOutput(
                success=True,
                implemented=True,
                message="Webcam stopped and hardware camera device released.",
                data=status,
            )

        async def _face_detect(_args: BaseModel) -> ToolOutput:
            status = webcam_service.status()
            if not status["active"]:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        "The webcam is currently off. Say 'Start webcam' with permission "
                        "or enable Webcam Vision in the Vision page first."
                    ),
                    data=status,
                )
            count = int(status["face_count"])
            if count == 0:
                msg = "Webcam is active; no faces are currently visible in frame."
            else:
                regions = ", ".join(str(f["frame_region"]) for f in status["faces"])
                msg = (
                    f"Detected {count} face(s) in front of the camera ({regions}) "
                    f"at {status['actual_fps']} FPS."
                )
            return ToolOutput(success=True, implemented=True, message=msg, data=status)

        registry.register(
            ToolDefinition(
                name="camera_capture",
                description="Explicitly start webcam vision and live face tracking.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=CameraCaptureInput,
                handler=_camera_capture,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="webcam_stop",
                description="Immediately stop active webcam stream and release hardware.",
                risk_level=RiskLevel.READ_ONLY,
                input_schema=WebcamStopInput,
                handler=_webcam_stop,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="face_detect",
                description="Report live face count and positions from active webcam.",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=FaceDetectInput,
                handler=_face_detect,
                implemented=True,
            )
        )

    if visual_memory is not None:

        async def _visual_context_retrieve(args: BaseModel) -> ToolOutput:
            data = VisualContextRetrieveInput.model_validate(args.model_dump())
            if data.item_id:
                item = await visual_memory.get_item(data.item_id)
                if item is None:
                    return ToolOutput(
                        success=False,
                        implemented=True,
                        message=(
                            "Visual context item not found or has already expired or been deleted."
                        ),
                    )
                return ToolOutput(
                    success=True,
                    implemented=True,
                    message=visual_memory.format_for_prompt(item),
                    data={"item": item},
                )
            if data.query.strip():
                res = await visual_memory.resolve_reference(
                    data.query, conversation_id=data.conversation_id
                )
                if res.status == "resolved" and res.item is not None:
                    return ToolOutput(
                        success=True,
                        implemented=True,
                        message=visual_memory.format_for_prompt(res.item),
                        data={"item": res.item, "status": res.status},
                    )
                return ToolOutput(
                    success=res.status == "ambiguous",
                    implemented=True,
                    message=res.message or "No matching visual context found.",
                    data={"status": res.status, "candidates": res.candidates},
                )
            items = await visual_memory.list_context(
                conversation_id=data.conversation_id, limit=data.limit
            )
            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    f"Retrieved {len(items)} active temporary visual context item(s)."
                    if items
                    else "No active visual context items in this session."
                ),
                data={"items": items, "count": len(items)},
            )

        async def _visual_context_search(args: BaseModel) -> ToolOutput:
            data = VisualContextSearchInput.model_validate(args.model_dump())
            matches = await visual_memory.search_context(
                data.query, conversation_id=data.conversation_id, limit=data.limit
            )
            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    f"Found {len(matches)} matching visual context item(s)."
                    if matches
                    else f"No visual context matched '{data.query}'."
                ),
                data={"items": matches, "count": len(matches)},
            )

        async def _visual_context_compare(args: BaseModel) -> ToolOutput:
            data = VisualContextCompareInput.model_validate(args.model_dump())
            first_item: dict[str, Any] | None = None
            second_item: dict[str, Any] | None = None
            if data.primary_item_id and data.secondary_item_id:
                first_item = await visual_memory.get_item(data.primary_item_id)
                second_item = await visual_memory.get_item(data.secondary_item_id)
            else:
                res = await visual_memory.resolve_reference(
                    "compare " + data.question, conversation_id=data.conversation_id
                )
                first_item = res.item
                second_item = res.secondary_item
            if first_item is None or second_item is None:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        "At least two active visual items are required for comparison "
                        "(earlier items may have expired or been deleted)."
                    ),
                )

            bytes_a = visual_memory.get_source_image_bytes(first_item)
            bytes_b = visual_memory.get_source_image_bytes(second_item)
            if bytes_a and bytes_b and image_understanding is not None:
                out = await image_understanding.compare_bytes(
                    bytes_a,
                    bytes_b,
                    question=data.question,
                    primary_image_id=first_item["source_ref_id"] or None,
                )
                if out.success:
                    return ToolOutput(
                        success=True,
                        implemented=True,
                        message=out.raw_answer,
                        data={
                            "analysis": out.to_dict(),
                            "primary_item": first_item,
                            "secondary_item": second_item,
                        },
                    )
            return ToolOutput(
                success=True,
                implemented=True,
                message=(
                    "Structured metadata comparison:\n[Primary]\n"
                    + visual_memory.format_for_prompt(first_item)
                    + "\n\n[Secondary]\n"
                    + visual_memory.format_for_prompt(second_item)
                ),
                data={"primary_item": first_item, "secondary_item": second_item},
            )

        async def _visual_memory_save(args: BaseModel) -> ToolOutput:
            data = VisualMemorySaveInput.model_validate(args.model_dump())
            if not data.user_confirmed:
                return ToolOutput(
                    success=False,
                    implemented=True,
                    message=(
                        "Explicit user confirmation is required to save a visual summary "
                        "to permanent long-term memory."
                    ),
                    data={"requires_confirmation": True},
                )
            target_id = data.item_id
            if not target_id:
                recent = await visual_memory.list_context(
                    conversation_id=data.conversation_id, limit=1
                )
                if not recent:
                    return ToolOutput(
                        success=False,
                        implemented=True,
                        message="No active visual context item available to save.",
                    )
                target_id = str(recent[0]["id"])
            try:
                saved = await visual_memory.save_to_long_term_memory(
                    target_id,
                    user_confirmed=True,
                    custom_note=data.custom_note,
                    category=data.category,
                )
            except VisualMemoryError as exc:
                return ToolOutput(success=False, implemented=True, message=str(exc))
            return ToolOutput(
                success=True,
                implemented=True,
                message="Saved visual summary cleanly to permanent long-term memory.",
                data=saved,
            )

        async def _visual_memory_clear(args: BaseModel) -> ToolOutput:
            data = VisualMemoryClearInput.model_validate(args.model_dump())
            cleared = await visual_memory.clear_session(conversation_id=data.conversation_id)
            return ToolOutput(
                success=True,
                implemented=True,
                message=f"Cleared {cleared} temporary visual session context item(s).",
                data={"cleared": cleared},
            )

        registry.register(
            ToolDefinition(
                name="visual_context_retrieve",
                description="Retrieve recent temporary visual session context items.",
                risk_level=RiskLevel.READ_ONLY,
                input_schema=VisualContextRetrieveInput,
                handler=_visual_context_retrieve,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="visual_context_search",
                description="Search recent temporary visual session summaries and tags.",
                risk_level=RiskLevel.READ_ONLY,
                input_schema=VisualContextSearchInput,
                handler=_visual_context_search,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="visual_context_compare",
                description="Compare two visual session items (screenshots or images).",
                risk_level=RiskLevel.SENSITIVE,
                input_schema=VisualContextCompareInput,
                handler=_visual_context_compare,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="visual_memory_save",
                description=(
                    "Save an approved text summary of a visual item into permanent "
                    "long-term memory after explicit user consent."
                ),
                risk_level=RiskLevel.SENSITIVE,
                input_schema=VisualMemorySaveInput,
                handler=_visual_memory_save,
                implemented=True,
            )
        )
        registry.register(
            ToolDefinition(
                name="visual_memory_clear",
                description=(
                    "Clear temporary visual session context without deleting permanent data."
                ),
                risk_level=RiskLevel.LOW,
                input_schema=VisualMemoryClearInput,
                handler=_visual_memory_clear,
                implemented=True,
            )
        )

    future_contracts: list[tuple[str, str, RiskLevel, type[BaseModel], str]] = [
        (
            "system_info",
            "Read live CPU, RAM, disk, and battery metrics.",
            RiskLevel.READ_ONLY,
            OptionalQueryInput,
            "Phase 7",
        ),
        (
            "system_control",
            "Control volume, brightness, or system state.",
            RiskLevel.SENSITIVE,
            SystemControlInput,
            "Phase 7",
        ),
        ("note_manage", "Create or manage notes.", RiskLevel.LOW, GenericActionInput, "Phase 10"),
        ("task_manage", "Create or manage tasks.", RiskLevel.LOW, GenericActionInput, "Phase 10"),
        (
            "reminder_manage",
            "Create or manage reminders.",
            RiskLevel.LOW,
            GenericActionInput,
            "Phase 10",
        ),
        (
            "email_draft",
            "Draft or send email.",
            RiskLevel.SENSITIVE,
            GenericActionInput,
            "Phase 10",
        ),
    ]

    if screenshot_service is None:
        future_contracts.append(
            (
                "screenshot_capture",
                "Capture screen snapshot.",
                RiskLevel.SENSITIVE,
                ScreenshotCaptureInput,
                "Phase 9.1",
            )
        )
    if screenshot_service is None or vision_provider is None:
        future_contracts.append(
            (
                "image_analyze",
                "Analyze screenshot or camera image.",
                RiskLevel.SENSITIVE,
                ImageAnalyzeInput,
                "Phase 9.1",
            )
        )
    if screenshot_service is None or ocr_service is None:
        future_contracts.append(
            (
                "ocr_extract",
                "Extract text from an image.",
                RiskLevel.SENSITIVE,
                OcrExtractInput,
                "Phase 9.2",
            )
        )
    if webcam_service is None:
        future_contracts.append(
            (
                "camera_capture",
                "Capture camera frame.",
                RiskLevel.SENSITIVE,
                CameraCaptureInput,
                "Phase 9.5",
            )
        )

    if long_term_memory is None:
        future_contracts.extend(
            [
                (
                    "memory_save",
                    "Save explicit long-term memory.",
                    RiskLevel.LOW,
                    MemorySaveInput,
                    "Phase 3",
                ),
                (
                    "memory_retrieve",
                    "Retrieve saved long-term memory.",
                    RiskLevel.READ_ONLY,
                    MemoryRetrieveInput,
                    "Phase 3",
                ),
                (
                    "memory_update",
                    "Update saved long-term memory.",
                    RiskLevel.LOW,
                    MemoryUpdateInput,
                    "Phase 3",
                ),
                (
                    "memory_delete",
                    "Delete saved long-term memory.",
                    RiskLevel.SENSITIVE,
                    MemoryDeleteInput,
                    "Phase 3",
                ),
            ]
        )

    for name, desc, risk, schema, phase in future_contracts:
        registry.register(
            ToolDefinition(
                name=name,
                description=desc,
                risk_level=risk,
                input_schema=schema,
                handler=_planned_module_handler(phase, desc.rstrip(".")),
                implemented=False,
            )
        )

    return registry
