"""REST routes for Windows app automation, browser actions, and file management."""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from automation.platform_registry import PlatformCategory
from core.errors import PermissionDeniedError, ToolExecutionError

router = APIRouter(tags=["automation"])


class LaunchAppRequest(BaseModel):
    app_name: str = Field(min_length=1, max_length=120)


class OpenWebsiteRequest(BaseModel):
    target: str = Field(min_length=1, max_length=512)


class GoogleSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=512)


class PlatformSearchRequest(BaseModel):
    platform: str = Field(min_length=1, max_length=120)
    query: str = Field(min_length=1, max_length=512)


class CustomPlatformRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    base_url: str = Field(min_length=8, max_length=300)
    category: PlatformCategory = PlatformCategory.CUSTOM
    search_url_template: str | None = Field(default=None, max_length=400)
    aliases: list[str] = Field(default_factory=list)


class MediaQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)


class MediaControlRequest(BaseModel):
    action: str = Field(
        pattern="^(pause|resume|next|previous|stop|volume_up|volume_down|mute|unmute)$"
    )


class FileOpenRequest(BaseModel):
    target: str = Field(min_length=1, max_length=512)


class FileSelectRequest(BaseModel):
    index: int = Field(ge=1, le=50)
    open_containing: bool = False


class FileDeleteRequest(BaseModel):
    path: str = Field(min_length=1, max_length=512)
    confirmed: bool = False


@router.get("/api/automation/apps")
async def list_supported_apps(container: ContainerDep) -> dict[str, object]:
    """List supported Windows applications and their local availability."""
    return {"apps": container.app_launcher.list_apps()}


@router.post("/api/automation/apps/launch")
async def launch_app(body: LaunchAppRequest, container: ContainerDep) -> dict[str, object]:
    """Launch an allowlisted Windows app via ToolRegistry."""
    try:
        out = await container.tool_registry.execute("open_app", {"app_name": body.app_name})
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/automation/websites")
async def list_approved_websites(
    container: ContainerDep,
    category: str = Query(default="", max_length=40),
) -> dict[str, object]:
    """List registered platforms, optionally filtered by category."""
    return {"websites": container.browser_automation.list_websites(category=category)}


@router.post("/api/automation/platforms")
async def add_custom_platform(
    body: CustomPlatformRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Add a configurable custom HTTPS platform to the registry."""
    try:
        entry = container.platform_registry.add_custom_platform(
            name=body.name,
            base_url=body.base_url,
            category=body.category,
            search_url_template=body.search_url_template,
            aliases=body.aliases,
        )
        return {"platform": entry.to_dict()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/automation/platforms/search")
async def search_inside_platform(
    body: PlatformSearchRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Search inside a requested platform via ToolRegistry."""
    try:
        out = await container.tool_registry.execute(
            "search_platform",
            {"platform": body.platform, "query": body.query},
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/media/status")
async def get_media_status(container: ContainerDep) -> dict[str, object]:
    """Return current YouTube playback and Windows audio state."""
    return container.media_controller.status()


@router.post("/api/media/youtube/search")
async def search_youtube_videos(
    body: MediaQueryRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Search YouTube via yt-dlp and open YouTube search results."""
    out = await container.tool_registry.execute("youtube_search", {"query": body.query})
    return out.model_dump()


@router.post("/api/media/youtube/play")
async def play_youtube_video(
    body: MediaQueryRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Resolve and play top YouTube video via yt-dlp."""
    out = await container.tool_registry.execute("youtube_play", {"query": body.query})
    return out.model_dump()


@router.post("/api/media/control")
async def control_media(
    body: MediaControlRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Execute pause, resume, next, previous, stop, volume, or mute/unmute."""
    out = await container.tool_registry.execute("media_control", {"action": body.action})
    return out.model_dump()


@router.post("/api/automation/websites/open")
async def open_website(body: OpenWebsiteRequest, container: ContainerDep) -> dict[str, object]:
    """Open an allowlisted website via ToolRegistry."""
    try:
        out = await container.tool_registry.execute("open_website", {"target": body.target})
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/automation/google-search")
async def google_search(body: GoogleSearchRequest, container: ContainerDep) -> dict[str, object]:
    """Open a Google search query in the default browser."""
    try:
        out = await container.tool_registry.execute("google_search", {"query": body.query})
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/automation/audit")
async def get_recent_audit_logs(
    container: ContainerDep,
    limit: int = Query(default=30, ge=1, le=200),
) -> dict[str, object]:
    """Return recent tool execution and permission audit records."""
    return {"records": await container.audit_logger.list_recent(limit=limit)}


@router.get("/api/files/folders")
async def list_known_folders(container: ContainerDep) -> dict[str, object]:
    """List standard Windows user folders."""
    return {"folders": container.file_manager.list_known_folders()}


@router.get("/api/files/search")
async def search_files(
    container: ContainerDep,
    q: str = Query(default="", max_length=256),
    ext: str = Query(default="", max_length=16),
    root: str = Query(default="", max_length=256),
) -> dict[str, object]:
    """Search files and folders via ToolRegistry."""
    out = await container.tool_registry.execute(
        "file_search",
        {
            "query": q,
            "extension": ext or None,
            "root": root or None,
        },
    )
    return out.model_dump()


@router.post("/api/files/open")
async def open_file_or_folder(body: FileOpenRequest, container: ContainerDep) -> dict[str, object]:
    """Open a file or folder path via ToolRegistry."""
    try:
        out = await container.tool_registry.execute("file_open", {"target": body.target})
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/api/files/select")
async def select_numbered_file(
    body: FileSelectRequest, container: ContainerDep
) -> dict[str, object]:
    """Open a numbered file search result via ToolRegistry."""
    out = await container.tool_registry.execute(
        "file_select",
        {"index": body.index, "open_containing": body.open_containing},
    )
    return out.model_dump()


@router.post("/api/files/delete")
async def delete_file_with_confirmation(
    body: FileDeleteRequest, container: ContainerDep
) -> dict[str, object]:
    """Delete a file only when explicitly confirmed."""
    try:
        out = await container.tool_registry.execute(
            "file_delete",
            {"path": body.path},
            user_confirmed=body.confirmed,
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
