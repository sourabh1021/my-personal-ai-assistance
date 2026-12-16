"""REST routes for Phase 7 Windows system & device control routed safely through ToolRegistry."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from core.errors import PermissionDeniedError, ToolExecutionError

router = APIRouter(prefix="/api/system", tags=["system-control"])


class VolumeControlRequest(BaseModel):
    action: str = Field(pattern="^(volume_up|volume_down|volume_set|mute|unmute)$")
    volume_percent: int | None = Field(default=None, ge=0, le=100)


class BrightnessControlRequest(BaseModel):
    action: str = Field(pattern="^(up|down|set|status|min|max)$")
    percent: int | None = Field(default=None, ge=0, le=100)


class WifiActionRequest(BaseModel):
    action: str = Field(pattern="^(status|list|connect|disconnect|enable|disable)$")
    ssid: str | None = Field(default=None, max_length=120)
    user_confirmed: bool = False


class BluetoothActionRequest(BaseModel):
    action: str = Field(pattern="^(status|list|enable|disable|connect|disconnect)$")
    device_name: str | None = Field(default=None, max_length=120)
    user_confirmed: bool = False


class PowerActionRequest(BaseModel):
    action: str = Field(pattern="^(status|lock|sleep|restart|shutdown|cancel_shutdown)$")
    delay_seconds: int = Field(default=10, ge=5, le=300)
    user_confirmed: bool = False


class WindowActionRequest(BaseModel):
    action: str = Field(pattern="^(focus|minimize|maximize)$")
    target: str = Field(min_length=1, max_length=120)


class ProcessCloseRequest(BaseModel):
    target: str = Field(min_length=1, max_length=120)
    force: bool = False
    user_confirmed: bool = False


@router.get("/overview")
async def get_system_overview(container: ContainerDep) -> dict[str, object]:
    """Return live hardware & device snapshot (volume, brightness, battery, Wi-Fi, BT, sysinfo)."""
    return await asyncio.to_thread(container.system_manager.overview)


@router.post("/volume")
async def control_master_volume(
    body: VolumeControlRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Adjust Windows master volume or mute state cleanly via ToolRegistry."""
    try:
        out = await container.tool_registry.execute(
            "media_control",
            {"action": body.action, "volume_percent": body.volume_percent},
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/brightness")
async def control_brightness(
    body: BrightnessControlRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Read or adjust display brightness via ToolRegistry."""
    try:
        out = await container.tool_registry.execute(
            "brightness_control",
            {"action": body.action, "percent": body.percent},
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/wifi")
async def control_wifi(
    body: WifiActionRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Inspect, connect, disconnect, or toggle Wi-Fi via ToolRegistry & PermissionManager."""
    try:
        if body.action == "status":
            out = await container.tool_registry.execute("wifi_status", {})
        elif body.action == "list":
            out = await container.tool_registry.execute("wifi_list", {})
        elif body.action == "enable":
            out = await container.tool_registry.execute("wifi_enable", {})
        else:
            out = await container.tool_registry.execute(
                "wifi_control",
                {"action": body.action, "ssid": body.ssid},
                user_confirmed=body.user_confirmed,
            )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/bluetooth")
async def control_bluetooth(
    body: BluetoothActionRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Inspect or control Bluetooth adapters and paired devices via ToolRegistry."""
    try:
        if body.action == "status":
            out = await container.tool_registry.execute("bluetooth_status", {})
        elif body.action == "list":
            out = await container.tool_registry.execute("bluetooth_list", {})
        elif body.action == "enable":
            out = await container.tool_registry.execute("bluetooth_enable", {})
        else:
            out = await container.tool_registry.execute(
                "bluetooth_control",
                {"action": body.action, "device_name": body.device_name},
                user_confirmed=body.user_confirmed,
            )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/power")
async def control_power(
    body: PowerActionRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Execute power actions through ToolRegistry with Category B confirmation checks."""
    try:
        if body.action == "status":
            out = await container.tool_registry.execute("power_status", {})
        elif body.action == "lock":
            out = await container.tool_registry.execute("power_lock", {})
        elif body.action == "cancel_shutdown":
            out = await container.tool_registry.execute("power_cancel_shutdown", {})
        else:
            out = await container.tool_registry.execute(
                "power_action",
                {"action": body.action, "delay_seconds": body.delay_seconds},
                user_confirmed=body.user_confirmed,
            )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/processes")
async def list_running_processes(container: ContainerDep) -> dict[str, object]:
    """List open user application windows and active foreground window via ToolRegistry."""
    out = await container.tool_registry.execute("process_list", {})
    return out.model_dump()


@router.post("/processes/window")
async def control_window(
    body: WindowActionRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Focus, minimize, or maximize an open application window."""
    try:
        out = await container.tool_registry.execute(
            "window_control",
            {"action": body.action, "target": body.target},
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/processes/close")
async def close_process(
    body: ProcessCloseRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Close or force-terminate an application after explicit confirmation."""
    try:
        out = await container.tool_registry.execute(
            "process_close",
            {"target": body.target, "force": body.force},
            user_confirmed=body.user_confirmed,
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
