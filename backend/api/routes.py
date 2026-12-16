"""System health, service status, and WebSocket gateway routes."""

import asyncio
import contextlib
import json
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.deps import ContainerDep
from container import AppContainer
from runtime_checks import collect_runtime_checks

router = APIRouter(tags=["system"])


@router.get("/api/health")
async def health_check(container: ContainerDep) -> dict[str, object]:
    """Return real backend, database, AI verification, and voice readiness status."""
    db_ok = False
    async with container.database.connection() as conn:
        row = await (await conn.execute("SELECT 1 AS ok;")).fetchone()
        db_ok = bool(row and row["ok"] == 1)

    verification = container.groq_client.last_verification
    ai_connected = bool(verification and verification.connected)
    voice_status = container.voice_manager.status()

    return {
        "status": "ok" if db_ok else "degraded",
        "app": container.settings.app_name,
        "version": container.settings.app_version,
        "env": container.settings.env,
        "state": container.state_machine.state.value,
        "turn_id": container.state_machine.turn_id,
        "services": {
            "backend": True,
            "database": db_ok,
            "ai_configured": container.groq_client.is_configured,
            "ai_connected": ai_connected,
            "active_model": verification.active_model if verification else None,
            "preferred_model_available": (
                verification.preferred_available if verification else False
            ),
            "microphone_ready": bool(voice_status["microphone_ready"]),
            "voice_engine_ready": bool(
                voice_status["tts_ready"] or voice_status["wake_word_ready"]
            ),
            "voice_mode": str(voice_status["voice_mode"]),
        },
        "database_path": str(container.database.db_path),
        "runtime_checks": collect_runtime_checks(container.settings),
        "timestamp": datetime.now(UTC).isoformat(),
    }


@router.websocket("/ws")
async def websocket_gateway(websocket: WebSocket) -> None:
    """Stream real-time assistant state, messages, and heartbeats to the UI."""
    await websocket.accept()
    container: AppContainer = websocket.app.state.container

    await websocket.send_json(
        {
            "type": "connection.ready",
            "payload": {
                "state": container.state_machine.state.value,
                "turn_id": container.state_machine.turn_id,
            },
            "timestamp": datetime.now(UTC).isoformat(),
        }
    )

    async def forward_events() -> None:
        async for event in container.event_bus.subscribe():
            await websocket.send_json(event.to_dict())

    async def heartbeat_loop() -> None:
        while True:
            await asyncio.sleep(15)
            await websocket.send_json(
                {
                    "type": "heartbeat",
                    "payload": {"state": container.state_machine.state.value},
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

    forward_task = asyncio.create_task(forward_events())
    heartbeat_task = asyncio.create_task(heartbeat_loop())

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {
                        "type": "error",
                        "payload": {"message": "Invalid JSON frame"},
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
                continue

            if frame.get("type") == "ping":
                await websocket.send_json(
                    {
                        "type": "pong",
                        "payload": {
                            "state": container.state_machine.state.value,
                            "echo": frame.get("payload"),
                        },
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        forward_task.cancel()
        heartbeat_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await forward_task
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task
