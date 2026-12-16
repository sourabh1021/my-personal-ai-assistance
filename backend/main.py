"""JARVIS AI 3.0 FastAPI application entrypoint."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.assistant_routes import router as assistant_router
from api.automation_routes import router as automation_router
from api.memory_routes import router as memory_router
from api.productivity_routes import router as productivity_router
from api.routes import router as system_router
from api.settings_routes import router as settings_router
from api.system_control_routes import router as system_control_router
from api.vision_routes import router as vision_router
from api.voice_routes import router as voice_router
from config import Settings, get_settings
from container import build_container
from core.logging import configure_logging


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.logs_dir, settings.log_level)
        app.state.container = await build_container(settings)
        try:
            yield
        finally:
            await app.state.container.shutdown_background_tasks()
            await app.state.container.productivity.stop()
            await asyncio.to_thread(app.state.container.webcam_service.shutdown)
            await app.state.container.voice_manager.shutdown()
            await app.state.container.database.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(assistant_router)
    app.include_router(automation_router)
    app.include_router(memory_router)
    app.include_router(productivity_router)
    app.include_router(voice_router)
    app.include_router(settings_router)
    app.include_router(system_control_router)
    app.include_router(vision_router)
    return app


app = create_app()
