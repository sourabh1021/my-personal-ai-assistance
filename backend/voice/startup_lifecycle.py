"""Thread-safe 11-milestone startup introduction lifecycle tracker."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any

logger = logging.getLogger("jarvis.voice.startup")


def time_of_day_greeting(local_hour: int | None = None) -> str:
    """Return time-appropriate salutation based on local hour."""
    hour = datetime.now().hour if local_hour is None else local_hour
    if 4 <= hour < 12:
        return "Good morning!"
    if 12 <= hour < 17:
        return "Good afternoon!"
    return "Good evening!"


def build_startup_greeting_text(
    *,
    groq_configured: bool = True,
    ai_connected: bool = True,
    audio_output_ready: bool = True,
    tts_provider: str = "f5_tts",
    mic_available: bool = True,
    local_hour: int | None = None,
) -> str:
    """Build time-appropriate startup intro that honestly reports degraded services."""
    salutation = time_of_day_greeting(local_hour)
    warnings: list[str] = []
    if not groq_configured:
        warnings.append("AI credentials are not configured yet")
    elif not ai_connected:
        warnings.append("AI cloud service is currently offline")
    if not mic_available:
        warnings.append("no active microphone input was detected")
    if not audio_output_ready:
        warnings.append("audio output device is unavailable")
    elif tts_provider == "sapi5":
        warnings.append("running on Windows SAPI5 voice fallback")

    if not warnings:
        status_sentence = "All systems are initializing."
    else:
        status_sentence = (
            "Core systems are initializing, though please note: "
            + "; ".join(warnings)
            + "."
        )

    return (
        f"{salutation} I am JARVIS, your personal AI desktop assistant. "
        f"{status_sentence} "
        "I'm ready to help you with information, applications, files, web searches, "
        "system controls and visual intelligence. How may I assist you today?"
    )

MILESTONE_ORDER = (
    "app_launch",
    "backend_ready",
    "f5_tts_ready",
    "audio_output_ready",
    "frontend_ready",
    "avatar_ready",
    "greeting_requested",
    "first_chunk_generated",
    "first_chunk_submitted",
    "actual_playback_started",
    "greeting_finished",
)


class StartupLifecycleTracker:
    """Tracks ordered readiness milestones and guarantees single startup greeting execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self._milestones: dict[str, dict[str, Any]] = {
            "app_launch": {"offset_ms": 0.0, "detail": "Startup tracker initialized"},
        }
        self._phase = "initializing"
        self._error: str | None = None
        self._output_device: str = "System Default"

    def mark(self, name: str, detail: str = "") -> dict[str, Any]:
        """Record a startup milestone once with monotonic offset from launch."""
        with self._lock:
            if name not in self._milestones:
                offset = round((time.perf_counter() - self._t0) * 1000.0, 1)
                self._milestones[name] = {"offset_ms": offset, "detail": detail}
                logger.info(
                    "Startup milestone [%s] +%.1fms%s",
                    name,
                    offset,
                    f" ({detail})" if detail else "",
                )
            if name == "greeting_requested":
                self._phase = "requested"
            elif name == "first_chunk_generated":
                self._phase = "synthesizing"
            elif name == "actual_playback_started":
                self._phase = "playing"
            elif name == "greeting_finished":
                self._phase = "completed"
            return self.snapshot_unlocked()

    def set_output_device(self, device_name: str) -> None:
        with self._lock:
            self._output_device = device_name or "System Default"

    def set_failed(self, reason: str) -> None:
        with self._lock:
            self._phase = "failed"
            self._error = reason
            logger.warning("Startup greeting failed: %s", reason)

    def snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "phase": self._phase,
            "audio_output_device": self._output_device,
            "error": self._error,
            "milestones": {
                k: self._milestones.get(k) for k in MILESTONE_ORDER if k in self._milestones
            },
            "missing": [k for k in MILESTONE_ORDER if k not in self._milestones],
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self.snapshot_unlocked()
