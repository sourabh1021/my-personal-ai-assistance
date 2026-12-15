"""Thread-safe 11-milestone startup introduction lifecycle tracker."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger("jarvis.voice.startup")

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
