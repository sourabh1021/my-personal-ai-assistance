"""Pluggable TTS provider contracts and shared synthesis telemetry types."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

ProviderState = Literal["connected", "loading", "fallback_active", "error", "unavailable"]


@dataclass(slots=True)
class SynthesisResult:
    """16 kHz mono 16-bit PCM synthesis output with truthful provider attribution."""

    pcm_bytes: bytes
    sample_rate: int
    provider_id: str
    voice_label: str
    infer_seconds: float = 0.0
    vram_mb: float | None = None
    char_spans: list[dict[str, Any]] | None = None


@dataclass(slots=True)
class ProviderStatusSnapshot:
    """Non-sensitive runtime telemetry for the active/fallback TTS providers."""

    active_provider: str
    preferred_provider: str
    voice_profile: str
    status: ProviderState
    detail: str
    vram_mb: float | None = None
    last_error: str | None = None


class BaseTtsProvider(ABC):
    """Abstract adapter for local or system text-to-speech engines."""

    provider_id: str = "base"
    display_name: str = "Base TTS"

    @abstractmethod
    def initialize(self) -> None:
        """Start or initialize the provider cleanly (non-blocking if heavy)."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True when this provider can immediately synthesize speech."""

    @abstractmethod
    def is_loading(self) -> bool:
        """Return True while initial model weights are still loading cleanly."""

    @abstractmethod
    def wait_until_ready(
        self, timeout_seconds: float, cancel_event: threading.Event | None = None
    ) -> bool:
        """Block up to timeout_seconds for startup load, aborting cleanly if cancelled."""

    @abstractmethod
    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        """Synthesize text to 16 kHz mono 16-bit PCM bytes."""

    @abstractmethod
    def list_voices(self) -> list[dict[str, str]]:
        """Return selectable voice options for this provider."""

    @abstractmethod
    def configure(self, *, voice_id: str | None = None) -> None:
        """Apply runtime configuration (e.g., fallback SAPI voice ID)."""

    @abstractmethod
    def shutdown(self) -> None:
        """Cleanly terminate any worker threads, subprocesses, or COM resources."""
