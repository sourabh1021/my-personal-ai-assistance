"""TTS provider manager coordinating primary JARVIS_SHAAN (F5-TTS) and SAPI5 fallback."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from voice.tts_providers.base import (
    BaseTtsProvider,
    ProviderState,
    ProviderStatusSnapshot,
    SynthesisResult,
)

logger = logging.getLogger("jarvis.voice.providers")


class TtsProviderManager:
    """Manages primary local F5-TTS synthesis, automatic SAPI5 fallback, and status reporting."""

    def __init__(
        self,
        *,
        primary: BaseTtsProvider | None,
        fallback: BaseTtsProvider,
        preferred_provider: str = "f5_tts",
        startup_wait_seconds: float = 18.0,
        retry_cooldown_seconds: float = 30.0,
        on_status_change: Callable[[ProviderStatusSnapshot], None] | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._preferred = (
            preferred_provider if preferred_provider in {"f5_tts", "sapi5"} else "f5_tts"
        )
        self._startup_wait = max(1.0, startup_wait_seconds)
        self._retry_cooldown = max(5.0, retry_cooldown_seconds)
        self._on_status_change = on_status_change

        self._fallback_error: str | None = None
        self._last_failed_at: float = 0.0
        self._last_used_provider: str = self._preferred
        self._last_voice_label: str = (
            "JARVIS_SHAAN" if self._preferred == "f5_tts" else "Windows SAPI5"
        )

    def start_primary_async(self) -> None:
        """Initialize the primary local cloned-voice provider in the background."""
        if self._primary is not None and self._preferred == "f5_tts":
            self._primary.initialize()

    def init_fallback_com_thread(self) -> None:
        """Initialize COM-bound fallback provider on the TTS playback thread."""
        self._fallback.initialize()
        self.emit_status()

    def emit_status(self) -> None:
        if self._on_status_change:
            try:
                self._on_status_change(self.status_snapshot())
            except Exception:  # noqa: BLE001
                pass

    @property
    def preferred_provider(self) -> str:
        return self._preferred

    def set_preferred_provider(self, provider: str) -> None:
        if provider not in {"f5_tts", "sapi5"}:
            return
        self._preferred = provider
        if provider == "f5_tts" and self._primary is not None:
            if not self._primary.is_ready() and not self._primary.is_loading():
                self._fallback_error = None
                self._primary.initialize()
        self.emit_status()

    def set_fallback_voice(self, voice_id: str) -> None:
        self._fallback.configure(voice_id=voice_id)

    def retry_primary(self) -> ProviderStatusSnapshot:
        """Explicitly retry loading/starting the primary F5-TTS provider."""
        self._fallback_error = None
        self._last_failed_at = 0.0
        if self._primary is not None:
            self._preferred = "f5_tts"
            restart_fn = getattr(self._primary, "restart", None)
            if callable(restart_fn):
                restart_fn()
            else:
                self._primary.initialize()
        snap = self.status_snapshot()
        self.emit_status()
        return snap

    def is_any_available(self) -> bool:
        if self._primary is not None and (self._primary.is_ready() or self._primary.is_loading()):
            return True
        return self._fallback.is_ready()

    def status_snapshot(self) -> ProviderStatusSnapshot:
        """Return honest live status—never reporting F5-TTS connected while fallen back."""
        vram = getattr(self._primary, "vram_mb", None) if self._primary is not None else None
        primary_err = (
            getattr(self._primary, "last_error", None) if self._primary is not None else None
        )

        if self._preferred == "sapi5":
            if self._fallback.is_ready():
                return ProviderStatusSnapshot(
                    active_provider="sapi5",
                    preferred_provider="sapi5",
                    voice_profile="Windows SAPI5",
                    status="connected",
                    detail="Using Windows SAPI5 (selected by user)",
                    vram_mb=vram,
                    last_error=None,
                )
            return ProviderStatusSnapshot(
                active_provider="none",
                preferred_provider="sapi5",
                voice_profile="Unavailable",
                status="error",
                detail="Windows SAPI5 unavailable",
                vram_mb=vram,
                last_error=getattr(self._fallback, "init_error", None),
            )

        # Primary preferred = f5_tts (JARVIS_SHAAN)
        if self._primary is not None and self._primary.is_ready() and self._fallback_error is None:
            dev_desc = getattr(self._primary, "device_summary", "CUDA")
            return ProviderStatusSnapshot(
                active_provider="f5_tts",
                preferred_provider="f5_tts",
                voice_profile="JARVIS_SHAAN",
                status="connected",
                detail=f"F5TTS_v1_Base ready on {dev_desc}",
                vram_mb=vram,
                last_error=None,
            )

        if self._primary is not None and self._primary.is_loading():
            return ProviderStatusSnapshot(
                active_provider="f5_tts",
                preferred_provider="f5_tts",
                voice_profile="JARVIS_SHAAN",
                status="loading",
                detail="Loading JARVIS_SHAAN (F5TTS_v1_Base) into CUDA VRAM...",
                vram_mb=vram,
                last_error=None,
            )

        reason = self._fallback_error or primary_err or "Local F5-TTS worker unavailable"
        if self._fallback.is_ready():
            return ProviderStatusSnapshot(
                active_provider="sapi5",
                preferred_provider="f5_tts",
                voice_profile="Windows SAPI5 (Fallback)",
                status="fallback_active",
                detail=f"Fallback active (SAPI5): {reason}",
                vram_mb=vram,
                last_error=reason,
            )

        state: ProviderState = "error"
        return ProviderStatusSnapshot(
            active_provider="none",
            preferred_provider="f5_tts",
            voice_profile="Unavailable",
            status=state,
            detail=f"Primary and fallback TTS failed: {reason}",
            vram_mb=vram,
            last_error=reason,
        )

    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        """Synthesize using primary F5-TTS when active, seamlessly failing over to SAPI5."""
        if cancel_event is not None and cancel_event.is_set():
            return SynthesisResult(b"", 16000, self._last_used_provider, self._last_voice_label)

        # Optional safe auto-retry of primary after cooldown if previously fallen back
        if (
            self._preferred == "f5_tts"
            and self._primary is not None
            and not self._primary.is_ready()
            and not self._primary.is_loading()
            and self._last_failed_at > 0.0
            and (time.monotonic() - self._last_failed_at) >= self._retry_cooldown
        ):
            self._fallback_error = None
            restart_fn = getattr(self._primary, "restart", None)
            if callable(restart_fn):
                restart_fn()

        if self._preferred == "f5_tts" and self._primary is not None:
            if self._primary.is_loading():
                self._primary.wait_until_ready(self._startup_wait, cancel_event=cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    return SynthesisResult(b"", 16000, "f5_tts", "JARVIS_SHAAN")

            if self._primary.is_ready():
                try:
                    res = self._primary.synthesize_pcm(
                        text,
                        rate=rate,
                        volume=volume,
                        cancel_event=cancel_event,
                    )
                    self._fallback_error = None
                    self._last_used_provider = res.provider_id
                    self._last_voice_label = res.voice_label
                    self.emit_status()
                    return res
                except Exception as exc:  # noqa: BLE001
                    self._fallback_error = str(exc)
                    self._last_failed_at = time.monotonic()
                    logger.warning(
                        "Primary F5-TTS synthesis failed; switching to SAPI5 fallback: %s",
                        exc,
                    )
                    self.emit_status()
            else:
                self._fallback_error = (
                    getattr(self._primary, "last_error", None) or "F5-TTS worker unavailable"
                )
                if self._last_failed_at == 0.0:
                    self._last_failed_at = time.monotonic()
                self.emit_status()

        # Fallback SAPI5 synthesis
        if self._fallback.is_ready():
            res = self._fallback.synthesize_pcm(
                text,
                rate=rate,
                volume=volume,
                cancel_event=cancel_event,
            )
            self._last_used_provider = res.provider_id
            self._last_voice_label = res.voice_label
            return res

        raise RuntimeError(
            self._fallback_error
            or getattr(self._fallback, "init_error", None)
            or "No TTS synthesis provider available"
        )

    def shutdown(self) -> None:
        if self._primary is not None:
            self._primary.shutdown()
        self._fallback.shutdown()
