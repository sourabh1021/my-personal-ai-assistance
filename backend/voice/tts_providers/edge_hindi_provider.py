"""Hindi & code-switched neural TTS fallback provider using edge-tts + miniaudio."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import numpy as np

from voice.tts_providers.base import BaseTtsProvider, SynthesisResult

logger = logging.getLogger("jarvis.voice.edge_hindi")

DEFAULT_HINDI_NEURAL_VOICE = "hi-IN-MadhurNeural"


class EdgeHindiTtsProvider(BaseTtsProvider):
    """CPU-only Microsoft Neural Hindi TTS fallback (hi-IN-MadhurNeural via edge-tts)."""

    provider_id = "edge_hindi"
    display_name = "Edge Neural Hindi (hi-IN-MadhurNeural)"

    def __init__(
        self,
        *,
        voice_name: str = DEFAULT_HINDI_NEURAL_VOICE,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._voice_name = voice_name.strip() or DEFAULT_HINDI_NEURAL_VOICE
        self._timeout = timeout_seconds
        self._available = False
        self._init_error: str | None = None

    def initialize(self) -> None:
        """Verify edge_tts and miniaudio imports cleanly without blocking on network."""
        try:
            import edge_tts  # noqa: F401
            import miniaudio  # noqa: F401

            self._available = True
            self._init_error = None
        except Exception as exc:  # noqa: BLE001
            self._available = False
            self._init_error = f"Edge Hindi TTS unavailable: {exc}"
            logger.info(self._init_error)

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def is_ready(self) -> bool:
        return self._available

    def is_loading(self) -> bool:
        return False

    def wait_until_ready(
        self, timeout_seconds: float, cancel_event: threading.Event | None = None
    ) -> bool:
        return self._available

    def list_voices(self) -> list[dict[str, str]]:
        return [
            {"id": "hi-IN-MadhurNeural", "name": "Microsoft Madhur (Hindi India)"},
            {"id": "hi-IN-SwaraNeural", "name": "Microsoft Swara (Hindi India)"},
        ]

    def configure(self, *, voice_id: str | None = None) -> None:
        if voice_id and voice_id.startswith("hi-IN-"):
            self._voice_name = voice_id

    @staticmethod
    def _rate_str(rate: int) -> str:
        # Map 145 WPM baseline -> +0%, clamped safely between -30% and +40%
        pct = max(-30, min(40, int(round(((rate - 145) / 145.0) * 100.0))))
        return f"+{pct}%" if pct >= 0 else f"{pct}%"

    @staticmethod
    def _scale_pcm_volume(pcm_bytes: bytes, volume: float) -> bytes:
        vol = max(0.0, min(1.0, volume))
        if vol >= 0.99 or not pcm_bytes:
            return pcm_bytes
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) * vol
        return np.clip(samples, -32767.0, 32767.0).astype(np.int16).tobytes()

    async def _fetch_mp3(
        self,
        text: str,
        rate_str: str,
        cancel_event: threading.Event | None,
    ) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(text, self._voice_name, rate=rate_str)
        chunks: list[bytes] = []
        async for msg in comm.stream():
            if cancel_event is not None and cancel_event.is_set():
                return b""
            if msg.get("type") == "audio":
                data = msg.get("data")
                if isinstance(data, (bytes, bytearray)):
                    chunks.append(bytes(data))
        return b"".join(chunks)

    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        if not self._available:
            raise RuntimeError(self._init_error or "Edge Hindi TTS is not initialized")
        if cancel_event is not None and cancel_event.is_set():
            return SynthesisResult(b"", 16000, self.provider_id, self._voice_name)

        import miniaudio

        safe_text = text.encode("utf-8", errors="ignore").decode("utf-8").strip()
        if not safe_text:
            return SynthesisResult(b"", 16000, self.provider_id, self._voice_name)

        t0 = time.perf_counter()
        rate_str = self._rate_str(rate)

        async def _run_with_timeout() -> bytes:
            return await asyncio.wait_for(
                self._fetch_mp3(safe_text, rate_str, cancel_event),
                timeout=self._timeout,
            )

        mp3_bytes = asyncio.run(_run_with_timeout())
        if cancel_event is not None and cancel_event.is_set():
            return SynthesisResult(b"", 16000, self.provider_id, self._voice_name)
        if not mp3_bytes:
            raise RuntimeError("Edge Hindi TTS returned empty audio stream")

        decoded: Any = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=16000,
        )
        raw_pcm = bytes(decoded.samples)
        scaled_pcm = self._scale_pcm_volume(raw_pcm, volume)
        return SynthesisResult(
            pcm_bytes=scaled_pcm,
            sample_rate=16000,
            provider_id=self.provider_id,
            voice_label=self._voice_name,
            infer_seconds=round(time.perf_counter() - t0, 3),
        )

    def shutdown(self) -> None:
        self._available = False
