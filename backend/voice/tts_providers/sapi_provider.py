"""Windows SAPI5 PCM provider adapter (always-available local fallback)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from voice.tts_providers.base import BaseTtsProvider, SynthesisResult

logger = logging.getLogger("jarvis.voice.sapi")

SAFT_16KHZ_16BIT_MONO = 18


class SapiPcmProvider(BaseTtsProvider):
    """Thread-affine Windows SAPI5 SpMemoryStream synthesizer producing 16 kHz PCM."""

    provider_id = "sapi5"
    display_name = "Windows SAPI5"

    def __init__(self, *, voice_id: str = "") -> None:
        self._voice_id = voice_id
        self._lock = threading.Lock()
        self._voices_cache: list[dict[str, str]] = []
        self._available = False
        self._init_error: str | None = None
        self._initialized = False

    def initialize(self) -> None:
        """Probe installed SAPI5 voices cleanly on the caller's COM-initialized thread."""
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            try:
                import comtypes.client as cc

                sp_voice = cc.CreateObject("SAPI.SpVoice")
                voices = sp_voice.GetVoices()
                self._voices_cache = [
                    {
                        "id": str(voices.Item(i).Id),
                        "name": str(voices.Item(i).GetDescription()),
                    }
                    for i in range(voices.Count)
                ]
                self._available = True
                self._init_error = None
            except Exception as exc:  # noqa: BLE001
                self._available = False
                self._init_error = f"SAPI5 unavailable: {exc}"
                logger.info(self._init_error)

    @property
    def init_error(self) -> str | None:
        return self._init_error

    @property
    def selected_voice_id(self) -> str:
        return self._voice_id

    def is_ready(self) -> bool:
        return self._available

    def is_loading(self) -> bool:
        return False

    def wait_until_ready(
        self, timeout_seconds: float, cancel_event: threading.Event | None = None
    ) -> bool:
        return self._available

    def list_voices(self) -> list[dict[str, str]]:
        return list(self._voices_cache)

    def configure(self, *, voice_id: str | None = None) -> None:
        if voice_id is not None:
            self._voice_id = voice_id

    def _apply_config(self, sp_voice: Any, rate: int, volume: float) -> str:
        # Calibrated SAPI5 rate: 145 WPM -> -1 (~140-150 WPM medium pace), 165 WPM -> 0
        sapi_rate = max(-10, min(10, round((rate - 165) / 22)))
        sp_voice.Rate = sapi_rate
        sp_voice.Volume = 100
        active_label = "Windows SAPI5 Default"
        if self._voice_id:
            voices = sp_voice.GetVoices()
            for idx in range(voices.Count):
                token = voices.Item(idx)
                if str(token.Id).lower() == self._voice_id.lower():
                    sp_voice.Voice = token
                    active_label = str(token.GetDescription())
                    break
        elif self._voices_cache:
            active_label = self._voices_cache[0]["name"]
        return active_label

    @staticmethod
    def _scale_pcm_volume(pcm_bytes: bytes, volume: float) -> bytes:
        vol = max(0.0, min(1.0, volume))
        if vol >= 0.99 or not pcm_bytes:
            return pcm_bytes
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) * vol
        return np.clip(samples, -32767.0, 32767.0).astype(np.int16).tobytes()

    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        if not self._available:
            raise RuntimeError(self._init_error or "SAPI5 provider not initialized")
        if cancel_event is not None and cancel_event.is_set():
            return SynthesisResult(b"", 16000, self.provider_id, "Windows SAPI5")

        import comtypes.client as cc
        import pythoncom

        pythoncom.CoInitialize()
        try:
            t0 = time.perf_counter()
            sp_voice = cc.CreateObject("SAPI.SpVoice")
            voice_label = self._apply_config(sp_voice, rate, volume)
            mem_stream = cc.CreateObject("SAPI.SpMemoryStream")
            fmt = cc.CreateObject("SAPI.SpAudioFormat")
            fmt.Type = SAFT_16KHZ_16BIT_MONO
            mem_stream.Format = fmt

            prev_out = sp_voice.AudioOutputStream
            try:
                sp_voice.AudioOutputStream = mem_stream
                sp_voice.Speak(text, 0)
            finally:
                sp_voice.AudioOutputStream = prev_out

            raw_pcm = bytes(mem_stream.GetData())
            scaled_pcm = self._scale_pcm_volume(raw_pcm, volume)
            return SynthesisResult(
                pcm_bytes=scaled_pcm,
                sample_rate=16000,
                provider_id=self.provider_id,
                voice_label=voice_label,
                infer_seconds=round(time.perf_counter() - t0, 3),
            )
        finally:
            pythoncom.CoUninitialize()

    def shutdown(self) -> None:
        self._available = False
