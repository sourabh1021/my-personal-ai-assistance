"""Single-owner microphone & voice orchestration (wake word, continuous mode, barge-in)."""

import asyncio
import logging
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine
from voice.evaluation import compute_wer_cer
from voice.interruption import InterruptionCoordinator
from voice.speech_to_text import (
    AudioDeviceInfo,
    SpeechToTextEngine,
    calibrate_threshold,
    compute_rms,
    highpass_80hz,
    list_input_devices,
    list_output_devices,
    sinc_resample_mono,
)
from voice.startup_lifecycle import StartupLifecycleTracker, build_startup_greeting_text
from voice.text_to_speech import SpeechStreamHandle, TextToSpeechEngine
from voice.transcript_gate import UNCERTAIN_REPEAT_PROMPT
from voice.vad import SileroVadDetector, SpeechEndpointDetector, VadConfig
from voice.visemes import VisemeFrame
from voice.vocabulary import VoiceVocabulary
from voice.wake_word import VoskWakeWordDetector

logger = logging.getLogger("jarvis.voice.manager")

CommandCallback = Callable[[str], Awaitable[str]]
StreamCommandCallback = Callable[
    [str, Callable[[], None] | None, Callable[[str], None] | None],
    Awaitable[str],
]


class VoiceManager:
    """Manages microphone capture, wake word, continuous listening, TTS, and barge-in."""

    SAMPLE_RATE = 16000
    BLOCK_SIZE = 512  # 32 ms per frame at 16 kHz for rapid endpoint detection

    def __init__(
        self,
        *,
        event_bus: EventBus,
        state_machine: AssistantStateMachine,
        vosk_model_dir: Path,
        wake_word: str = "jarvis",
        sensitivity: float = 0.5,
        conversation_timeout: float = 8.0,
        device_index: int | None = None,
        tts_rate: int = 145,
        tts_volume: float = 1.0,
        tts_voice: str = "",
        tts_provider: str = "sapi5",
        tts_output_device_index: int | None = None,
        enable_f5_tts: bool = False,
        groq_api_key: str = "",
        stt_primary_model: str = "whisper-large-v3",
        stt_secondary_model: str = "whisper-large-v3-turbo",
        stt_language: str = "en-US",
        vad_model_path: Path | None = None,
        vad_threshold: float = 0.45,
        vad_pre_roll_ms: int = 560,
        vad_post_roll_ms: int = 224,
        vad_min_speech_ms: int = 160,
        vad_short_silence_ms: int = 480,
        vad_long_silence_ms: int = 980,
        auto_startup_greeting: bool = True,
        auto_listen_after_greeting: bool = True,
        custom_vocabulary: list[str] | None = None,
        tts_engine: TextToSpeechEngine | None = None,
        stt_engine: SpeechToTextEngine | None = None,
        wake_detector: VoskWakeWordDetector | None = None,
        startup_tracker: StartupLifecycleTracker | None = None,
    ) -> None:
        self._bus = event_bus
        self._state = state_machine
        self._sensitivity = sensitivity
        self._conversation_timeout = max(2.0, conversation_timeout)
        self._device_index = device_index
        self._loop: asyncio.AbstractEventLoop | None = None
        self._command_callback: CommandCallback | None = None
        self._stream_command_callback: StreamCommandCallback | None = None
        self._active_speech_id: str | None = None
        self._last_pipeline_metrics: dict[str, Any] = {}
        self._startup = startup_tracker or StartupLifecycleTracker()
        self._startup.mark("app_launch", detail="VoiceManager initialized")

        # Native microphone hardware capture state (resampled cleanly to 16 kHz mono)
        self._stream_samplerate: int = self.SAMPLE_RATE
        self._stream_channels: int = 1
        self._stream_blocksize: int = self.BLOCK_SIZE
        self._active_mic_name: str = "Default Microphone"
        self._active_mic_index: int | None = device_index
        self._channel_energy_ema: np.ndarray | None = None
        self._dominant_ch_idx: int = 0
        self._resample_buffer: np.ndarray = np.zeros(0, dtype=np.float32)
        self._native_tail: np.ndarray = np.zeros(0, dtype=np.float32)
        self._stream_phase: float = 0.0
        self._native_ring: deque[tuple[float, np.ndarray]] = deque(maxlen=600)
        self._last_utterance_window: tuple[float, float, float] | None = None
        self._live_input_rms: float = 0.0
        self._vad_listening: bool = False
        self._is_recording_utterance: bool = False
        self._last_stt_provider: str = ""
        self._last_stt_model: str = stt_primary_model if groq_api_key.strip() else ""
        self._last_stt_duration_ms: float | None = None
        self._last_stt_escalated: bool = False
        self._last_stt_logprob: float | None = None
        self._last_stt_no_speech_prob: float | None = None
        self._last_calibration: dict[str, Any] | None = None
        self._consecutive_empty_reads: int = 0
        self._vad_config = VadConfig(
            sample_rate=self.SAMPLE_RATE,
            frame_samples=self.BLOCK_SIZE,
            speech_prob_threshold=vad_threshold,
            pre_roll_ms=vad_pre_roll_ms,
            post_roll_ms=vad_post_roll_ms,
            min_speech_ms=vad_min_speech_ms,
            short_silence_ms=vad_short_silence_ms,
            long_silence_ms=vad_long_silence_ms,
        )
        self._vad = SileroVadDetector(model_path=vad_model_path, sample_rate=self.SAMPLE_RATE)
        self._last_audio_metrics: dict[str, Any] = {
            "raw_rms": 0.0,
            "raw_peak": 0,
            "processed_rms": 0.0,
            "processed_peak": 0,
            "per_channel_rms": [],
            "estimated_snr_db": None,
            "clipping_percent": 0.0,
            "audio_duration_ms": 0.0,
            "resampling_quality": "native_16k_direct",
            "vad_start_ms": None,
            "vad_end_ms": None,
        }
        self._last_diag_wav: bytes | None = None
        self._mic_test_lock = threading.Lock()
        self._mic_test_active = False
        self._mic_test_queue: queue.Queue[bytes] = queue.Queue(maxsize=240)

        self._wake_detector = wake_detector or VoskWakeWordDetector(
            vosk_model_dir, wake_word=wake_word, sample_rate=self.SAMPLE_RATE
        )
        self._stt = stt_engine or SpeechToTextEngine(
            vosk_model=self._wake_detector.model,
            language=stt_language,
            groq_api_key=groq_api_key,
            primary_model=stt_primary_model,
            secondary_model=stt_secondary_model,
            vocabulary=VoiceVocabulary(custom_terms=list(custom_vocabulary or [])),
        )
        if tts_engine is not None:
            self._tts = tts_engine
        else:
            self._tts = TextToSpeechEngine(
                rate=tts_rate,
                volume=tts_volume,
                voice_id=tts_voice,
                preferred_provider=tts_provider,
                output_device_index=tts_output_device_index,
                enable_f5=enable_f5_tts,
                vosk_model=self._wake_detector.model,
                vosk_model_dir=vosk_model_dir,
                on_start=self._handle_tts_start,
                on_word=self._handle_tts_word,
                on_finish=self._handle_tts_finish,
                on_error=self._handle_tts_error,
                on_provider_status=self._handle_tts_provider_status,
                on_speech_meta=self._handle_tts_meta,
                on_playback_milestone=self._handle_tts_playback_milestone,
            )
        self._interruption = InterruptionCoordinator()

        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=240)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._stream: sd.RawInputStream | None = None

        self._running = False
        self._mic_ready = False
        self._mic_error: str | None = None
        self._voice_mode = "off"  # 'off' | 'wake_word' | 'continuous'
        self._ambient_rms = 120.0
        self._speech_threshold = 380.0
        self._last_transcript = ""
        self._last_error: str | None = None
        self._manual_listen_requested = threading.Event()
        self._pending_barge_frames: list[bytes] = []
        self._speak_finished_event = threading.Event()
        self._speak_finished_event.set()
        self._was_interrupted = False
        self._startup_greeting_lock = threading.Lock()
        self._startup_greeting_triggered = False
        self._auto_startup_greeting = auto_startup_greeting
        self._auto_listen_after_greeting = auto_listen_after_greeting
        self._auto_listen_pending = False
        self._greeted_sessions: set[str] = set()

        if tts_engine is None:
            if hasattr(self._tts, "probe_audio_output"):
                self._tts.probe_audio_output()
            self._sync_provider_startup_milestone()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind active FastAPI event loop so TTS/state events publish before mic start."""
        self._loop = loop

    def set_command_callback(self, callback: CommandCallback) -> None:
        """Register async handler executed when a voice command is recognized."""
        self._command_callback = callback

    def set_stream_command_callback(self, callback: StreamCommandCallback) -> None:
        """Register streaming async handler feeding sentences straight into TTS."""
        self._stream_command_callback = callback

    def status(self) -> dict[str, Any]:
        """Return real-time voice subsystem status."""
        prov = (
            self._tts.provider_status()
            if hasattr(self._tts, "provider_status")
            else None
        )
        snap_startup = self._startup.snapshot()
        return {
            "active": self._running,
            "voice_mode": self._voice_mode,
            "microphone_ready": self._mic_ready,
            "microphone_error": self._mic_error,
            "microphone_name": self._active_mic_name,
            "device_index": self._device_index,
            "wake_word": self._wake_detector.wake_word,
            "wake_word_ready": self._wake_detector.is_ready,
            "wake_word_error": self._wake_detector.init_error,
            "tts_ready": self._tts.is_available,
            "tts_error": self._tts.init_error,
            "is_speaking": self._tts.is_speaking,
            "sensitivity": self._sensitivity,
            "conversation_timeout": self._conversation_timeout,
            "ambient_rms": round(self._ambient_rms, 1),
            "speech_threshold": round(self._speech_threshold, 1),
            "last_transcript": self._last_transcript,
            "last_error": self._last_error,
            "tts_rate": self._tts._rate,
            "tts_volume": self._tts._volume,
            "tts_voice": self._tts._voice_id,
            "tts_provider": prov.active_provider if prov else "sapi5",
            "tts_provider_preferred": prov.preferred_provider if prov else "sapi5",
            "tts_voice_profile": prov.voice_profile if prov else "Windows SAPI5",
            "tts_provider_status": (
                prov.status if prov else ("connected" if self._tts.is_available else "error")
            ),
            "tts_provider_detail": prov.detail if prov else "",
            "tts_fallback_voice": self._tts._voice_id,
            "tts_vram_mb": prov.vram_mb if prov else None,
            "tts_output_device_index": getattr(self._tts, "output_device_index", None),
            "tts_output_device_name": getattr(
                self._tts, "output_device_name", "Default Output"
            ),
            "audio_output_ready": getattr(self._tts, "audio_output_ready", self._tts.is_available),
            "startup_phase": snap_startup.get("phase", "initializing"),
            "auto_startup_greeting": self._auto_startup_greeting,
        }

    def list_outputs(self) -> list[dict[str, Any]]:
        """List available system audio output devices."""
        devices: list[AudioDeviceInfo] = list_output_devices()
        return [
            {
                "index": d.index,
                "name": d.name,
                "channels": d.channels,
                "default_samplerate": d.default_samplerate,
                "is_default": d.is_default,
            }
            for d in devices
        ]

    def mark_backend_ready(self) -> dict[str, Any]:
        """Record backend initialization completion on the startup tracker."""
        self._startup.mark("backend_ready", detail="AppContainer initialized")
        return self._startup.snapshot()

    def startup_status(self) -> dict[str, Any]:
        """Return structured 11-milestone startup readiness & greeting diagnostics."""
        return self._startup.snapshot()

    def diagnostics(self) -> dict[str, Any]:
        """Return live microphone, VAD, STT, and audio output diagnostics."""
        selected_name = self._active_mic_name
        resolved_idx = self._active_mic_index
        try:
            dev_info = sd.query_devices(self._device_index, kind="input")
            if isinstance(dev_info, dict) and not self._running:
                selected_name = str(dev_info.get("name", selected_name)).strip() or selected_name
                if resolved_idx is None:
                    try:
                        val = sd.default.device[0]
                        if val is not None and int(val) >= 0:
                            resolved_idx = int(val)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            pass

        stt_provider = self._last_stt_provider or (
            "groq_whisper_turbo"
            if getattr(self._stt, "_groq_client", None) is not None
            else "google_speech_recognition"
        )
        conn_status = (
            "connected"
            if self._mic_ready
            else ("error" if self._mic_error else "standby")
        )
        return {
            "selected_mic_name": selected_name,
            "device_index": self._device_index,
            "resolved_device_index": resolved_idx,
            "connection_status": conn_status,
            "input_sample_rate": self._stream_samplerate,
            "target_sample_rate": self.SAMPLE_RATE,
            "input_channels": self._stream_channels,
            "live_input_rms": round(self._live_input_rms, 1),
            "noise_floor_rms": round(self._ambient_rms, 1),
            "speech_threshold": round(self._speech_threshold, 1),
            "vad_listening": bool(self._vad_listening and self._running),
            "recording": bool(self._is_recording_utterance or self._mic_test_active),
            "last_transcript": self._last_transcript,
            "stt_provider": stt_provider,
            "stt_model": self._last_stt_model or (
                getattr(self._stt, "primary_model", "whisper-large-v3")
                if getattr(self._stt, "_groq_client", None) is not None
                else "google-web-speech"
            ),
            "transcription_duration_ms": self._last_stt_duration_ms,
            "stt_escalated": self._last_stt_escalated,
            "stt_confidence_logprob": self._last_stt_logprob,
            "stt_no_speech_prob": self._last_stt_no_speech_prob,
            "vad_engine": self._vad.engine_name,
            "vad_speech_prob": round(self._vad.last_prob, 3),
            "vad_threshold": self._vad_config.speech_prob_threshold,
            "pre_roll_ms": self._vad_config.pre_roll_ms,
            "post_roll_ms": self._vad_config.post_roll_ms,
            "silence_timeout_short_ms": self._vad_config.short_silence_ms,
            "silence_timeout_long_ms": self._vad_config.long_silence_ms,
            "clipping_detected": bool(self._last_audio_metrics.get("clipping_percent", 0.0) > 0.1),
            "rejected_transcripts": (
                self._stt.quality_gate.rejected_count
                if hasattr(self._stt, "quality_gate")
                else 0
            ),
            "last_rejection_reason": (
                self._stt.quality_gate.last_rejection_reason
                if hasattr(self._stt, "quality_gate")
                else None
            ),
            "calibration": self._last_calibration,
            "auto_startup_greeting": self._auto_startup_greeting,
            "vocabulary_terms": (
                self._stt.vocabulary.all_terms()
                if hasattr(self._stt, "vocabulary")
                else []
            ),
            "recognition_error": self._last_error,
            "microphone_error": self._mic_error,
            "output_device_index": getattr(self._tts, "output_device_index", None),
            "output_device_name": getattr(
                self._tts, "output_device_name", "Default Output"
            ),
            "audio_output_ready": getattr(
                self._tts, "audio_output_ready", self._tts.is_available
            ),
            "diagnostic_audio_ready": self._last_diag_wav is not None,
            **self._last_audio_metrics,
            "startup": self._startup.snapshot(),
        }

    def get_diagnostic_audio(self) -> bytes | None:
        """Return temporary in-memory 16 kHz diagnostic WAV bytes if recorded."""
        return self._last_diag_wav

    def clear_diagnostic_audio(self) -> dict[str, Any]:
        """Wipe temporary in-memory diagnostic audio recording."""
        self._last_diag_wav = None
        return {"cleared": True, "diagnostic_audio_ready": False}

    def list_microphones(self) -> list[dict[str, Any]]:
        """List available system microphone devices."""
        devices: list[AudioDeviceInfo] = list_input_devices()
        return [
            {
                "index": d.index,
                "name": d.name,
                "channels": d.channels,
                "default_samplerate": d.default_samplerate,
                "is_default": d.is_default,
            }
            for d in devices
        ]

    def list_tts_voices(self) -> list[dict[str, str]]:
        """List installed system TTS voices."""
        return self._tts.list_voices()

    def configure(
        self,
        *,
        device_index: int | None = None,
        update_device_index: bool = False,
        sensitivity: float | None = None,
        conversation_timeout: float | None = None,
        tts_rate: int | None = None,
        tts_volume: float | None = None,
        tts_voice: str | None = None,
        tts_provider: str | None = None,
        tts_fallback_voice: str | None = None,
        tts_output_device_index: int | None = None,
        update_output_device: bool = False,
    ) -> dict[str, Any]:
        """Update voice configuration parameters cleanly."""
        restart_needed = False
        if (update_device_index or device_index is not None) and device_index != self._device_index:
            self._device_index = device_index
            restart_needed = self._running
        if sensitivity is not None:
            self._sensitivity = max(0.1, min(1.0, sensitivity))
            _, self._speech_threshold = calibrate_threshold([], self._sensitivity)
        if conversation_timeout is not None:
            self._conversation_timeout = max(2.0, min(60.0, conversation_timeout))
        try:
            self._tts.configure(
                rate=tts_rate,
                volume=tts_volume,
                voice_id=tts_voice,
                preferred_provider=tts_provider,
                fallback_voice_id=tts_fallback_voice,
                output_device_index=tts_output_device_index,
                update_output_device=update_output_device,
            )
        except TypeError:
            self._tts.configure(
                rate=tts_rate,
                volume=tts_volume,
                voice_id=tts_voice,
                preferred_provider=tts_provider,
                fallback_voice_id=tts_fallback_voice,
            )
        if restart_needed and self._loop is not None:
            self.stop_listening_sync()
            self.start(self._loop, continuous=False)
        self._emit("voice.status", self.status())
        return self.status()

    def retry_tts_provider(self) -> dict[str, Any]:
        """Retry initializing the primary F5-TTS provider and broadcast status."""
        if hasattr(self._tts, "retry_primary_provider"):
            self._tts.retry_primary_provider()
        self._sync_provider_startup_milestone()
        st = self.status()
        self._emit("voice.status", st)
        return st

    def _resolve_capture_params(self) -> tuple[int, int, int, str, int | None]:
        """Inspect active input device so multi-ch arrays open at native rate/channels."""
        raw_cls = getattr(sd, "RawInputStream", None)
        if getattr(raw_cls, "__module__", "") != "sounddevice":
            return (
                self.SAMPLE_RATE,
                1,
                self.BLOCK_SIZE,
                "Simulated Microphone",
                self._device_index,
            )
        capture_sr = self.SAMPLE_RATE
        capture_ch = 1
        capture_block = self.BLOCK_SIZE
        mic_name = "Default Microphone"
        mic_idx = self._device_index
        try:
            dev_info = sd.query_devices(self._device_index, kind="input")
            if isinstance(dev_info, dict):
                mic_name = str(dev_info.get("name", mic_name)).strip() or mic_name
                max_in = int(dev_info.get("max_input_channels", 1) or 1)
                native_sr = int(
                    round(
                        float(
                            dev_info.get("default_samplerate", self.SAMPLE_RATE)
                            or self.SAMPLE_RATE
                        )
                    )
                )
                if max_in > 1 or (native_sr != self.SAMPLE_RATE and native_sr >= 16000):
                    capture_ch = max(1, min(4, max_in))
                    capture_sr = max(16000, native_sr)
                    capture_block = max(
                        256,
                        int(round(self.BLOCK_SIZE * (capture_sr / self.SAMPLE_RATE))),
                    )
                if mic_idx is None:
                    try:
                        val = sd.default.device[0]
                        if val is not None and int(val) >= 0:
                            mic_idx = int(val)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            logger.debug("Falling back to 16kHz mono capture metadata: %s", exc)
        return (capture_sr, capture_ch, capture_block, mic_name, mic_idx)

    def _open_input_stream(
        self, callback: Callable[[Any, int, Any, Any], None]
    ) -> sd.RawInputStream:
        """Open RawInputStream at native params, falling back to 16 kHz mono if rejected."""
        sr, ch, blk, mic_name, mic_idx = self._resolve_capture_params()
        self._channel_energy_ema = None
        self._resample_buffer = np.zeros(0, dtype=np.float32)
        self._native_tail = np.zeros(0, dtype=np.float32)
        self._stream_phase = 0.0
        self._native_ring.clear()
        try:
            stream = sd.RawInputStream(
                samplerate=sr,
                blocksize=blk,
                channels=ch,
                dtype="int16",
                device=self._device_index,
                callback=callback,
            )
            stream.start()
            self._stream_samplerate = sr
            self._stream_channels = ch
            self._stream_blocksize = blk
            self._active_mic_name = mic_name
            self._active_mic_index = mic_idx
            return stream
        except Exception:
            if sr == self.SAMPLE_RATE and ch == 1:
                raise
            stream = sd.RawInputStream(
                samplerate=self.SAMPLE_RATE,
                blocksize=self.BLOCK_SIZE,
                channels=1,
                dtype="int16",
                device=self._device_index,
                callback=callback,
            )
            stream.start()
            self._stream_samplerate = self.SAMPLE_RATE
            self._stream_channels = 1
            self._stream_blocksize = self.BLOCK_SIZE
            self._active_mic_name = mic_name
            self._active_mic_index = mic_idx
            return stream

    def _select_active_channels(self, frames_2d: np.ndarray) -> tuple[np.ndarray, list[float]]:
        """Select dominant non-clipping hardware mic channel to avoid array comb filtering."""
        ch_rms = [
            float(np.sqrt(np.mean(frames_2d[:, c] * frames_2d[:, c])))
            for c in range(frames_2d.shape[1])
        ]
        if frames_2d.shape[1] == 1:
            return frames_2d[:, 0], ch_rms
        clip_fracs = [
            float(np.mean(np.abs(frames_2d[:, c]) >= 32700.0))
            for c in range(frames_2d.shape[1])
        ]
        clean_indices = [c for c, frac in enumerate(clip_fracs) if frac < 0.01]
        candidates = clean_indices if clean_indices else list(range(frames_2d.shape[1]))
        best_col = max(candidates, key=lambda c: ch_rms[c])
        return frames_2d[:, best_col], ch_rms

    def _downmix_and_resample(self, pcm_bytes: bytes) -> list[bytes]:
        """Dominant-channel select + anti-aliased decimation to 16 kHz mono blocks."""
        if self._stream_channels == 1 and self._stream_samplerate == self.SAMPLE_RATE:
            return [pcm_bytes]

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return []

        if self._stream_channels > 1:
            usable = (samples.size // self._stream_channels) * self._stream_channels
            if usable <= 0:
                return []
            frames_2d = samples[:usable].reshape(-1, self._stream_channels)
            ch_energy = np.mean(np.abs(frames_2d), axis=0)
            if (
                self._channel_energy_ema is None
                or self._channel_energy_ema.shape != ch_energy.shape
            ):
                self._channel_energy_ema = ch_energy.copy()
                self._dominant_ch_idx = int(np.argmax(self._channel_energy_ema))
            else:
                self._channel_energy_ema = 0.88 * self._channel_energy_ema + 0.12 * ch_energy
                cur = min(self._dominant_ch_idx, self._stream_channels - 1)
                best = int(np.argmax(self._channel_energy_ema))
                if self._channel_energy_ema[best] > self._channel_energy_ema[cur] * 1.15:
                    self._dominant_ch_idx = best
            mono = frames_2d[:, min(self._dominant_ch_idx, self._stream_channels - 1)]
        else:
            mono = samples

        if self._stream_samplerate != self.SAMPLE_RATE:
            tail = (
                np.concatenate([self._native_tail, mono])
                if self._native_tail.size
                else mono
            )
            step = float(self._stream_samplerate) / float(self.SAMPLE_RATE)
            if tail.size < 6:
                self._native_tail = tail
                return []
            # Lightweight 3-tap low-pass pre-filter [0.25, 0.5, 0.25] cuts high-band aliasing
            filtered = tail.copy()
            filtered[1:-1] = 0.25 * tail[:-2] + 0.5 * tail[1:-1] + 0.25 * tail[2:]
            positions = np.arange(self._stream_phase, float(tail.size - 2), step, dtype=np.float64)
            if positions.size == 0:
                self._native_tail = tail
                return []
            idx_base = np.arange(tail.size, dtype=np.float64)
            resampled = np.interp(positions, idx_base, filtered).astype(np.float32)
            consumed = int(positions[-1] + step)
            consumed = min(consumed, max(0, tail.size - 2))
            self._stream_phase = float(positions[-1] + step) - float(consumed)
            self._native_tail = tail[consumed:].copy()
        else:
            resampled = mono

        if self._resample_buffer.size:
            combined = np.concatenate([self._resample_buffer, resampled])
        else:
            combined = resampled

        chunks: list[bytes] = []
        offset = 0
        total = combined.size
        while offset + self.BLOCK_SIZE <= total:
            blk = np.clip(combined[offset : offset + self.BLOCK_SIZE], -32767.0, 32767.0).astype(
                np.int16
            )
            chunks.append(blk.tobytes())
            offset += self.BLOCK_SIZE
        self._resample_buffer = combined[offset:].copy()
        return chunks

    def _build_hq_pcm_from_native(
        self,
        native_frames: list[np.ndarray],
        fallback_16k_pcm: bytes,
        *,
        vad_start_ms: float | None = None,
        vad_end_ms: float | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Resample continuous raw native capture with 58 dB Kaiser sinc and gather metrics."""
        resamp_label = (
            "native_16k_direct"
            if (self._stream_samplerate == self.SAMPLE_RATE and self._stream_channels == 1)
            else "kaiser_windowed_sinc_58db"
        )
        if native_frames:
            raw_arr = np.concatenate(native_frames, axis=0).astype(np.float32)
            if raw_arr.ndim == 1:
                raw_arr = raw_arr[:, None]
            mono_raw, per_ch_rms = self._select_active_channels(raw_arr)
            raw_rms = float(np.sqrt(np.mean(mono_raw * mono_raw))) if mono_raw.size else 0.0
            raw_peak = int(np.max(np.abs(mono_raw))) if mono_raw.size else 0
            clip_pct = (
                float(np.sum(np.abs(mono_raw) >= 32700.0) * 100.0 / mono_raw.size)
                if mono_raw.size
                else 0.0
            )
            if self._stream_samplerate != self.SAMPLE_RATE:
                hq_16k = sinc_resample_mono(mono_raw, self._stream_samplerate, self.SAMPLE_RATE)
            else:
                hq_16k = mono_raw
            pcm_16k = np.clip(hq_16k, -32767.0, 32767.0).astype(np.int16).tobytes()
        else:
            pcm_16k = fallback_16k_pcm
            arr_fb = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32)
            raw_rms = float(np.sqrt(np.mean(arr_fb * arr_fb))) if arr_fb.size else 0.0
            raw_peak = int(np.max(np.abs(arr_fb))) if arr_fb.size else 0
            per_ch_rms = [round(raw_rms, 1)] if arr_fb.size else []
            clip_pct = (
                float(np.sum(np.abs(arr_fb) >= 32700.0) * 100.0 / arr_fb.size)
                if arr_fb.size
                else 0.0
            )
            resamp_label = "native_16k_direct"

        proc_pcm = SpeechToTextEngine._normalize_pcm(highpass_80hz(pcm_16k, self.SAMPLE_RATE))
        proc_arr = np.frombuffer(proc_pcm, dtype=np.int16).astype(np.float32)
        proc_rms = float(np.sqrt(np.mean(proc_arr * proc_arr))) if proc_arr.size else 0.0
        proc_peak = int(np.max(np.abs(proc_arr))) if proc_arr.size else 0
        dur_ms = round((proc_arr.size / float(self.SAMPLE_RATE)) * 1000.0, 1)
        snr_db: float | None = None
        if proc_rms > 1e-3:
            ratio_db = max(proc_rms, 1.0) / max(self._ambient_rms, 1.0)
            snr_db = round(20.0 * float(np.log10(ratio_db)), 1)

        metrics = {
            "raw_rms": round(raw_rms, 1),
            "raw_peak": raw_peak,
            "processed_rms": round(proc_rms, 1),
            "processed_peak": proc_peak,
            "per_channel_rms": [round(x, 1) for x in per_ch_rms],
            "estimated_snr_db": snr_db,
            "clipping_percent": round(clip_pct, 3),
            "audio_duration_ms": dur_ms,
            "resampling_quality": resamp_label,
            "vad_start_ms": vad_start_ms,
            "vad_end_ms": vad_end_ms,
        }
        self._last_audio_metrics = metrics
        self._last_diag_wav = SpeechToTextEngine._pcm_to_wav_bytes(proc_pcm, self.SAMPLE_RATE)
        return pcm_16k, metrics

    def start(self, loop: asyncio.AbstractEventLoop, *, continuous: bool = False) -> dict[str, Any]:
        """Initialize single microphone input stream and start worker thread."""
        self._loop = loop
        if self._running:
            if continuous:
                self._manual_listen_requested.set()
            return self.status()

        self._stop_event.clear()
        self._clear_audio_queue()
        self._mic_error = None
        self._last_error = None

        try:
            self._stream = self._open_input_stream(self._audio_callback)
            self._mic_ready = True
        except Exception as exc:  # noqa: BLE001
            self._mic_ready = False
            self._mic_error = f"Microphone initialization failed: {exc}"
            self._last_error = self._mic_error
            self._voice_mode = "off"
            logger.warning(self._mic_error)
            self._emit("voice.error", {"message": self._mic_error})
            self._emit("voice.status", self.status())
            return self.status()

        self._running = True
        self._voice_mode = "continuous" if continuous else "wake_word"
        if continuous:
            self._manual_listen_requested.set()
        else:
            self._manual_listen_requested.clear()

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="jarvis-voice-manager",
            daemon=True,
        )
        self._worker_thread.start()
        if hasattr(self._stt, "warm_async"):
            self._stt.warm_async()
        self._emit("voice.status", self.status())
        return self.status()

    def set_auto_startup_greeting(self, enabled: bool) -> None:
        """Enable or disable automatic spoken introduction on launch."""
        self._auto_startup_greeting = bool(enabled)

    def set_custom_vocabulary(self, terms: list[str]) -> list[str]:
        """Update configurable Indian-English/project contextual hints."""
        if hasattr(self._stt, "set_custom_vocabulary"):
            return self._stt.set_custom_vocabulary(terms)
        return []

    def mark_session_greeted(self, session_id: str | None) -> None:
        """Mark an application launch ID as already greeted (survives backend restart)."""
        if session_id and session_id.strip():
            with self._startup_greeting_lock:
                self._greeted_sessions.add(session_id.strip())
                self._startup_greeting_triggered = True

    def _activate_post_greeting_listening(self) -> None:
        """Start continuous listening once startup greeting completes cleanly."""
        if (
            self._running
            or self._loop is None
            or self._loop.is_closed()
            or self._command_callback is None
        ):
            return
        try:
            self.start(self._loop, continuous=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Post-greeting continuous listening failed to start: %s", exc)

    def trigger_listen(self, loop: asyncio.AbstractEventLoop) -> dict[str, Any]:
        """Start voice service if inactive and jump straight to active command listening."""
        self._auto_listen_pending = False
        if self._tts.is_speaking:
            self.interrupt_speech(reason="manual_listen")
        if not self._running:
            return self.start(loop, continuous=True)
        self._manual_listen_requested.set()
        return self.status()

    def stop_listening_sync(self) -> dict[str, Any]:
        """Stop microphone stream and worker thread safely."""
        self._running = False
        self._voice_mode = "off"
        self._stop_event.set()
        self._tts.stop()

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None
        self._mic_ready = False
        self._transition_async(AssistantState.IDLE, reason="voice.stopped", force=True)
        self._emit("voice.status", self.status())
        return self.status()

    def interrupt_speech(self, *, reason: str = "user_interrupt") -> None:
        """Immediately halt active speech playback and broadcast interruption."""
        if self._tts.is_speaking:
            self._was_interrupted = True
            self._tts.stop()
            self._speak_finished_event.set()
            self._transition_async(AssistantState.INTERRUPTED, reason=reason, force=True)
            self._emit("voice.interrupted", {"reason": reason})

    def speak_response(
        self,
        text: str,
        *,
        wait: bool = False,
        kind: str = "response",
        speech_id: str | None = None,
    ) -> bool:
        """Speak assistant response via TTS engine."""
        if not text.strip():
            return False
        self._was_interrupted = False
        self._speak_finished_event.clear()
        try:
            if kind == "response" and speech_id is None:
                started = self._tts.speak(text, wait=wait)
            else:
                started = self._tts.speak(text, wait=wait, kind=kind, speech_id=speech_id)
        except TypeError:
            started = self._tts.speak(text, wait=wait)
        if not started:
            self._speak_finished_event.set()
        return started

    def _sync_provider_startup_milestone(self) -> None:
        prov = self._tts.provider_status() if hasattr(self._tts, "provider_status") else None
        if prov is None:
            if self._tts.is_available:
                self._startup.mark("f5_tts_ready", detail="TTS ready")
            return
        if prov.status in {"connected", "fallback_active"}:
            self._startup.mark("f5_tts_ready", detail=f"{prov.active_provider}: {prov.detail}")
        elif prov.status == "error":
            self._startup.set_failed(prov.detail or "TTS provider failed")

    def _handle_tts_provider_status(self, _snap: Any) -> None:
        self._sync_provider_startup_milestone()
        self._emit("voice.status", self.status())
        self._emit("voice.startup_status", self._startup.snapshot())

    def _handle_tts_playback_milestone(self, kind: str, milestone: str, detail: str) -> None:
        if milestone == "audio_output_ready":
            self._startup.mark("audio_output_ready", detail=detail)
            tts_obj = getattr(self, "_tts", None)
            self._startup.set_output_device(
                getattr(tts_obj, "output_device_name", detail) if tts_obj is not None else detail,
            )
            self._emit("voice.startup_status", self._startup.snapshot())
            return
        if kind != "startup_greeting":
            return
        self._startup.mark(milestone, detail=detail)
        self._emit("voice.startup_status", self._startup.snapshot())

    def trigger_startup_greeting_once(
        self,
        text: str = "",
        *,
        frontend_ready: bool = True,
        avatar_ready: bool = True,
        session_id: str | None = None,
        auto_listen_after: bool | None = None,
        allow_when_disabled: bool = False,
    ) -> dict[str, Any]:
        """Idempotently trigger one-time startup intro, then enter continuous listening."""
        with self._startup_greeting_lock:
            if frontend_ready:
                self._startup.mark("frontend_ready", detail="Frontend active")
            if avatar_ready:
                self._startup.mark("avatar_ready", detail="Avatar ready")
            if hasattr(self._tts, "probe_audio_output") and not getattr(
                self._tts, "audio_output_ready", True
            ):
                self._tts.probe_audio_output()
            st = self.status()
            sid_clean = session_id.strip() if session_id else ""
            should_listen = (
                self._auto_listen_after_greeting
                if auto_listen_after is None
                else bool(auto_listen_after)
            )
            if self._startup_greeting_triggered or (
                sid_clean and sid_clean in self._greeted_sessions
            ):
                return {
                    "started": False,
                    "already_triggered": True,
                    "waiting_for_provider": False,
                    "speech_id": None,
                    "status": st,
                    "startup_status": self._startup.snapshot(),
                }
            if not self._auto_startup_greeting and not allow_when_disabled:
                if sid_clean:
                    self._greeted_sessions.add(sid_clean)
                self._startup_greeting_triggered = True
                self._startup.mark("greeting_finished", detail="disabled_by_setting")
                snap = self._startup.snapshot()
                self._emit("voice.startup_status", snap)
                if should_listen:
                    self._activate_post_greeting_listening()
                return {
                    "started": False,
                    "already_triggered": True,
                    "waiting_for_provider": False,
                    "speech_id": None,
                    "status": self.status(),
                    "startup_status": snap,
                }
            if st.get("tts_provider_status") == "loading":
                return {
                    "started": False,
                    "already_triggered": False,
                    "waiting_for_provider": True,
                    "speech_id": None,
                    "status": st,
                    "startup_status": self._startup.snapshot(),
                }
            out_ready = getattr(self._tts, "audio_output_ready", self._tts.is_available)
            if not self._tts.is_available or not out_ready:
                if sid_clean:
                    self._greeted_sessions.add(sid_clean)
                self._startup_greeting_triggered = True
                self._startup.set_failed("Audio output device unavailable")
                snap = self._startup.snapshot()
                self._emit("voice.startup_status", snap)
                if should_listen:
                    self._activate_post_greeting_listening()
                return {
                    "started": False,
                    "already_triggered": False,
                    "waiting_for_provider": False,
                    "speech_id": None,
                    "status": self.status(),
                    "startup_status": snap,
                }
            if self._tts.is_speaking or self._state.state != AssistantState.IDLE:
                return {
                    "started": False,
                    "already_triggered": False,
                    "waiting_for_provider": False,
                    "speech_id": None,
                    "status": st,
                    "startup_status": self._startup.snapshot(),
                }

            effective_text = text.strip() or build_startup_greeting_text(
                tts_provider=str(st.get("tts_provider", "f5_tts")),
                audio_output_ready=bool(out_ready),
                mic_available=len(list_input_devices()) > 0,
            )
            self._startup_greeting_triggered = True
            if sid_clean:
                self._greeted_sessions.add(sid_clean)
            self._auto_listen_pending = should_listen
            sid = f"intro-{uuid.uuid4().hex[:8]}"
            self._startup.mark("greeting_requested", detail=f"speech_id={sid}")
            started = self.speak_response(
                effective_text,
                wait=False,
                kind="startup_greeting",
                speech_id=sid,
            )
            if not started:
                self._auto_listen_pending = False
                self._startup_greeting_triggered = False
                self._startup.set_failed("TTS rejected startup greeting")
            snap = self._startup.snapshot()
            self._emit("voice.startup_status", snap)
            return {
                "started": started,
                "already_triggered": False,
                "waiting_for_provider": False,
                "speech_id": sid if started else None,
                "status": self.status(),
                "startup_status": snap,
            }

    def calibrate_microphone(
        self,
        *,
        ambient_seconds: float = 1.5,
        speech_seconds: float = 3.0,
    ) -> dict[str, Any]:
        """Measure ambient floor + user speaking RMS, SNR, clipping, and tune VAD thresholds."""
        with self._mic_test_lock:
            while not self._mic_test_queue.empty():
                try:
                    self._mic_test_queue.get_nowait()
                except queue.Empty:
                    break

            temp_stream: sd.RawInputStream | None = None
            amb_frames: list[bytes] = []
            speech_frames: list[bytes] = []
            frame_secs = self.BLOCK_SIZE / float(self.SAMPLE_RATE)
            amb_target = max(8, int(ambient_seconds / frame_secs))
            speech_target = max(12, int(speech_seconds / frame_secs))
            started_temp = False

            try:
                self._mic_test_active = True
                if not self._running:
                    def _cal_cb(indata: Any, _f: int, _t: Any, _s: Any) -> None:
                        for chunk in self._downmix_and_resample(bytes(indata)):
                            if not self._mic_test_queue.full():
                                self._mic_test_queue.put_nowait(chunk)
                            self._live_input_rms = compute_rms(chunk)

                    temp_stream = self._open_input_stream(_cal_cb)
                    started_temp = True
                    self._mic_ready = True
                    self._mic_error = None

                amb_deadline = time.monotonic() + ambient_seconds + 0.5
                while len(amb_frames) < amb_target and time.monotonic() < amb_deadline:
                    try:
                        amb_frames.append(self._mic_test_queue.get(timeout=0.1))
                    except queue.Empty:
                        continue

                self._emit(
                    "voice.calibration_phase",
                    {"phase": "speech", "prompt": "Speak naturally for 3 seconds..."},
                )
                sp_deadline = time.monotonic() + speech_seconds + 0.5
                while len(speech_frames) < speech_target and time.monotonic() < sp_deadline:
                    try:
                        speech_frames.append(self._mic_test_queue.get(timeout=0.1))
                    except queue.Empty:
                        continue
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Microphone calibration failed: {exc}"
                self._mic_error = err_msg
                return {"status": "error", "error": err_msg}
            finally:
                self._mic_test_active = False
                if temp_stream is not None:
                    try:
                        temp_stream.stop()
                        temp_stream.close()
                    except Exception:  # noqa: BLE001
                        pass
                if started_temp and not self._running:
                    self._mic_ready = False

            amb_rms, base_thresh = calibrate_threshold(amb_frames, self._sensitivity)
            sp_rms_list = [compute_rms(f) for f in speech_frames if f]
            voiced_vals = sorted(r for r in sp_rms_list if r > amb_rms * 1.4)
            speech_rms = float(np.median(voiced_vals)) if voiced_vals else float(
                np.max(sp_rms_list) if sp_rms_list else amb_rms
            )
            all_arr = (
                np.frombuffer(b"".join(speech_frames), dtype=np.int16)
                if speech_frames
                else np.zeros(0, dtype=np.int16)
            )
            speech_peak = int(np.max(np.abs(all_arr))) if all_arr.size else 0
            clip_pct = (
                round(float(np.sum(np.abs(all_arr) >= 32700) * 100.0 / all_arr.size), 3)
                if all_arr.size
                else 0.0
            )
            snr_db = round(20.0 * float(np.log10(max(speech_rms, 1.0) / max(amb_rms, 1.0))), 1)

            # Recommend threshold safely between ambient floor and active speech median
            if speech_rms > amb_rms * 1.8:
                rec_thresh = max(amb_rms * 2.1, amb_rms + (speech_rms - amb_rms) * 0.28, 95.0)
                ratio_margin = rec_thresh / max(amb_rms, 40.0) - 2.0
                rec_sens = max(0.25, min(0.85, 1.15 - ratio_margin * 0.35))
            else:
                rec_thresh = base_thresh
                rec_sens = self._sensitivity

            self._ambient_rms = amb_rms
            self._speech_threshold = float(rec_thresh)
            self._sensitivity = round(float(rec_sens), 2)

            signal_quality = (
                "clipping"
                if clip_pct > 0.5
                else (
                    "very_low_signal"
                    if speech_rms < 130.0
                    else ("good" if snr_db >= 10.0 else "noisy_environment")
                )
            )
            cal_report = {
                "status": "ok",
                "mic_name": self._active_mic_name,
                "ambient_rms": round(amb_rms, 1),
                "speech_rms": round(speech_rms, 1),
                "speech_peak": speech_peak,
                "estimated_snr_db": snr_db,
                "clipping_percent": clip_pct,
                "clipping_detected": clip_pct > 0.5,
                "recommended_threshold": round(float(rec_thresh), 1),
                "recommended_sensitivity": self._sensitivity,
                "signal_quality": signal_quality,
            }
            self._last_calibration = cal_report
            self._emit("voice.status", self.status())
            return cal_report

    def run_mic_test(
        self, duration_seconds: float = 4.5, *, expected_text: str = ""
    ) -> dict[str, Any]:
        """Record a short standalone sample from the configured mic and return STT diagnostics."""
        with self._mic_test_lock:
            while not self._mic_test_queue.empty():
                try:
                    self._mic_test_queue.get_nowait()
                except queue.Empty:
                    break

            temp_stream: sd.RawInputStream | None = None
            frames: list[bytes] = []
            frame_secs = self.BLOCK_SIZE / float(self.SAMPLE_RATE)
            max_frames = max(16, int(duration_seconds / frame_secs))
            started_temp = False
            cap_t0 = time.monotonic()
            vad_start_ts: float | None = None
            vad_end_ts: float = cap_t0

            try:
                self._mic_test_active = True
                if not self._running:
                    self._native_ring.clear()

                    def _test_cb(indata: Any, _f: int, _t: Any, _s: Any) -> None:
                        raw_bytes = bytes(indata)
                        self._record_native_block(raw_bytes)
                        for chunk in self._downmix_and_resample(raw_bytes):
                            if not self._mic_test_queue.full():
                                self._mic_test_queue.put_nowait(chunk)
                            self._live_input_rms = compute_rms(chunk)

                    temp_stream = self._open_input_stream(_test_cb)
                    started_temp = True
                    self._mic_ready = True
                    self._mic_error = None
                    cap_t0 = time.monotonic()

                deadline = cap_t0 + duration_seconds + 0.6
                speaking = False
                silent_after = 0
                onset_frames = 0
                onset_thresh = max(self._speech_threshold * 0.85, 160.0)
                while len(frames) < max_frames and time.monotonic() < deadline:
                    try:
                        chunk = self._mic_test_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    now_ts = time.monotonic()
                    frames.append(chunk)
                    rms = compute_rms(chunk)
                    if rms >= onset_thresh:
                        onset_frames += 1
                        if onset_frames >= 2 and not speaking:
                            speaking = True
                            vad_start_ts = max(cap_t0, now_ts - 0.5)
                        silent_after = 0
                        vad_end_ts = now_ts
                    else:
                        onset_frames = 0
                        if speaking:
                            vad_end_ts = now_ts
                            silent_after += 1
                            if silent_after >= 20 and len(frames) >= 24:
                                break
                if vad_end_ts <= cap_t0:
                    vad_end_ts = time.monotonic()
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Mic test capture failed: {exc}"
                self._mic_error = err_msg
                self._last_error = err_msg
                return {
                    "status": "error",
                    "transcript": "",
                    "provider": "",
                    "stt_model": "",
                    "duration_ms": 0.0,
                    "peak_rms": 0.0,
                    "avg_rms": 0.0,
                    "sample_rate": self._stream_samplerate,
                    "channels": self._stream_channels,
                    "mic_name": self._active_mic_name,
                    "diagnostic_audio_ready": False,
                    **self._last_audio_metrics,
                    "error": err_msg,
                }
            finally:
                self._mic_test_active = False
                if temp_stream is not None:
                    try:
                        temp_stream.stop()
                        temp_stream.close()
                    except Exception:  # noqa: BLE001
                        pass
                if started_temp and not self._running:
                    self._mic_ready = False

            if not frames:
                return {
                    "status": "no_audio",
                    "transcript": "",
                    "provider": "",
                    "stt_model": "",
                    "duration_ms": 0.0,
                    "peak_rms": 0.0,
                    "avg_rms": 0.0,
                    "sample_rate": self._stream_samplerate,
                    "channels": self._stream_channels,
                    "mic_name": self._active_mic_name,
                    "diagnostic_audio_ready": False,
                    **self._last_audio_metrics,
                    "error": "No microphone frames received.",
                }

            win_start = vad_start_ts if vad_start_ts is not None else cap_t0
            native_frames = self._slice_native_frames(win_start, vad_end_ts + 0.04)
            v_start_ms = round((win_start - cap_t0) * 1000.0, 1)
            v_end_ms = round((vad_end_ts - cap_t0) * 1000.0, 1)
            hq_pcm, metrics = self._build_hq_pcm_from_native(
                native_frames,
                b"".join(frames),
                vad_start_ms=v_start_ms,
                vad_end_ms=v_end_ms,
            )

            t0 = time.perf_counter()
            stt = self._stt.transcribe_pcm(hq_pcm, self.SAMPLE_RATE)
            stt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            self._last_stt_provider = stt.provider
            self._last_stt_model = getattr(stt, "model", "") or self._last_stt_model
            self._last_stt_duration_ms = stt_ms
            self._last_stt_escalated = bool(getattr(stt, "escalated", False))
            self._last_stt_logprob = getattr(stt, "avg_logprob", None)
            self._last_stt_no_speech_prob = getattr(stt, "no_speech_prob", None)
            if stt.status == "ok" and stt.text.strip():
                self._last_transcript = stt.text.strip()
                self._last_error = None
            elif stt.error:
                self._last_error = stt.error

            transcript_text = stt.text.strip()
            wer_val: float | None = None
            cer_val: float | None = None
            if expected_text.strip() and transcript_text:
                wer_val, cer_val = compute_wer_cer(expected_text.strip(), transcript_text)

            return {
                "status": stt.status,
                "transcript": transcript_text,
                "raw_transcript": getattr(stt, "raw_text", transcript_text),
                "expected_text": expected_text.strip() or None,
                "wer": wer_val,
                "cer": cer_val,
                "provider": stt.provider,
                "stt_model": getattr(stt, "model", ""),
                "escalated": self._last_stt_escalated,
                "avg_logprob": self._last_stt_logprob,
                "no_speech_prob": self._last_stt_no_speech_prob,
                "gate_reason": getattr(stt, "gate_reason", None),
                "duration_ms": stt_ms,
                "peak_rms": float(metrics["processed_peak"]),
                "avg_rms": float(metrics["processed_rms"]),
                "sample_rate": self._stream_samplerate,
                "channels": self._stream_channels,
                "mic_name": self._active_mic_name,
                "diagnostic_audio_ready": self._last_diag_wav is not None,
                **metrics,
                "error": stt.error,
            }

    def begin_speech_stream(
        self,
        *,
        kind: str = "response",
        speech_id: str | None = None,
    ) -> SpeechStreamHandle | None:
        """Open a streaming TTS session if supported by the engine."""
        if not hasattr(self._tts, "begin_speech_stream"):
            return None
        self._was_interrupted = False
        self._speak_finished_event.clear()
        handle = self._tts.begin_speech_stream(kind=kind, speech_id=speech_id)
        if handle is None:
            self._speak_finished_event.set()
        return handle

    def _record_native_block(self, raw_bytes: bytes) -> None:
        if not raw_bytes:
            return
        arr = np.frombuffer(raw_bytes, dtype=np.int16)
        if arr.size == 0:
            return
        if self._stream_channels > 1:
            usable = (arr.size // self._stream_channels) * self._stream_channels
            if usable <= 0:
                return
            arr = arr[:usable].reshape(-1, self._stream_channels)
        else:
            arr = arr.reshape(-1, 1)
        self._native_ring.append((time.monotonic(), arr.copy()))

    def _slice_native_frames(self, t_start: float, t_end: float) -> list[np.ndarray]:
        snap = list(self._native_ring)
        return [arr for ts, arr in snap if t_start <= ts <= t_end]

    async def shutdown(self) -> None:
        """Cleanly terminate microphone capture, worker thread, and TTS engine."""
        self.stop_listening_sync()
        self.clear_diagnostic_audio()
        self._tts.shutdown()

    def _audio_callback(
        self,
        indata: Any,
        _frames: int,
        _time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            logger.debug("Audio input status flag: %s", status)
        if self._stop_event.is_set():
            return
        raw_bytes = bytes(indata)
        self._record_native_block(raw_bytes)
        for pcm in self._downmix_and_resample(raw_bytes):
            self._live_input_rms = compute_rms(pcm)
            if self._mic_test_active:
                if self._mic_test_queue.full():
                    try:
                        self._mic_test_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._mic_test_queue.put_nowait(pcm)
                continue
            if self._audio_queue.full():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    pass
            self._audio_queue.put_nowait(pcm)

    def _clear_audio_queue(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(
            self._bus.publish(event_type, payload),
            self._loop,
        )

    def _transition_begin_processing_async(self, *, reason: str = "stt.transcribing") -> None:
        """Serialize transition to PROCESSING cleanly (preempting lingering SPEAKING if needed)."""
        if self._loop is None or self._loop.is_closed():
            return
        coro = self._state.begin_processing(reason=reason)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            self._loop.create_task(coro)
            return
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            fut.result(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass

    def _finish_speaking_async(
        self,
        target: AssistantState,
        *,
        expected_turn_id: int | None = None,
        reason: str = "tts.finished",
    ) -> None:
        """Release SPEAKING via serialized turn-checked state machine transition."""
        if self._loop is None or self._loop.is_closed():
            return
        coro = self._state.finish_speaking(
            target, expected_turn_id=expected_turn_id, reason=reason
        )
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            self._loop.create_task(coro)
            return
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            fut.result(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass

    def _transition_async(
        self,
        target: AssistantState,
        *,
        reason: str = "",
        force: bool = False,
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        coro = self._state.transition(target, reason=reason, force=force)
        if running_loop is self._loop:
            self._loop.create_task(coro)
            return

        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            fut.result(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass

    def _handle_tts_start(self, text: str) -> None:
        self._interruption.mark_tts_started()
        if hasattr(self._stt, "record_spoken_tts"):
            self._stt.record_spoken_tts(text)
        self._speak_finished_event.clear()
        self._transition_async(AssistantState.SPEAKING, reason="tts.started", force=True)
        if not hasattr(self._tts, "_on_speech_meta") or self._tts._on_speech_meta is None:
            self._emit("voice.tts_started", {"text": text, "kind": "response"})

    def _handle_tts_word(self, word: str, visemes: list[VisemeFrame]) -> None:
        payload: dict[str, Any] = {"word": word, "visemes": visemes}
        if self._active_speech_id:
            payload["speech_id"] = self._active_speech_id
        self._emit("voice.tts_word", payload)

    def _handle_tts_meta(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "voice.tts_started":
            self._active_speech_id = payload.get("speech_id")
        elif event_type == "voice.tts_finished":
            self._active_speech_id = None
            timings = payload.get("timings")
            if payload.get("kind") == "startup_greeting" and not payload.get("interrupted"):
                detail = (
                    f"audio_ms={timings.get('total_audio_ms')}"
                    if isinstance(timings, dict) and timings.get("total_audio_ms")
                    else "completed"
                )
                self._startup.mark("greeting_finished", detail=detail)
                self._emit("voice.startup_status", self._startup.snapshot())
            if isinstance(timings, dict) and timings.get("total_audio_ms"):
                logger.info(
                    "TTS session [%s] audio_ms=%s first_chunk_synth_ms=%s words=%s wpm=%s",
                    payload.get("kind", "response"),
                    timings.get("total_audio_ms"),
                    timings.get("first_chunk_synth_ms"),
                    timings.get("words"),
                    timings.get("actual_wpm"),
                )
        self._emit(event_type, payload)

    def _handle_tts_finish(self, interrupted: bool) -> None:
        self._was_interrupted = interrupted
        self._speak_finished_event.set()
        if not hasattr(self._tts, "_on_speech_meta") or self._tts._on_speech_meta is None:
            self._emit("voice.tts_finished", {"interrupted": interrupted})
        if (
            not interrupted
            and self._startup_greeting_triggered
            and "greeting_finished" not in self._startup.snapshot().get("milestones", {})
        ):
            self._startup.mark("greeting_finished", detail="completed")
            self._emit("voice.startup_status", self._startup.snapshot())
        if not interrupted:
            next_state = (
                AssistantState.LISTENING
                if self._running and self._voice_mode == "continuous"
                else AssistantState.IDLE
            )
            self._finish_speaking_async(next_state, reason="tts.finished")
        if self._auto_listen_pending:
            self._auto_listen_pending = False
            threading.Thread(
                target=self._activate_post_greeting_listening,
                name="jarvis-post-greeting-listen",
                daemon=True,
            ).start()

    def _handle_tts_error(self, message: str) -> None:
        self._last_error = message
        self._speak_finished_event.set()
        self._emit("voice.error", {"message": message})

    def _calibrate_ambient_noise(self) -> None:
        frames: list[bytes] = []
        deadline = time.monotonic() + 0.7
        while time.monotonic() < deadline and not self._stop_event.is_set():
            try:
                frames.append(self._audio_queue.get(timeout=0.1))
            except queue.Empty:
                continue
        self._ambient_rms, self._speech_threshold = calibrate_threshold(frames, self._sensitivity)
        self._emit("voice.status", self.status())

    def _capture_utterance(
        self,
        *,
        idle_timeout: float,
        seed_frames: list[bytes] | None = None,
    ) -> bytes | None:
        """Capture one spoken command using Silero VAD / DSP endpointing with click rejection."""
        self._vad.reset()
        detector = SpeechEndpointDetector(
            self._vad, self._vad_config, seed_frames=seed_frames
        )
        start_time = time.monotonic()
        self._last_utterance_window = None
        self._vad_listening = True
        self._is_recording_utterance = bool(seed_frames)
        try:
            while not self._stop_event.is_set():
                if self._mic_test_active:
                    time.sleep(0.05)
                    continue
                if self._tts.is_speaking:
                    return None
                if not detector.is_speaking and (time.monotonic() - start_time) >= idle_timeout:
                    return None

                try:
                    frame = self._audio_queue.get(timeout=0.1)
                    self._consecutive_empty_reads = 0
                except queue.Empty:
                    self._consecutive_empty_reads += 1
                    if (
                        self._consecutive_empty_reads >= 35
                        and self._stream is not None
                        and getattr(self._stream, "active", True) is False
                    ):
                        self._recover_mic_stream()
                    continue

                rms = compute_rms(frame)
                res = detector.process_frame(
                    frame,
                    rms=rms,
                    speech_threshold=self._speech_threshold,
                    ambient_rms=self._ambient_rms,
                )
                self._is_recording_utterance = res.is_speech_active
                if res.utterance_pcm is not None:
                    if res.vad_start_ts is not None and res.vad_end_ts is not None:
                        self._last_utterance_window = (
                            res.vad_start_ts,
                            res.vad_end_ts,
                            start_time,
                        )
                    return res.utterance_pcm
        finally:
            self._vad_listening = False
            self._is_recording_utterance = False

        return None

    def _recover_mic_stream(self) -> None:
        """Attempt clean single-stream recovery if Windows microphone disconnected temporarily."""
        if not self._running or self._stop_event.is_set():
            return
        try:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:  # noqa: BLE001
                    pass
                self._stream = None
            self._stream = self._open_input_stream(self._audio_callback)
            self._mic_ready = True
            self._mic_error = None
            self._consecutive_empty_reads = 0
            self._emit("voice.status", self.status())
        except Exception as exc:  # noqa: BLE001
            self._mic_ready = False
            self._mic_error = f"Microphone disconnected: {exc}"
            self._emit("voice.status", self.status())

    def _drain_post_tts_echo(self, delay_seconds: float = 0.28) -> None:
        """Allow speaker reverb to decay, purge buffered echo PCM, and reset wake recognizer."""
        if delay_seconds > 0 and not self._stop_event.is_set():
            time.sleep(delay_seconds)
        self._clear_audio_queue()
        self._wake_detector.reset()

    def _monitor_tts_for_barge_in(self) -> list[bytes] | None:
        """Wait for TTS completion while monitoring microphone for user barge-in."""
        recent_frames: deque[bytes] = deque(maxlen=6)
        while not self._stop_event.is_set() and not self._speak_finished_event.is_set():
            try:
                frame = self._audio_queue.get(timeout=0.08)
            except queue.Empty:
                continue
            recent_frames.append(frame)
            rms = compute_rms(frame)
            tts_rms = float(getattr(self._tts, "current_output_rms", 0.0) or 0.0)
            if self._interruption.check_barge_in(
                rms, self._speech_threshold, tts_output_rms=tts_rms
            ):
                self.interrupt_speech(reason="voice.barge_in")
                return list(recent_frames)
        return None

    def _run_command(self, text: str) -> str | None:
        if self._command_callback is None or self._loop is None or self._loop.is_closed():
            return None
        fut = asyncio.run_coroutine_threadsafe(self._command_callback(text), self._loop)
        try:
            return fut.result(timeout=120.0)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"Voice command execution failed: {exc}"
            self._emit("voice.error", {"message": self._last_error})
            self._transition_async(AssistantState.ERROR, reason="command.error", force=True)
            return None

    def _run_command_streamed(
        self,
        text: str,
        *,
        t_speech_end: float,
        t_stt_done: float,
    ) -> list[bytes] | None:
        """Stream Groq sentences directly to TTS while monitoring live mic barge-in."""
        if self._stream_command_callback is None or self._loop is None or self._loop.is_closed():
            t_ai0 = time.perf_counter()
            reply_text = self._run_command(text)
            t_ai1 = time.perf_counter()
            if reply_text and not self._stop_event.is_set():
                if self.speak_response(reply_text, wait=False):
                    barge = self._monitor_tts_for_barge_in()
                    if barge:
                        return barge
                self._drain_post_tts_echo()
            logger.info(
                "Voice turn metrics (non-stream): stt_ms=%.1f ai_ms=%.1f",
                (t_stt_done - t_speech_end) * 1000.0,
                (t_ai1 - t_ai0) * 1000.0,
            )
            return None

        stream_handle = self.begin_speech_stream(kind="response")
        t_ai0 = time.perf_counter()
        milestones: dict[str, float] = {}
        first_sentence_sent = False

        def _on_first_token() -> None:
            milestones.setdefault("t_first_token", time.perf_counter())

        def _on_sentence(sentence: str) -> None:
            nonlocal first_sentence_sent
            if not first_sentence_sent:
                first_sentence_sent = True
                milestones["t_first_sentence"] = time.perf_counter()
            if stream_handle is not None:
                stream_handle.push_sentence(sentence)

        fut = asyncio.run_coroutine_threadsafe(
            self._stream_command_callback(text, _on_first_token, _on_sentence),
            self._loop,
        )

        recent_frames: deque[bytes] = deque(maxlen=6)
        barge_captured: list[bytes] | None = None
        try:
            while not fut.done() and not self._stop_event.is_set():
                if (time.perf_counter() - t_ai0) > 120.0:
                    fut.cancel()
                    raise TimeoutError("Voice command streaming timed out")
                try:
                    frame = self._audio_queue.get(timeout=0.04)
                except queue.Empty:
                    continue
                if self._tts.is_speaking:
                    recent_frames.append(frame)
                    rms = compute_rms(frame)
                    tts_rms = float(getattr(self._tts, "current_output_rms", 0.0) or 0.0)
                    if self._interruption.check_barge_in(
                        rms, self._speech_threshold, tts_output_rms=tts_rms
                    ):
                        self.interrupt_speech(reason="voice.barge_in")
                        barge_captured = list(recent_frames)
                        break

            if not fut.done() and barge_captured is not None:
                fut.cancel()
                return barge_captured

            reply_text = fut.result(timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            if stream_handle is not None:
                stream_handle.finish()
            self._speak_finished_event.set()
            self._last_error = f"Voice command execution failed: {exc}"
            self._emit("voice.error", {"message": self._last_error})
            self._transition_async(AssistantState.ERROR, reason="command.error", force=True)
            return None
        finally:
            if stream_handle is not None:
                stream_handle.finish()

        t_ai_done = time.perf_counter()
        if not reply_text:
            self._speak_finished_event.set()
            return None

        # Continue waiting for TTS playback while watching microphone for barge-in
        if self._tts.is_speaking or not self._speak_finished_event.is_set():
            barge = self._monitor_tts_for_barge_in()
            if barge:
                return barge

        t_play = stream_handle.timings.get("first_audio_play_ts") if stream_handle else None
        metrics = {
            "stt_ms": round((t_stt_done - t_speech_end) * 1000.0, 1),
            "ai_ttfb_ms": (
                round((milestones["t_first_token"] - t_ai0) * 1000.0, 1)
                if "t_first_token" in milestones
                else None
            ),
            "first_sentence_ms": (
                round((milestones["t_first_sentence"] - t_ai0) * 1000.0, 1)
                if "t_first_sentence" in milestones
                else None
            ),
            "ai_total_ms": round((t_ai_done - t_ai0) * 1000.0, 1),
            "first_chunk_synth_ms": (
                stream_handle.timings.get("first_chunk_synth_ms") if stream_handle else None
            ),
            "end_to_first_audio_ms": (
                round((float(t_play) - t_speech_end) * 1000.0, 1) if t_play else None
            ),
            "actual_wpm": stream_handle.timings.get("actual_wpm") if stream_handle else None,
        }
        self._last_pipeline_metrics = metrics
        logger.info("Voice pipeline timings=%s", metrics)
        self._emit("pipeline.metrics", metrics)
        self._drain_post_tts_echo()
        return None

    def _worker_loop(self) -> None:
        self._calibrate_ambient_noise()
        was_tts_speaking = False

        while not self._stop_event.is_set():
            if self._mic_test_active:
                self._vad_listening = False
                time.sleep(0.05)
                continue
            if self._manual_listen_requested.is_set():
                self._manual_listen_requested.clear()
                self._voice_mode = "continuous"
                self._emit("voice.status", self.status())

            if self._voice_mode == "wake_word":
                self._vad_listening = not self._tts.is_speaking
                if not self._tts.is_speaking and was_tts_speaking:
                    was_tts_speaking = False
                    self._drain_post_tts_echo()
                if not self._tts.is_speaking and self._state.state != AssistantState.IDLE:
                    self._transition_async(
                        AssistantState.IDLE, reason="wake_word.waiting", force=True
                    )
                try:
                    frame = self._audio_queue.get(timeout=0.1)
                    self._consecutive_empty_reads = 0
                except queue.Empty:
                    self._consecutive_empty_reads += 1
                    if (
                        self._consecutive_empty_reads >= 35
                        and self._stream is not None
                        and getattr(self._stream, "active", True) is False
                    ):
                        self._recover_mic_stream()
                    continue

                if self._tts.is_speaking:
                    was_tts_speaking = True
                    rms = compute_rms(frame)
                    tts_rms = float(getattr(self._tts, "current_output_rms", 0.0) or 0.0)
                    if self._interruption.check_barge_in(
                        rms, self._speech_threshold, tts_output_rms=tts_rms
                    ):
                        was_tts_speaking = False
                        self.interrupt_speech(reason="voice.barge_in")
                        self._pending_barge_frames = [frame]
                        self._voice_mode = "continuous"
                        self._emit("voice.status", self.status())
                    continue

                if was_tts_speaking:
                    was_tts_speaking = False
                    self._drain_post_tts_echo()
                    continue

                if self._wake_detector.process_pcm(frame):
                    self._emit("voice.wake_detected", {"wake_word": self._wake_detector.wake_word})
                    self._voice_mode = "continuous"
                    self._emit("voice.status", self.status())
                    self.speak_response("Yes, I am listening.", wait=True)
                    self._drain_post_tts_echo()
                continue

            # Continuous command listening mode
            if self._tts.is_speaking:
                barge_frames = self._monitor_tts_for_barge_in()
                if barge_frames:
                    self._pending_barge_frames = barge_frames
                else:
                    self._drain_post_tts_echo()
                continue

            self._transition_async(AssistantState.LISTENING, reason="voice.listening", force=True)
            seed = self._pending_barge_frames
            self._pending_barge_frames = []

            pcm_utterance = self._capture_utterance(
                idle_timeout=self._conversation_timeout,
                seed_frames=seed,
            )
            if self._stop_event.is_set():
                break

            if self._tts.is_speaking:
                barge_frames = self._monitor_tts_for_barge_in()
                if barge_frames:
                    self._pending_barge_frames = barge_frames
                else:
                    self._drain_post_tts_echo()
                continue

            if pcm_utterance is None:
                # Idle timeout expired -> return to wake-word mode
                self._voice_mode = "wake_word"
                self._wake_detector.reset()
                self._emit("voice.timeout", {"timeout_seconds": self._conversation_timeout})
                self._emit("voice.status", self.status())
                continue

            t_speech_end = time.perf_counter()
            self._transition_begin_processing_async(reason="stt.transcribing")
            hq_pcm = pcm_utterance
            if self._last_utterance_window is not None:
                v_start, v_end, cap_t0 = self._last_utterance_window
                native_frames = self._slice_native_frames(v_start, v_end + 0.04)
                hq_pcm, _ = self._build_hq_pcm_from_native(
                    native_frames,
                    pcm_utterance,
                    vad_start_ms=round((v_start - cap_t0) * 1000.0, 1),
                    vad_end_ms=round((v_end - cap_t0) * 1000.0, 1),
                )
            stt = self._stt.transcribe_pcm(hq_pcm, self.SAMPLE_RATE)
            t_stt_done = time.perf_counter()
            self._last_stt_provider = stt.provider
            self._last_stt_model = getattr(stt, "model", "") or self._last_stt_model
            self._last_stt_duration_ms = round((t_stt_done - t_speech_end) * 1000.0, 1)
            self._last_stt_escalated = bool(getattr(stt, "escalated", False))
            self._last_stt_logprob = getattr(stt, "avg_logprob", None)
            self._last_stt_no_speech_prob = getattr(stt, "no_speech_prob", None)

            if stt.status == "unknown_speech":
                continue
            if stt.status == "uncertain_speech":
                self._emit(
                    "voice.transcript_rejected",
                    {
                        "raw_text": getattr(stt, "raw_text", ""),
                        "reason": getattr(stt, "gate_reason", "uncertain_speech"),
                        "model": getattr(stt, "model", ""),
                    },
                )
                self.speak_response(UNCERTAIN_REPEAT_PROMPT, wait=True)
                self._drain_post_tts_echo()
                continue
            if stt.status in {"network_error", "error"}:
                self._last_error = stt.error or "Speech recognition failed"
                self._emit("voice.error", {"message": self._last_error})
                continue

            if stt.status == "ok":
                self._last_error = None
            transcript = stt.text.strip()
            if not transcript or self._interruption.is_duplicate(transcript):
                continue

            self._last_transcript = transcript
            self._emit(
                "voice.transcript",
                {
                    "text": transcript,
                    "provider": stt.provider,
                    "model": getattr(stt, "model", ""),
                    "escalated": getattr(stt, "escalated", False),
                    "confidence": stt.confidence,
                },
            )

            action = self._interruption.classify_phrase(transcript)
            if action in {"stop", "cancel"}:
                self._voice_mode = "wake_word"
                self._wake_detector.reset()
                self._emit("voice.status", self.status())
                self.speak_response("Okay, standing by.", wait=True)
                self._drain_post_tts_echo()
                continue
            if action == "wait":
                self.speak_response("I'll wait.", wait=True)
                self._drain_post_tts_echo()
                continue

            barge_frames = self._run_command_streamed(
                transcript,
                t_speech_end=t_speech_end,
                t_stt_done=t_stt_done,
            )
            if barge_frames:
                self._pending_barge_frames = barge_frames
                continue
