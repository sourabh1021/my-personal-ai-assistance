"""Neural Silero VAD (ONNX) with DSP fallback and configurable endpoint detection."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import resolve_app_root

logger = logging.getLogger("jarvis.voice.vad")

DEFAULT_VAD_MODEL_PATH = (
    resolve_app_root() / "data" / "models" / "vad" / "silero_vad.onnx"
)


def compute_pcm_rms(pcm_bytes: bytes) -> float:
    """Compute RMS energy (0..32768) from 16-bit mono PCM."""
    if not pcm_bytes:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def compute_zero_crossing_rate(pcm_bytes: bytes) -> float:
    """Compute normalized zero-crossing rate (0.0..1.0) over 16-bit mono PCM."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size < 2:
        return 0.0
    signs = samples >= 0
    crossings = np.count_nonzero(signs[1:] != signs[:-1])
    return float(crossings) / float(samples.size - 1)


@dataclass(slots=True)
class VadConfig:
    """Configurable VAD and speech endpoint detection parameters."""

    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms at 16 kHz
    speech_prob_threshold: float = 0.45
    pre_roll_ms: int = 560
    post_roll_ms: int = 160
    min_speech_ms: int = 160
    short_silence_ms: int = 448
    long_silence_ms: int = 864
    long_speech_switch_ms: int = 1200
    max_utterance_ms: int = 18000

    @property
    def frame_ms(self) -> float:
        return (self.frame_samples / float(max(8000, self.sample_rate))) * 1000.0

    @property
    def pre_roll_frames(self) -> int:
        return max(4, int(round(self.pre_roll_ms / self.frame_ms)))

    @property
    def post_roll_frames(self) -> int:
        return max(2, int(round(self.post_roll_ms / self.frame_ms)))

    @property
    def min_speech_frames(self) -> int:
        return max(2, int(round(self.min_speech_ms / self.frame_ms)))

    @property
    def short_silence_frames(self) -> int:
        return max(8, int(round(self.short_silence_ms / self.frame_ms)))

    @property
    def long_silence_frames(self) -> int:
        return max(self.short_silence_frames + 4, int(round(self.long_silence_ms / self.frame_ms)))

    @property
    def long_speech_switch_frames(self) -> int:
        return max(6, int(round(self.long_speech_switch_ms / self.frame_ms)))

    @property
    def max_utterance_frames(self) -> int:
        return max(100, int(round(self.max_utterance_ms / self.frame_ms)))


class SileroVadDetector:
    """Fast local Silero VAD v5 ONNX inference with automatic DSP energy/ZCR fallback."""

    CONTEXT_SAMPLES = 64

    def __init__(
        self,
        model_path: Path | None = None,
        sample_rate: int = 16000,
        defer_load: bool = False,
    ) -> None:
        self._model_path = model_path or DEFAULT_VAD_MODEL_PATH
        self._sample_rate = sample_rate
        self._session: Any = None
        self._engine = "dsp_fallback"
        self._init_error: str | None = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._sr_arr = np.array(sample_rate, dtype=np.int64)
        self._last_prob = 0.0
        self._loaded = False
        if not defer_load:
            self.ensure_loaded()

    def ensure_loaded(self) -> None:
        """Load the Silero ONNX session once if not already initialized."""
        if self._loaded:
            return
        self._loaded = True
        self._load_model()

    def _load_model(self) -> None:
        if not self._model_path.exists():
            self._init_error = f"Silero VAD model missing at {self._model_path}"
            logger.debug(self._init_error)
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self._model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._engine = "silero_onnx"
            self._init_error = None
            logger.info("Silero VAD ONNX loaded cleanly from %s", self._model_path)
        except Exception as exc:  # noqa: BLE001
            self._session = None
            self._engine = "dsp_fallback"
            self._init_error = str(exc)
            logger.warning("Silero VAD ONNX load failed; using DSP fallback: %s", exc)

    @property
    def engine_name(self) -> str:
        return self._engine

    @property
    def last_prob(self) -> float:
        return self._last_prob

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def reset(self) -> None:
        """Reset recurrent Silero hidden state and context window cleanly between utterances."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._last_prob = 0.0

    def speech_probability(
        self,
        pcm_bytes: bytes,
        *,
        rms: float | None = None,
        speech_threshold: float = 320.0,
        ambient_rms: float = 100.0,
    ) -> float:
        """Estimate probability `[0.0, 1.0]` that a 512-sample 16 kHz frame contains speech."""
        if not pcm_bytes:
            self._last_prob = 0.0
            return 0.0

        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples.size == 0:
            self._last_prob = 0.0
            return 0.0

        if self._session is not None and samples.size == 512:
            norm = (samples.astype(np.float32) / 32768.0).reshape(1, -1)
            inp = np.concatenate([self._context, norm], axis=1)
            try:
                out, new_state = self._session.run(
                    None,
                    {"input": inp, "state": self._state, "sr": self._sr_arr},
                )
                self._state = new_state
                self._context = norm[:, -self.CONTEXT_SAMPLES :]
                prob = float(out[0, 0])
                self._last_prob = max(0.0, min(1.0, prob))
                return self._last_prob
            except Exception as exc:  # noqa: BLE001
                logger.debug("Silero inference error, switching to DSP score: %s", exc)

        # Conservative DSP fallback when ONNX is absent (e.g. stripped unit-test env)
        frame_rms = rms if rms is not None else compute_pcm_rms(pcm_bytes)
        zcr = compute_zero_crossing_rate(pcm_bytes)
        energy_ratio = frame_rms / max(speech_threshold, 60.0)
        amb_ratio = frame_rms / max(ambient_rms, 30.0)
        zcr_ok = 0.015 <= zcr <= 0.42
        if energy_ratio >= 1.45 and amb_ratio >= 2.2:
            prob = 0.85 if zcr_ok else 0.52
        elif energy_ratio >= 1.0:
            prob = 0.65 if zcr_ok else 0.35
        elif energy_ratio >= 0.65 and amb_ratio >= 1.7:
            prob = 0.48 if zcr_ok else 0.20
        else:
            prob = 0.08
        self._last_prob = prob
        return prob


@dataclass(slots=True)
class EndpointFrameResult:
    """Outcome emitted for each 32 ms frame fed into SpeechEndpointDetector."""

    utterance_pcm: bytes | None = None
    vad_start_ts: float | None = None
    vad_end_ts: float | None = None
    discarded_noise: bool = False
    speech_prob: float = 0.0
    is_speech_active: bool = False
    state: str = "idle"
    endpoint_wait_ms: float = 0.0


class SpeechEndpointDetector:
    """Streaming endpoint detector combining neural VAD + adaptive RMS + pre/post-roll."""

    def __init__(
        self,
        vad: SileroVadDetector,
        config: VadConfig | None = None,
        *,
        seed_frames: list[bytes] | None = None,
    ) -> None:
        self._vad = vad
        self._cfg = config or VadConfig()
        self._pre_roll: deque[bytes] = deque(maxlen=self._cfg.pre_roll_frames)
        self._utterance: list[bytes] = list(seed_frames or [])
        self._speaking = bool(self._utterance)
        self._onset_streak = 0
        self._voiced_frames = len(self._utterance)
        self._silent_frames = 0
        self._start_ts = time.monotonic()
        self._last_voiced_ts = self._start_ts
        self._vad_start_ts = self._start_ts - 0.56 if self._speaking else self._start_ts

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def process_frame(
        self,
        frame: bytes,
        *,
        rms: float,
        speech_threshold: float,
        ambient_rms: float,
        now: float | None = None,
    ) -> EndpointFrameResult:
        """Advance endpoint state machine by one 32 ms PCM frame."""
        ts = now if now is not None else time.monotonic()
        prob = self._vad.speech_probability(
            frame,
            rms=rms,
            speech_threshold=speech_threshold,
            ambient_rms=ambient_rms,
        )
        # Hybrid active condition: neural VAD prob OR strong acoustic energy well above floor
        is_energy_voiced = rms >= speech_threshold
        is_strong_energy = rms >= max(speech_threshold * 1.45, ambient_rms * 4.0)
        extreme_energy = rms >= max(speech_threshold * 3.0, ambient_rms * 8.0)
        if self._vad.engine_name == "silero_onnx":
            above_floor = rms >= max(ambient_rms * 1.35, 70.0)
            silero_hit = (prob >= self._cfg.speech_prob_threshold and above_floor) or (
                is_strong_energy and prob >= 0.25
            )
            # Single-frame spikes/thumps fail 3-frame onset streak unless neural Silero agrees
            frame_is_speech = silero_hit or extreme_energy
            frame_continues_speech = (
                (prob >= max(0.28, self._cfg.speech_prob_threshold * 0.65) and above_floor)
                or rms >= max(speech_threshold * 0.48, ambient_rms * 1.65)
            )
        else:
            silero_hit = is_energy_voiced or is_strong_energy
            frame_is_speech = silero_hit
            frame_continues_speech = rms >= max(speech_threshold * 0.45, ambient_rms * 1.65)

        if not self._speaking:
            self._pre_roll.append(frame)
            if frame_is_speech:
                self._onset_streak += 1
                trigger_onset = (
                    (self._onset_streak >= 2 or is_strong_energy)
                    if silero_hit
                    else (self._onset_streak >= 3)
                )
                if trigger_onset:
                    self._speaking = True
                    self._last_voiced_ts = ts
                    self._vad_start_ts = max(
                        self._start_ts - 0.56,
                        ts - (self._cfg.pre_roll_ms / 1000.0),
                    )
                    self._utterance.extend(self._pre_roll)
                    self._silent_frames = 0
                    self._voiced_frames = max(self._onset_streak, 1)
            else:
                self._onset_streak = 0
            return EndpointFrameResult(
                speech_prob=prob,
                is_speech_active=self._speaking,
                state="speech_detected" if self._speaking else "idle",
            )

        self._utterance.append(frame)
        if frame_continues_speech:
            self._silent_frames = 0
            self._last_voiced_ts = ts
            if frame_is_speech or rms >= max(speech_threshold * 0.72, ambient_rms * 1.85):
                self._voiced_frames += 1
        else:
            self._silent_frames += 1

        silence_limit = (
            self._cfg.long_silence_frames
            if self._voiced_frames >= self._cfg.long_speech_switch_frames
            else self._cfg.short_silence_frames
        )
        max_reached = len(self._utterance) >= self._cfg.max_utterance_frames

        if self._silent_frames >= silence_limit or max_reached:
            min_required = (
                2
                if len(self._utterance) <= 22
                else max(3, self._cfg.min_speech_frames // 2)
            )
            if not self._utterance or self._voiced_frames < min_required:
                self._utterance.clear()
                self._pre_roll.clear()
                self._speaking = False
                self._onset_streak = 0
                self._voiced_frames = 0
                self._silent_frames = 0
                self._vad.reset()
                return EndpointFrameResult(
                    discarded_noise=True,
                    speech_prob=prob,
                    is_speech_active=False,
                    state="discarded_noise",
                )

            payload = b"".join(self._utterance)
            v_start = self._vad_start_ts
            v_end = ts
            wait_ms = round(max(0.0, (ts - self._last_voiced_ts) * 1000.0), 1)
            self._utterance.clear()
            self._pre_roll.clear()
            self._speaking = False
            self._onset_streak = 0
            self._voiced_frames = 0
            self._silent_frames = 0
            self._vad.reset()
            return EndpointFrameResult(
                utterance_pcm=payload,
                vad_start_ts=v_start,
                vad_end_ts=v_end,
                speech_prob=prob,
                is_speech_active=False,
                state="utterance_complete",
                endpoint_wait_ms=wait_ms,
            )

        stage = "endpoint_pending" if self._silent_frames >= 2 else "speech_detected"
        return EndpointFrameResult(speech_prob=prob, is_speech_active=True, state=stage)
