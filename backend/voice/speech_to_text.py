"""Speech-to-text, audio device discovery, and ambient noise calibration."""

import io
import json
import logging
import re
import time
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd
import speech_recognition as sr

logger = logging.getLogger("jarvis.voice.stt")


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Microphone input device metadata."""

    index: int
    name: str
    channels: int
    default_samplerate: float
    is_default: bool


@dataclass(frozen=True, slots=True)
class STTResult:
    """Structured speech-to-text transcription outcome."""

    text: str
    status: str  # 'ok' | 'unknown_speech' | 'network_error' | 'error'
    provider: str
    model: str = ""
    confidence: float | None = None
    error: str | None = None
    latency_ms: float | None = None


def list_input_devices() -> list[AudioDeviceInfo]:
    """Query available audio input devices safely without crashing on missing audio."""
    try:
        devices = sd.query_devices()
        try:
            default_in = int(sd.default.device[0])
        except Exception:  # noqa: BLE001
            default_in = None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to query audio devices: %s", exc)
        return []

    seen_names: set[str] = set()
    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        name = str(dev.get("name", f"Microphone {idx}")).strip()
        # Keep unique display names per host API to avoid noisy duplicates
        if name in seen_names and idx != default_in:
            continue
        seen_names.add(name)
        results.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                channels=max_in,
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                is_default=(idx == default_in),
            )
        )
    return results


def list_output_devices() -> list[AudioDeviceInfo]:
    """Query available Windows audio output devices safely without crashing on missing audio."""
    try:
        devices = sd.query_devices()
        try:
            default_out = int(sd.default.device[1])
        except Exception:  # noqa: BLE001
            default_out = None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to query output devices: %s", exc)
        return []

    seen_names: set[str] = set()
    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_out = int(dev.get("max_output_channels", 0))
        if max_out <= 0:
            continue
        name = str(dev.get("name", f"Speaker {idx}")).strip()
        if name in seen_names and idx != default_out:
            continue
        seen_names.add(name)
        results.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                channels=max_out,
                default_samplerate=float(dev.get("default_samplerate", 44100.0)),
                is_default=(idx == default_out),
            )
        )
    return results


def compute_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS energy (0.0..32768.0) from 16-bit mono PCM."""
    if not pcm_bytes:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def sinc_resample_mono(
    samples: np.ndarray,
    sr_in: int,
    sr_out: int,
    half_taps: int = 16,
) -> np.ndarray:
    """Anti-aliased Kaiser-windowed sinc resampler (continuous phase, ~58 dB SNR)."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0 or sr_in == sr_out:
        return arr.astype(np.float32)

    ratio = float(sr_out) / float(sr_in)
    fc = 0.45 * min(1.0, ratio)
    out_len = max(1, int(round(arr.size * ratio)))
    pos = np.arange(out_len, dtype=np.float64) / ratio
    idx = np.floor(pos).astype(np.int64)
    frac = pos - idx

    offs = np.arange(-half_taps, half_taps + 1, dtype=np.int64)
    d = offs[None, :] - frac[:, None]
    alpha = d / (half_taps + 0.5)
    inside = np.abs(alpha) <= 1.0
    kaiser_denom = float(np.i0(6.0))
    w_win = np.where(
        inside,
        np.i0(6.0 * np.sqrt(np.maximum(0.0, 1.0 - alpha * alpha))) / kaiser_denom,
        0.0,
    )
    kern = np.sinc(2.0 * fc * d) * w_win
    row_sum = np.sum(kern, axis=1, keepdims=True)
    kern = np.divide(kern, np.where(row_sum != 0.0, row_sum, 1.0))

    gather_idx = np.clip(idx[:, None] + offs[None, :], 0, arr.size - 1)
    return np.sum(arr[gather_idx] * kern, axis=1).astype(np.float32)


def highpass_80hz(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Remove DC offset and <80 Hz desk/fan rumble without attenuating speech."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if samples.size < 4:
        return pcm_bytes
    # 1st-order RC high-pass: R*C = 1 / (2*pi*80)
    rc = 1.0 / (2.0 * np.pi * 80.0)
    dt = 1.0 / float(max(8000, sample_rate))
    alpha = rc / (rc + dt)
    out = np.empty_like(samples)
    out[0] = 0.0
    # Vectorized via IIR difference equation: diff = alpha * (x[n] - x[n-1])
    diff = np.empty_like(samples)
    diff[0] = 0.0
    diff[1:] = samples[1:] - samples[:-1]
    prev = 0.0
    for i in range(1, samples.size):
        prev = alpha * (prev + diff[i])
        out[i] = prev
    return np.clip(out, -32767.0, 32767.0).astype(np.int16).tobytes()


def calibrate_threshold(
    ambient_frames: list[bytes], sensitivity: float = 0.5
) -> tuple[float, float]:
    """Compute `(ambient_rms, speech_threshold)` from calibration frames."""
    rms_values = [compute_rms(f) for f in ambient_frames if f]
    if not rms_values:
        return 120.0, 380.0
    ambient = float(np.median(rms_values))
    clamped_sens = max(0.1, min(1.0, sensitivity))
    # Higher sensitivity => lower multiplier above noise floor
    multiplier = 3.6 - (clamped_sens * 1.6)
    threshold = max(ambient * multiplier, ambient + 60.0, 95.0)
    return ambient, float(threshold)


class SpeechToTextEngine:
    """Low-latency STT supporting warm Groq Whisper, Google SpeechRecognition, and offline Vosk."""

    def __init__(
        self,
        *,
        vosk_model: Any = None,
        language: str = "en-US",
        groq_api_key: str = "",
    ) -> None:
        self._recognizer = sr.Recognizer()
        self._vosk_model = vosk_model
        self._language = language
        self._groq_client: Any = None
        if groq_api_key.strip():
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=groq_api_key.strip(), timeout=8.0)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Optional Groq Whisper client init skipped: %s", exc)

    def warm_async(self) -> None:
        """Warm TLS keep-alive session to Groq API in background so Turn 1 STT is instant."""
        client = self._groq_client
        if client is None:
            return
        import threading

        def _ping() -> None:
            try:
                client.models.list()
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_ping, name="jarvis-stt-warm", daemon=True).start()

    def set_vosk_model(self, model: Any) -> None:
        """Attach optional local Vosk model for offline fallback."""
        self._vosk_model = model

    @staticmethod
    def _normalize_pcm(pcm_bytes: bytes) -> bytes:
        """Apply conservative gain (max 3.5x) on quiet speech without clipping or noise boost."""
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples.size == 0:
            return pcm_bytes
        peak = int(np.max(np.abs(samples)))
        if peak < 160 or peak >= 7500:
            return pcm_bytes
        gain = min(3.5, 11000.0 / float(peak))
        scaled = np.clip(samples.astype(np.float32) * gain, -32767.0, 32767.0).astype(np.int16)
        return scaled.tobytes()

    @staticmethod
    def _is_plausible_english_transcript(text: str) -> bool:
        """Reject cross-script Whisper noise and foreign-script glitches when expecting English."""
        stripped = text.strip()
        if not stripped:
            return False
        letters = [ch for ch in stripped if ch.isalpha()]
        if not letters:
            return False
        ascii_letters = sum(1 for ch in letters if ("a" <= ch.lower() <= "z"))
        if (ascii_letters / len(letters)) < 0.75:
            return False
        words = stripped.split()
        # Reject short <=3-word foreign-diacritic noise hallucinations ("Léan eso", "Pósmusik")
        has_non_ascii_letter = any(not ("a" <= ch.lower() <= "z") for ch in letters)
        if has_non_ascii_letter and len(words) <= 3:
            return False
        norm = re.sub(r"[^a-z\s]", "", stripped.lower()).strip()
        if norm in {
            "jarvis sourabh saiyaara youtube notepad",
            "jarvis sourabh saiyaara youtube notepad pause music",
            "thank you for watching",
            "so",
            "well",
            "hmm",
            "um",
            "uh",
        }:
            return False
        return True

    @staticmethod
    def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()

    def _transcribe_groq_whisper(self, pcm_bytes: bytes, sample_rate: int) -> str | None:
        if self._groq_client is None:
            return None
        try:
            wav_bytes = self._pcm_to_wav_bytes(pcm_bytes, sample_rate)
            lang = self._language.split("-", 1)[0].lower() or "en"
            resp = self._groq_client.audio.transcriptions.create(
                file=("speech.wav", wav_bytes),
                model="whisper-large-v3-turbo",
                response_format="json",
                language=lang,
                prompt="JARVIS, Sourabh, Saiyaara, YouTube, Notepad.",
                temperature=0.0,
            )
            text = str(getattr(resp, "text", "") or "").strip()
            if lang == "en" and text and not self._is_plausible_english_transcript(text):
                logger.debug("Filtered non-English/hallucinated Whisper output")
                return None
            return text
        except Exception as exc:  # noqa: BLE001
            logger.debug("Groq Whisper STT failed, falling back to SpeechRecognition: %s", exc)
            return None

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> STTResult:
        """Transcribe 16-bit mono PCM bytes using fast Groq Whisper or SpeechRecognition."""
        if not pcm_bytes:
            return STTResult(text="", status="unknown_speech", provider="speech_recognition")

        t0 = time.perf_counter()
        filtered_pcm = highpass_80hz(pcm_bytes, sample_rate)
        norm_pcm = self._normalize_pcm(filtered_pcm)

        whisper_text = self._transcribe_groq_whisper(norm_pcm, sample_rate)
        if whisper_text:
            return STTResult(
                text=whisper_text,
                status="ok",
                provider="groq_whisper_turbo",
                model="whisper-large-v3-turbo",
                confidence=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        audio = sr.AudioData(norm_pcm, sample_rate, 2)
        try:
            raw_res = self._recognizer.recognize_google(
                audio, language=self._language, show_all=True
            )
            if isinstance(raw_res, dict) and raw_res.get("alternative"):
                best = raw_res["alternative"][0]
                transcript = str(best.get("transcript", "")).strip()
                conf = best.get("confidence")
                if transcript:
                    return STTResult(
                        text=transcript,
                        status="ok",
                        provider="google_speech_recognition",
                        model="google-web-speech",
                        confidence=float(conf) if conf is not None else None,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
            offline_text = self._transcribe_vosk_fallback(norm_pcm, sample_rate)
            if offline_text:
                return STTResult(
                    text=offline_text,
                    status="ok",
                    provider="vosk_offline_fallback",
                    model="vosk-small-en-us",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )
            return STTResult(
                text="",
                status="unknown_speech",
                provider="google_speech_recognition",
                model="google-web-speech",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except sr.UnknownValueError:
            offline_text = self._transcribe_vosk_fallback(norm_pcm, sample_rate)
            if offline_text:
                return STTResult(
                    text=offline_text,
                    status="ok",
                    provider="vosk_offline_fallback",
                    model="vosk-small-en-us",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )
            return STTResult(
                text="",
                status="unknown_speech",
                provider="google_speech_recognition",
                model="google-web-speech",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except sr.RequestError as exc:
            offline_text = self._transcribe_vosk_fallback(norm_pcm, sample_rate)
            if offline_text:
                return STTResult(
                    text=offline_text,
                    status="ok",
                    provider="vosk_offline_fallback",
                    model="vosk-small-en-us",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )
            return STTResult(
                text="",
                status="network_error",
                provider="google_speech_recognition",
                model="google-web-speech",
                error=f"SpeechRecognition network failure: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Unexpected STT error: %s", exc)
            return STTResult(
                text="",
                status="error",
                provider="speech_recognition",
                error=str(exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

    def _transcribe_vosk_fallback(self, pcm_bytes: bytes, sample_rate: int) -> str:
        if self._vosk_model is None:
            return ""
        try:
            from vosk import KaldiRecognizer

            rec = KaldiRecognizer(self._vosk_model, sample_rate)
            rec.AcceptWaveform(pcm_bytes)
            payload = json.loads(rec.FinalResult())
            return str(payload.get("text", "")).strip()
        except Exception:  # noqa: BLE001
            return ""
