"""Speech-to-text, audio device discovery, and ambient noise calibration."""

import io
import json
import logging
import time
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd
import speech_recognition as sr

from ai_engine.language_manager import analyze_utterance_language
from voice.transcript_gate import TranscriptQualityGate, is_plausible_english_transcript
from voice.vocabulary import VoiceVocabulary

logger = logging.getLogger("jarvis.voice.stt")


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Microphone input device metadata."""

    index: int
    name: str
    channels: int
    default_samplerate: float
    is_default: bool
    host_api: str = ""
    low_latency_ms: float | None = None


_HOST_API_PRIORITY: dict[str, int] = {
    "Windows WASAPI": 0,
    "Windows DirectSound": 1,
    "MME": 2,
    "Windows WDM-KS": 3,
}


@dataclass(frozen=True, slots=True)
class STTResult:
    """Structured speech-to-text transcription outcome."""

    text: str
    status: str  # 'ok' | 'uncertain_speech' | 'unknown_speech' | 'network_error' | 'error'
    provider: str
    model: str = ""
    confidence: float | None = None
    error: str | None = None
    latency_ms: float | None = None
    raw_text: str = ""
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    escalated: bool = False
    gate_reason: str | None = None
    uncertain: bool = False
    detected_language: str | None = None
    language_confidence: float | None = None
    is_code_switched: bool = False
    transcription_provider: str = ""
    error_category: str = ""
    transcript_candidates: tuple[str, ...] = ()
    audio_quality_ok: bool = True


def list_input_devices() -> list[AudioDeviceInfo]:
    """Query available audio input devices, surfacing low-latency WASAPI SST endpoints."""
    try:
        devices = sd.query_devices()
        try:
            hostapis = sd.query_hostapis()
        except Exception:  # noqa: BLE001
            hostapis = []
        try:
            default_in = int(sd.default.device[0])
        except Exception:  # noqa: BLE001
            default_in = None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to query audio devices: %s", exc)
        return []

    seen_keys: set[tuple[str, str]] = set()
    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        name = str(dev.get("name", f"Microphone {idx}")).strip()
        host_idx = dev.get("hostapi")
        host_name = ""
        if isinstance(hostapis, (list, tuple)) and isinstance(host_idx, int):
            if 0 <= host_idx < len(hostapis):
                host_name = str(hostapis[host_idx].get("name", "")).strip()
        key = (name, host_name)
        if key in seen_keys and idx != default_in:
            continue
        seen_keys.add(key)
        raw_lat = dev.get("default_low_input_latency")
        lat_ms = round(float(raw_lat) * 1000.0, 1) if isinstance(raw_lat, (int, float)) else None
        results.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                channels=max_in,
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                is_default=(idx == default_in),
                host_api=host_name,
                low_latency_ms=lat_ms,
            )
        )
    results.sort(
        key=lambda d: (
            1 if ("stereo mix" in d.name.lower() or "pc speaker" in d.name.lower()) else 0,
            _HOST_API_PRIORITY.get(d.host_api, 4),
            0 if d.is_default else 1,
            d.index,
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
    """Remove DC offset and <80 Hz rumble via vectorized FFT filter without speech loss."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    if samples.size < 4:
        return pcm_bytes
    centered = samples - float(np.mean(samples))
    sr = float(max(8000, sample_rate))
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sr)
    ratio_sq = (freqs / 80.0) ** 2
    gain = np.where(freqs > 0.0, ratio_sq / (1.0 + ratio_sq), 0.0)
    filtered = np.fft.irfft(np.fft.rfft(centered) * gain, n=centered.size)
    return np.clip(filtered, -32767.0, 32767.0).astype(np.int16).tobytes()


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
    """Hybrid ASR supporting Groq Whisper v3/turbo, TranscriptQualityGate, Google & Vosk."""

    def __init__(
        self,
        *,
        vosk_model: Any = None,
        language: str = "auto",
        groq_api_key: str = "",
        primary_model: str = "whisper-large-v3",
        secondary_model: str = "whisper-large-v3-turbo",
        quality_gate: TranscriptQualityGate | None = None,
        vocabulary: VoiceVocabulary | None = None,
    ) -> None:
        self._recognizer = sr.Recognizer()
        self._vosk_model = vosk_model
        self._language = language.strip() or "auto"
        self._primary_model = primary_model.strip() or "whisper-large-v3"
        self._secondary_model = secondary_model.strip() or "whisper-large-v3-turbo"
        self._quality_gate = quality_gate or TranscriptQualityGate()
        self._vocabulary = vocabulary or VoiceVocabulary()
        self._last_api_error_category: str = ""
        self._groq_client: Any = None
        if groq_api_key.strip():
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=groq_api_key.strip(), timeout=12.0)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Optional Groq Whisper client init skipped: %s", exc)

    def configure_api_key(self, groq_api_key: str) -> None:
        """Update the Groq Whisper API key at runtime."""
        cleaned = groq_api_key.strip()
        if not cleaned:
            self._groq_client = None
            return
        try:
            from groq import Groq

            self._groq_client = Groq(api_key=cleaned, timeout=12.0)
            self._last_api_error_category = ""
        except Exception as exc:  # noqa: BLE001
            logger.debug("Optional Groq Whisper client re-init skipped: %s", exc)

    @property
    def primary_model(self) -> str:
        return self._primary_model

    @property
    def secondary_model(self) -> str:
        return self._secondary_model

    @property
    def quality_gate(self) -> TranscriptQualityGate:
        return self._quality_gate

    @property
    def vocabulary(self) -> VoiceVocabulary:
        return self._vocabulary

    def set_custom_vocabulary(self, terms: list[str]) -> list[str]:
        """Update contextual Indian-English & project vocabulary hints safely."""
        return self._vocabulary.set_custom_terms(terms)

    @property
    def language_mode(self) -> str:
        return self._language

    def set_language_mode(self, mode: str) -> str:
        cleaned = mode.strip().lower()
        if cleaned in {"auto", "en", "hi", "hinglish"} or cleaned.startswith(("en-", "hi-")):
            self._language = cleaned
        return self._language

    def _whisper_language_param(self) -> tuple[str | None, str]:
        """Return `(whisper_api_language_or_none, gate_language_mode)` without forcing when auto."""
        raw = self._language.strip().lower()
        if raw in {"", "auto", "hinglish"}:
            return None, "auto"
        if raw.startswith("hi"):
            return "hi", "hi"
        if raw.startswith("en"):
            return "en", "en"
        return None, "auto"

    def record_spoken_tts(self, text: str) -> None:
        """Inform TranscriptQualityGate about spoken TTS to reject speaker echo bleed."""
        self._quality_gate.record_spoken_tts(text)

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
        """Apply percentile-safe conservative gain without clipping or boosting silence."""
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples.size == 0:
            return pcm_bytes
        abs_samples = np.abs(samples).astype(np.float32)
        p995 = float(np.percentile(abs_samples, 99.5))
        rms = float(np.sqrt(np.mean(abs_samples * abs_samples)))
        if p995 < 160.0 or (rms >= 2600.0 and p995 >= 7500.0):
            return pcm_bytes
        if p995 >= 14500.0:
            return pcm_bytes
        gain = min(3.5, 11000.0 / max(p995, 1.0))
        scaled = samples.astype(np.float32) * gain
        # Soft-limit extreme isolated plosive peaks while keeping speech linear
        over = np.abs(scaled) > 30000.0
        if np.any(over):
            scaled[over] = np.sign(scaled[over]) * (
                30000.0 + 2700.0 * np.tanh((np.abs(scaled[over]) - 30000.0) / 4000.0)
            )
        return np.clip(scaled, -32767.0, 32767.0).astype(np.int16).tobytes()

    @staticmethod
    def _is_plausible_english_transcript(text: str) -> bool:
        """Reject cross-script Whisper noise and foreign-script glitches when expecting English."""
        return is_plausible_english_transcript(text)

    @staticmethod
    def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()

    @staticmethod
    def _extract_telemetry(resp: Any) -> tuple[float | None, float | None, float | None]:
        segs = getattr(resp, "segments", None)
        if not isinstance(segs, list) or not segs:
            return None, None, None
        lps = [float(s["avg_logprob"]) for s in segs if isinstance(s, dict) and "avg_logprob" in s]
        nsps = [
            float(s["no_speech_prob"])
            for s in segs
            if isinstance(s, dict) and "no_speech_prob" in s
        ]
        crs = [
            float(s["compression_ratio"])
            for s in segs
            if isinstance(s, dict) and "compression_ratio" in s
        ]
        avg_lp = round(sum(lps) / len(lps), 3) if lps else None
        max_nsp = round(max(nsps), 3) if nsps else None
        max_cr = round(max(crs), 3) if crs else None
        return avg_lp, max_nsp, max_cr

    @staticmethod
    def _extract_language_telemetry(resp: Any) -> tuple[str | None, float | None]:
        raw_lang = getattr(resp, "language", None)
        lang_str = str(raw_lang).strip() if raw_lang else None
        raw_prob = getattr(resp, "language_probability", None)
        if raw_prob is None:
            raw_prob = getattr(resp, "language_confidence", None)
        lang_conf: float | None = None
        if isinstance(raw_prob, (int, float)) and 0.0 <= float(raw_prob) <= 1.0:
            lang_conf = round(float(raw_prob), 4)
        return lang_str, lang_conf

    @staticmethod
    def _classify_whisper_error(exc: Exception) -> tuple[str, bool]:
        """Classify Whisper exception into `(error_category, retryable)` cleanly."""
        msg = str(exc).lower()
        name = type(exc).__name__.lower()
        if "timeout" in name or "timed out" in msg:
            return "timeout", True
        if "429" in msg or "rate_limit" in msg or "ratelimit" in name:
            return "rate_limited", False
        if "connection" in name or "network" in msg or "connect" in msg:
            return "network", True
        return "error", False

    def _call_groq_whisper(
        self, wav_bytes: bytes, model: str, lang: str | None
    ) -> tuple[
        str | None, float | None, float | None, float | None, str | None, float | None, bool
    ]:
        """Return `(text, avg_logprob, no_speech_prob, comp_ratio, det_lang, lang_conf, api_ok)`."""
        text, lp, nsp, cr, dl, lc, ok, _ = self._call_groq_whisper_with_err(wav_bytes, model, lang)
        return text, lp, nsp, cr, dl, lc, ok

    def _call_groq_whisper_with_err(
        self, wav_bytes: bytes, model: str, lang: str | None
    ) -> tuple[
        str | None, float | None, float | None, float | None, str | None, float | None, bool, str
    ]:
        """Bounded 1-retry Whisper API invocation returning explicit error_category."""
        if self._groq_client is None:
            return None, None, None, None, None, None, False, "error"
        gate_mode = lang or "auto"
        prompt_text = self._vocabulary.build_whisper_prompt(language_mode=gate_mode)
        create_kwargs: dict[str, Any] = {
            "file": ("speech.wav", wav_bytes),
            "model": model,
            "response_format": "verbose_json",
            "prompt": prompt_text,
            "temperature": 0.0,
        }
        if lang is not None:
            create_kwargs["language"] = lang

        last_err_cat = "error"
        for attempt in range(2):
            try:
                resp = self._groq_client.audio.transcriptions.create(**create_kwargs)
                text = str(getattr(resp, "text", "") or "").strip()
                avg_lp, max_nsp, max_cr = self._extract_telemetry(resp)
                det_lang, lang_conf = self._extract_language_telemetry(resp)
                return text, avg_lp, max_nsp, max_cr, det_lang, lang_conf, True, ""
            except Exception as exc:  # noqa: BLE001
                err_cat, retryable = self._classify_whisper_error(exc)
                last_err_cat = err_cat
                logger.debug(
                    "Groq Whisper (%s) attempt=%d %s: %s", model, attempt + 1, err_cat, exc
                )
                if retryable and attempt == 0:
                    time.sleep(0.15)
                    continue
                break
        return None, None, None, None, None, None, False, last_err_cat

    @staticmethod
    def _provider_label_for_model(model: str) -> str:
        return "groq_whisper_turbo" if "turbo" in model.lower() else "groq_whisper_v3"

    def _transcribe_groq_hybrid(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        *,
        audio_duration_ms: float,
        audio_rms: float,
    ) -> STTResult | None:
        if self._groq_client is None:
            return None

        wav_bytes = self._pcm_to_wav_bytes(pcm_bytes, sample_rate)
        whisper_lang, gate_lang = self._whisper_language_param()
        t0 = time.perf_counter()

        text1, lp1, nsp1, cr1, dlang1, lconf1, api1_ok, err1_cat = self._call_groq_whisper_with_err(
            wav_bytes, self._primary_model, whisper_lang
        )
        if not api1_ok and self._secondary_model == self._primary_model:
            return None

        best_model = self._primary_model
        best_text = text1 or ""
        best_lp, best_nsp, best_cr = lp1, nsp1, cr1
        best_dlang, best_lconf = dlang1, lconf1
        escalated = False
        last_err_cat = err1_cat
        ambiguous_candidates: tuple[str, ...] = ()

        decision1 = (
            self._quality_gate.evaluate(
                best_text,
                audio_duration_ms=audio_duration_ms,
                audio_rms=audio_rms,
                avg_logprob=lp1,
                no_speech_prob=nsp1,
                compression_ratio=cr1,
                language=gate_lang,
            )
            if api1_ok
            else None
        )

        word_count1 = len(best_text.split())
        needs_escalation = (
            (not api1_ok)
            or (decision1 is not None and (not decision1.accepted or decision1.uncertain))
            or (lp1 is not None and lp1 < -0.68 and word_count1 >= 2)
            or (nsp1 is not None and nsp1 > 0.58)
        )

        if (
            needs_escalation
            and self._secondary_model
            and self._secondary_model != self._primary_model
        ):
            escalated = True
            text2, lp2, nsp2, cr2, dlang2, lconf2, api2_ok, err2_cat = (
                self._call_groq_whisper_with_err(wav_bytes, self._secondary_model, whisper_lang)
            )
            if err2_cat:
                last_err_cat = err2_cat
            if api2_ok and text2:
                decision2 = self._quality_gate.evaluate(
                    text2,
                    audio_duration_ms=audio_duration_ms,
                    audio_rms=audio_rms,
                    avg_logprob=lp2,
                    no_speech_prob=nsp2,
                    compression_ratio=cr2,
                    language=gate_lang,
                )
                # Preserve genuine candidate disagreement instead of hiding ambiguity
                norm1 = (text1 or "").strip().lower()
                norm2 = text2.strip().lower()
                if (
                    decision1 is not None
                    and decision1.accepted
                    and decision2.accepted
                    and norm1
                    and norm2
                    and norm1 != norm2
                ):
                    w1 = set(norm1.split())
                    w2 = set(norm2.split())
                    overlap = len(w1 & w2) / float(max(1, len(w1 | w2)))
                    if overlap < 0.55 and (best_lp is not None and best_lp < -0.55):
                        ambiguous_candidates = (text1 or "", text2)

                take_second = False
                if decision1 is None or not decision1.accepted:
                    take_second = decision2.accepted or not best_text
                elif (
                    decision2.accepted and lp1 is not None and lp2 is not None and lp2 > lp1 + 0.08
                ):
                    take_second = True
                if take_second:
                    best_model = self._secondary_model
                    best_text = text2
                    best_lp, best_nsp, best_cr = lp2, nsp2, cr2
                    best_dlang, best_lconf = dlang2, lconf2
                    decision1 = decision2
            elif not api1_ok:
                self._last_api_error_category = last_err_cat
                return None
        elif not api1_ok:
            self._last_api_error_category = last_err_cat
            return None

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if decision1 is None:
            decision1 = self._quality_gate.evaluate(
                best_text,
                audio_duration_ms=audio_duration_ms,
                audio_rms=audio_rms,
                avg_logprob=best_lp,
                no_speech_prob=best_nsp,
                compression_ratio=best_cr,
                language=gate_lang,
            )

        provider = self._provider_label_for_model(best_model)
        if decision1.accepted:
            conf = (
                round(max(0.0, min(1.0, 1.0 + (best_lp / 2.0))), 3) if best_lp is not None else None
            )
            lang_info = analyze_utterance_language(
                decision1.cleaned_text,
                stt_detected_language=best_dlang,
                stt_confidence=best_lconf,
            )
            return STTResult(
                text=decision1.cleaned_text,
                raw_text=decision1.raw_text,
                status="ok",
                provider=provider,
                model=best_model,
                confidence=conf,
                latency_ms=latency_ms,
                avg_logprob=best_lp,
                no_speech_prob=best_nsp,
                compression_ratio=best_cr,
                escalated=escalated,
                gate_reason="ok",
                uncertain=bool(decision1.uncertain or ambiguous_candidates),
                detected_language=lang_info.detected_language,
                language_confidence=best_lconf,
                is_code_switched=lang_info.is_code_switched,
                transcription_provider=provider,
                error_category="",
                transcript_candidates=ambiguous_candidates,
            )

        return STTResult(
            text="",
            raw_text=best_text,
            status="uncertain_speech" if decision1.uncertain else "unknown_speech",
            provider=provider,
            model=best_model,
            latency_ms=latency_ms,
            avg_logprob=best_lp,
            no_speech_prob=best_nsp,
            compression_ratio=best_cr,
            escalated=escalated,
            gate_reason=decision1.reason,
            uncertain=decision1.uncertain,
            detected_language=best_dlang,
            language_confidence=best_lconf,
            transcription_provider=provider,
            error_category="rejected",
        )

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> STTResult:
        """Preprocess 16-bit mono PCM and run Hybrid Groq Whisper, Google, or Vosk STT."""
        if not pcm_bytes:
            return STTResult(
                text="",
                status="unknown_speech",
                provider="speech_recognition",
                audio_quality_ok=False,
                error_category="low_quality_audio",
            )

        t0 = time.perf_counter()
        self._last_api_error_category = ""
        n_samples = len(pcm_bytes) / 2.0
        audio_duration_ms = round((n_samples / float(max(8000, sample_rate))) * 1000.0, 1)
        raw_arr = np.frombuffer(pcm_bytes, dtype=np.int16)
        clip_frac = float(np.mean(np.abs(raw_arr) >= 32700)) if raw_arr.size else 0.0
        audio_quality_ok = clip_frac <= 0.05
        filtered_pcm = highpass_80hz(pcm_bytes, sample_rate)
        norm_pcm = self._normalize_pcm(filtered_pcm)
        proc_rms = compute_rms(norm_pcm)

        hybrid = self._transcribe_groq_hybrid(
            norm_pcm,
            sample_rate,
            audio_duration_ms=audio_duration_ms,
            audio_rms=proc_rms,
        )
        if hybrid is not None:
            if not audio_quality_ok and hybrid.audio_quality_ok:
                return STTResult(
                    **{
                        **hybrid.__dict__,
                        "audio_quality_ok": False,
                    }
                )
            return hybrid

        audio = sr.AudioData(norm_pcm, sample_rate, 2)
        google_lang = (
            "hi-IN"
            if self._language.lower().startswith("hi")
            else ("en-IN" if self._language.lower() in {"auto", "hinglish"} else self._language)
        )
        try:
            raw_res = self._recognizer.recognize_google(audio, language=google_lang, show_all=True)
            if isinstance(raw_res, dict) and raw_res.get("alternative"):
                best = raw_res["alternative"][0]
                transcript = str(best.get("transcript", "")).strip()
                conf = best.get("confidence")
                if transcript:
                    lang_info = analyze_utterance_language(transcript)
                    return STTResult(
                        text=transcript,
                        raw_text=transcript,
                        status="ok",
                        provider="google_speech_recognition",
                        model="google-web-speech",
                        confidence=float(conf) if conf is not None else None,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        detected_language=lang_info.detected_language,
                        language_confidence=None,
                        is_code_switched=lang_info.is_code_switched,
                        transcription_provider="google_speech_recognition",
                    )
            offline_text = self._transcribe_vosk_fallback(norm_pcm, sample_rate)
            if offline_text:
                lang_info = analyze_utterance_language(offline_text)
                return STTResult(
                    text=offline_text,
                    raw_text=offline_text,
                    status="ok",
                    provider="vosk_offline_fallback",
                    model="vosk-small-en-us",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    detected_language=lang_info.detected_language,
                    language_confidence=None,
                    is_code_switched=lang_info.is_code_switched,
                    transcription_provider="vosk_offline_fallback",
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
                error_category=self._last_api_error_category or "network",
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
