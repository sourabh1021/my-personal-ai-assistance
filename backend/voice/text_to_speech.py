"""Interruptible Windows TTS engine with streaming synthesis and acoustic viseme sync."""

import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from voice.tts_providers import (
    EdgeHindiTtsProvider,
    F5TtsProvider,
    ProviderStatusSnapshot,
    SapiPcmProvider,
    SynthesisResult,
    TtsProviderManager,
)
from voice.visemes import VisemeFrame, align_visemes_to_pcm, word_to_visemes

logger = logging.getLogger("jarvis.voice.tts")

SAFT_16KHZ_16BIT_MONO = 18
FRAME_MS = 32
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = int(SAMPLE_RATE * FRAME_MS / 1000)  # 512 samples
AUDIO_OUTPUT_LATENCY_MS = 65  # Nominal Windows WASAPI/DirectSound output buffer lead


def clean_text_for_speech(text: str) -> str:
    """Remove markdown/URLs/noise while preserving complete explanations for natural UTF-8 TTS."""
    cleaned = text
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    # Shorten local file paths so raw directory trees are not read aloud
    cleaned = re.sub(r"\b[A-Za-z]:\\(?:[^\s,;\"']+\\)+([^\s,;\"']+)", r"\1", cleaned)
    cleaned = re.sub(r"/(?:Users|home|tmp|var|etc)/(?:[^\s,;\"']+/)*([^\s,;\"']+)", r"\1", cleaned)
    cleaned = re.sub(r"```[\s\S]*?```", " code example shown on screen ", cleaned)
    # Keep numbered lists ("1. Step" -> "1: Step") intact instead of splitting at "1."
    cleaned = re.sub(r"(^|\s)(\d+)\.\s+", r"\1\2: ", cleaned)
    cleaned = re.sub(r"^\s*[-+•*]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[`*_~#>|]", "", cleaned)
    # Normalize typographic punctuation so F5-TTS pronounces quotes/dashes cleanly
    cleaned = (
        cleaned.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", ", ")
        .replace("\u2014", ", ")
        .replace("\u2026", "...")
        .replace("\u00a0", " ")
    )
    # Strip emojis & UTF-16 surrogates BEFORE UTF-8 roundtrip so F5-TTS never raises UnicodeError
    cleaned = re.sub(r"[\U00010000-\U0010FFFF\uD800-\uDFFF]", "", cleaned)
    cleaned = cleaned.encode("utf-8", errors="ignore").decode("utf-8")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_into_speech_chunks(text: str) -> list[str]:
    """Split text into natural sentence chunks including Hindi purna viram (।)."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?।])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


def coalesce_speech_chunks(
    chunks: list[str],
    *,
    min_chunk_chars: int = 16,
    max_first_chunk_chars: int = 56,
    max_chunk_chars: int = 155,
) -> list[str]:
    """Merge tiny fragments (<16 chars) while keeping Chunk 0 short for low latency."""
    if len(chunks) <= 1:
        return list(chunks)
    grouped: list[str] = []
    buf = ""
    for part in chunks:
        if not buf:
            buf = part
            continue
        is_first = len(grouped) == 0
        limit = max_first_chunk_chars if is_first else max_chunk_chars
        combined = f"{buf} {part}"
        if (len(buf) < min_chunk_chars or len(part) < 16) and len(combined) <= limit:
            buf = combined
        else:
            grouped.append(buf)
            buf = part
    if buf:
        if grouped and len(buf) < 16 and len(f"{grouped[-1]} {buf}") <= max_chunk_chars:
            grouped[-1] = f"{grouped[-1]} {buf}"
        else:
            grouped.append(buf)
    return grouped


@dataclass(slots=True)
class _PreparedChunk:
    text: str
    result: SynthesisResult
    visemes: list[VisemeFrame]
    synth_ms: float


@dataclass(slots=True)
class _SpeechJob:
    speech_id: str
    kind: str  # "response" | "startup_greeting" | "system"
    text: str
    done_event: threading.Event
    cancel_event: threading.Event
    sentence_queue: queue.Queue[str | None] | None = None
    allow_loading_wait: bool = True
    interrupted: bool = False
    error: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)


class SpeechStreamHandle:
    """Thread-safe feeder allowing streaming LLM tokens to push sentences straight into TTS."""

    def __init__(
        self,
        engine: "TextToSpeechEngine",
        job: _SpeechJob,
        *,
        on_queued_first: Callable[[], None] | None = None,
    ) -> None:
        self._engine = engine
        self._job = job
        self._pending_buf = ""
        self._closed = False
        self._started = False
        self._lock = threading.Lock()
        self._on_queued_first = on_queued_first

    @property
    def speech_id(self) -> str:
        return self._job.speech_id

    @property
    def timings(self) -> dict[str, Any]:
        return self._job.timings

    def push_sentence(self, text: str) -> None:
        """Queue a complete cleaned sentence for synthesis immediately."""
        cleaned = clean_text_for_speech(text)
        if not cleaned or self._closed or self._job.cancel_event.is_set():
            return
        with self._lock:
            if not self._pending_buf:
                self._pending_buf = cleaned
            elif len(self._pending_buf) < 16:
                self._pending_buf = f"{self._pending_buf} {cleaned}"
            else:
                self._emit_chunk_locked(self._pending_buf)
                self._pending_buf = cleaned

            # Avoid delaying tiny initial greetings/acks; emit as soon as >=16 chars exist
            if len(self._pending_buf) >= 16:
                self._emit_chunk_locked(self._pending_buf)
                self._pending_buf = ""

    def _emit_chunk_locked(self, chunk: str) -> None:
        assert self._job.sentence_queue is not None
        self._job.text = f"{self._job.text} {chunk}".strip() if self._job.text else chunk
        self._job.sentence_queue.put(chunk)
        if not self._started:
            self._started = True
            if self._on_queued_first:
                self._on_queued_first()

    def finish(self) -> None:
        """Flush any trailing fragment and mark end of streamed response."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._pending_buf and not self._job.cancel_event.is_set():
                self._emit_chunk_locked(self._pending_buf)
                self._pending_buf = ""
            if self._job.sentence_queue is not None:
                self._job.sentence_queue.put(None)

    def wait(self, timeout: float = 300.0) -> bool:
        finished = self._job.done_event.wait(timeout=timeout)
        return finished and not self._job.interrupted and self._job.error is None


class TextToSpeechEngine:
    """Single-worker-thread TTS playback engine with F5-TTS primary and SAPI5/pyttsx3 fallback."""

    def __init__(
        self,
        *,
        rate: int = 145,
        volume: float = 1.0,
        voice_id: str = "",
        preferred_provider: str = "sapi5",
        enable_f5: bool = False,
        output_device_index: int | None = None,
        provider_manager: TtsProviderManager | None = None,
        vosk_model: Any = None,
        vosk_model_dir: Path | None = None,
        defer_vosk_load: bool = False,
        on_start: Callable[[str], None] | None = None,
        on_word: Callable[[str, list[VisemeFrame]], None] | None = None,
        on_finish: Callable[[bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_provider_status: Callable[[ProviderStatusSnapshot], None] | None = None,
        on_speech_meta: Callable[[str, dict[str, Any]], None] | None = None,
        on_playback_milestone: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self._rate = rate
        self._volume = max(0.0, min(1.0, volume))
        self._voice_id = voice_id
        self._output_device_index = output_device_index
        self._output_device_name = "System Default"
        self._audio_output_ready = False
        self._audio_output_error: str | None = None
        self._vosk_model = vosk_model
        self._vosk_model_dir = vosk_model_dir
        self._defer_vosk_load = defer_vosk_load
        self._on_start = on_start
        self._on_word = on_word
        self._on_finish = on_finish
        self._on_error = on_error
        self._on_provider_status = on_provider_status
        self._on_speech_meta = on_speech_meta
        self._on_playback_milestone = on_playback_milestone
        self._active_chunk_text = ""
        self._current_output_rms = 0.0

        self._queue: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._job_lock = threading.Lock()
        self._active_job: _SpeechJob | None = None
        self._abort_event = threading.Event()
        self._stop_event = threading.Event()
        self._speaking_event = threading.Event()
        self._ready_event = threading.Event()
        self._voices_cache: list[dict[str, str]] = []
        self._init_error: str | None = None
        self._available = False
        self._config_dirty = True
        self._backend_mode = "none"

        self._sapi_provider = SapiPcmProvider(voice_id=voice_id)
        if provider_manager is not None:
            self._provider_manager = provider_manager
        else:
            primary = (
                F5TtsProvider(on_status_change=self._notify_provider_change)
                if enable_f5
                else None
            )
            hindi_provider = EdgeHindiTtsProvider() if enable_f5 else None
            self._provider_manager = TtsProviderManager(
                primary=primary,
                fallback=self._sapi_provider,
                hindi_provider=hindi_provider,
                preferred_provider=preferred_provider if enable_f5 else "sapi5",
                on_status_change=on_provider_status,
            )

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="jarvis-tts-worker",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=4.0)

    def _notify_provider_change(self) -> None:
        self._provider_manager.emit_status()

    def set_vosk_model(self, model: Any) -> None:
        """Share loaded Vosk model cleanly for offline forced word alignment."""
        if model is not None:
            self._vosk_model = model

    def provider_status(self) -> ProviderStatusSnapshot:
        """Return live active/fallback TTS provider telemetry."""
        return self._provider_manager.status_snapshot()

    def retry_primary_provider(self) -> ProviderStatusSnapshot:
        """Attempt to recover or reload the local F5-TTS primary provider."""
        return self._provider_manager.retry_primary()

    @property
    def is_available(self) -> bool:
        """Whether a local TTS engine initialized cleanly."""
        return self._available

    @property
    def init_error(self) -> str | None:
        """Initialization error message if TTS failed to start."""
        return self._init_error

    @property
    def is_speaking(self) -> bool:
        """Whether audio is currently playing."""
        return self._speaking_event.is_set()

    @property
    def current_output_rms(self) -> float:
        """Instantaneous 16-bit PCM RMS being written to output audio hardware."""
        return self._current_output_rms if self._speaking_event.is_set() else 0.0

    def list_voices(self) -> list[dict[str, str]]:
        """Return installed SAPI5 voices discovered on initialization."""
        return list(self._voices_cache)

    @property
    def audio_output_ready(self) -> bool:
        """Whether an audio output device has been verified ready for PCM playback."""
        return self._audio_output_ready

    @property
    def output_device_name(self) -> str:
        """Name of the active Windows speaker/headphone output endpoint."""
        return self._output_device_name

    @property
    def output_device_index(self) -> int | None:
        return self._output_device_index

    def probe_audio_output(self) -> tuple[bool, str, str | None]:
        """Verify selected or default PortAudio output device can open for 16 kHz mono playback."""
        stream: Any = None
        try:
            stream = self._open_output_stream()
            self._audio_output_ready = True
            self._audio_output_error = None
            return True, self._output_device_name, None
        except Exception as exc:  # noqa: BLE001
            self._audio_output_ready = False
            self._audio_output_error = f"Audio output probe failed: {exc}"
            logger.warning(self._audio_output_error)
            return False, self._output_device_name, self._audio_output_error
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    def _open_output_stream(self) -> Any:
        """Open low-latency 16 kHz mono OutputStream, auto-recovering if selected device fails."""
        candidates: list[int | None] = [self._output_device_index]
        if self._output_device_index is not None:
            candidates.append(None)
        try:
            devs = sd.query_devices()
            for idx, d in enumerate(devs):
                if int(d.get("max_output_channels", 0)) > 0 and idx not in candidates:
                    if "Speakers" in str(d.get("name", "")):
                        candidates.insert(1 if self._output_device_index is None else 2, idx)
        except Exception:  # noqa: BLE001
            devs = []

        last_exc: Exception | None = None
        for dev_idx in candidates:
            try:
                kwargs: dict[str, Any] = {
                    "samplerate": SAMPLE_RATE,
                    "channels": 1,
                    "dtype": "int16",
                    "blocksize": SAMPLES_PER_FRAME,
                    "latency": "low",
                }
                if dev_idx is not None:
                    kwargs["device"] = dev_idx
                stream = sd.OutputStream(**kwargs)
                stream_dev = getattr(stream, "device", None)
                if isinstance(stream_dev, (list, tuple)) and len(stream_dev) >= 2:
                    stream_dev = stream_dev[1]
                try:
                    default_out = int(sd.default.device[1])
                except Exception:  # noqa: BLE001
                    default_out = None
                resolved_idx = (
                    dev_idx
                    if dev_idx is not None
                    else (int(stream_dev) if stream_dev is not None else default_out)
                )
                if resolved_idx is not None and 0 <= int(resolved_idx) < len(devs):
                    self._output_device_name = str(devs[int(resolved_idx)].get("name", "Default"))
                else:
                    self._output_device_name = "System Default Output"
                return stream
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def configure(
        self,
        *,
        rate: int | None = None,
        volume: float | None = None,
        voice_id: str | None = None,
        preferred_provider: str | None = None,
        fallback_voice_id: str | None = None,
        output_device_index: int | None = -1,
        update_output_device: bool = False,
    ) -> None:
        """Update TTS rate, volume, output device, provider preference, or SAPI5 voice."""
        if rate is not None:
            self._rate = max(90, min(320, rate))
        if volume is not None:
            self._volume = max(0.0, min(1.0, volume))
        if voice_id is not None:
            self._voice_id = voice_id
            self._provider_manager.set_fallback_voice(voice_id)
        if fallback_voice_id is not None:
            self._voice_id = fallback_voice_id
            self._provider_manager.set_fallback_voice(fallback_voice_id)
        if preferred_provider is not None:
            self._provider_manager.set_preferred_provider(preferred_provider)
        if update_output_device or output_device_index != -1:
            self._output_device_index = None if output_device_index == -1 else output_device_index
            ok_out, out_name, _ = self.probe_audio_output()
            if ok_out and self._on_playback_milestone:
                self._on_playback_milestone("startup_greeting", "audio_output_ready", out_name)
        self._config_dirty = True

    def speak(
        self,
        text: str,
        *,
        wait: bool = False,
        kind: str = "response",
        speech_id: str | None = None,
        allow_loading_wait: bool | None = None,
    ) -> bool:
        """Queue text to speak (stops any older queued items to prevent overlap)."""
        chunks = split_into_speech_chunks(text)
        if not chunks:
            return False
        if not self._available:
            if self._on_error and self._init_error:
                self._on_error(self._init_error)
            return False

        self.stop()
        sid = speech_id or uuid.uuid4().hex[:12]
        grouped = coalesce_speech_chunks(chunks)
        sent_q: queue.Queue[str | None] = queue.Queue()
        for c in grouped:
            sent_q.put(c)
        sent_q.put(None)

        allow_wait = (
            (kind != "startup_greeting")
            if allow_loading_wait is None
            else allow_loading_wait
        )
        with self._job_lock:
            self._abort_event.clear()
            job = _SpeechJob(
                speech_id=sid,
                kind=kind,
                text=" ".join(grouped),
                done_event=threading.Event(),
                cancel_event=threading.Event(),
                sentence_queue=sent_q,
                allow_loading_wait=allow_wait,
                timings={"queued_at": time.perf_counter()},
            )
            self._queue.put(job)
        if wait:
            finished = job.done_event.wait(timeout=300.0)
            return finished and not job.interrupted and job.error is None
        return True

    def begin_speech_stream(
        self,
        *,
        kind: str = "response",
        speech_id: str | None = None,
    ) -> SpeechStreamHandle | None:
        """Start an incremental TTS session fed sentence-by-sentence as AI streams tokens."""
        if not self._available:
            return None
        self.stop()
        sid = speech_id or uuid.uuid4().hex[:12]
        with self._job_lock:
            self._abort_event.clear()
            job = _SpeechJob(
                speech_id=sid,
                kind=kind,
                text="",
                done_event=threading.Event(),
                cancel_event=threading.Event(),
                sentence_queue=queue.Queue(),
                timings={"queued_at": time.perf_counter()},
            )
            self._queue.put(job)
        return SpeechStreamHandle(self, job)

    def stop(self) -> None:
        """Immediately interrupt active speech and clear pending items."""
        with self._job_lock:
            self._abort_event.set()
            if self._active_job is not None:
                self._active_job.cancel_event.set()
                if self._active_job.sentence_queue is not None:
                    self._active_job.sentence_queue.put(None)
            while True:
                try:
                    queued = self._queue.get_nowait()
                    if queued is not None:
                        queued.cancel_event.set()
                        queued.interrupted = True
                        if queued.sentence_queue is not None:
                            queued.sentence_queue.put(None)
                        queued.done_event.set()
                except queue.Empty:
                    break

    def shutdown(self) -> None:
        """Terminate TTS worker thread and isolated voice subprocess cleanly."""
        self.stop()
        self._stop_event.set()
        self._queue.put(None)
        self._provider_manager.shutdown()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _apply_pyttsx3_config(self, engine: Any) -> None:
        engine.setProperty("rate", self._rate)
        engine.setProperty("volume", self._volume)
        if self._voice_id:
            engine.setProperty("voice", self._voice_id)
        self._config_dirty = False

    def _prepare_chunk(
        self,
        chunk: str,
        job_cancel: threading.Event,
        *,
        allow_loading_wait: bool = True,
    ) -> _PreparedChunk:
        t0 = time.perf_counter()
        res = self._provider_manager.synthesize_pcm(
            chunk,
            rate=self._rate,
            volume=self._volume,
            cancel_event=job_cancel,
            allow_loading_wait=allow_loading_wait,
        )
        visemes: list[VisemeFrame] = []
        if res.pcm_bytes and not job_cancel.is_set():
            visemes = align_visemes_to_pcm(
                chunk,
                res.pcm_bytes,
                sample_rate=SAMPLE_RATE,
                rate=self._rate,
                frame_ms=FRAME_MS,
                vosk_model=self._vosk_model,
                char_spans=res.char_spans,
            )
        synth_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return _PreparedChunk(text=chunk, result=res, visemes=visemes, synth_ms=synth_ms)

    @staticmethod
    def _next_sentence_from_queue(
        q: queue.Queue[str | None],
        is_cancelled: Callable[[], bool],
    ) -> str | None:
        while not is_cancelled():
            try:
                item = q.get(timeout=0.05)
                return item
            except queue.Empty:
                continue
        return None

    def _emit_meta(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._on_speech_meta:
            try:
                self._on_speech_meta(event_type, payload)
            except Exception:  # noqa: BLE001
                pass

    def _speak_chunks_pcm(self, job: _SpeechJob) -> tuple[bool, bool]:
        """Synthesize chunks via ProviderManager and play on one continuous OutputStream."""
        sent_q = job.sentence_queue
        if sent_q is None:
            return False, False

        combined_cancel = threading.Event()

        def _is_cancelled() -> bool:
            if (
                job.cancel_event.is_set()
                or self._abort_event.is_set()
                or self._stop_event.is_set()
            ):
                combined_cancel.set()
                return True
            return False

        first_chunk = self._next_sentence_from_queue(sent_q, _is_cancelled)
        if not first_chunk or _is_cancelled():
            return _is_cancelled(), False

        # Synthesize and align Chunk 0 before entering SPEAKING so audio & mouth start together
        prepared_first = self._prepare_chunk(
            first_chunk,
            combined_cancel,
            allow_loading_wait=job.allow_loading_wait,
        )
        if _is_cancelled():
            return True, False

        job.timings["first_chunk_synth_ms"] = prepared_first.synth_ms
        job.timings["first_audio_ready_ts"] = time.perf_counter()
        if self._on_playback_milestone:
            self._on_playback_milestone(
                job.kind,
                "first_chunk_generated",
                f"provider={prepared_first.result.provider_id} synth_ms={prepared_first.synth_ms}",
            )

        estimated_ms = max(
            1200,
            int(round((len(prepared_first.result.pcm_bytes) / (SAMPLE_RATE * 2)) * 1000.0)),
        )
        self._speaking_event.set()
        if self._on_start:
            self._on_start(job.text or first_chunk)
        self._emit_meta(
            "voice.tts_started",
            {
                "speech_id": job.speech_id,
                "kind": job.kind,
                "text": job.text or first_chunk,
                "provider": prepared_first.result.provider_id,
                "voice_profile": prepared_first.result.voice_label,
                "estimated_first_chunk_ms": estimated_ms,
                "output_device": self._output_device_name,
            },
        )

        interrupted = False
        first_block_emitted = False
        total_audio_bytes = 0
        total_words = 0
        try:
            with (
                self._open_output_stream() as out_stream,
                ThreadPoolExecutor(max_workers=1) as prefetch_pool,
            ):
                current_prep: _PreparedChunk | None = prepared_first
                pending_text: str | None = None
                stream_eof = False
                if not _is_cancelled():
                    nxt = self._next_sentence_from_queue(sent_q, _is_cancelled)
                    if nxt is None:
                        stream_eof = True
                    else:
                        pending_text = nxt
                next_fut: Future[_PreparedChunk] | None = None
                chunk_idx = 0

                while current_prep is not None or pending_text is not None or next_fut is not None:
                    if _is_cancelled():
                        out_stream.abort()
                        interrupted = True
                        break

                    if current_prep is None:
                        if next_fut is not None:
                            current_prep = next_fut.result()
                            next_fut = None
                        elif pending_text is not None:
                            current_prep = self._prepare_chunk(
                                pending_text,
                                combined_cancel,
                                allow_loading_wait=job.allow_loading_wait,
                            )
                            pending_text = None

                    if current_prep is None or _is_cancelled():
                        if _is_cancelled():
                            out_stream.abort()
                            interrupted = True
                        break

                    # Prefetch next sentence & align on background pool while playing
                    if pending_text is None and next_fut is None and not stream_eof:
                        try:
                            peek = sent_q.get_nowait()
                            if peek is None:
                                stream_eof = True
                            else:
                                pending_text = peek
                        except queue.Empty:
                            pass
                    if pending_text is not None and next_fut is None and not _is_cancelled():
                        next_text = pending_text
                        pending_text = None
                        next_fut = prefetch_pool.submit(
                            lambda t=next_text: self._prepare_chunk(
                                t,
                                combined_cancel,
                                allow_loading_wait=job.allow_loading_wait,
                            )
                        )

                    pcm_bytes = current_prep.result.pcm_bytes
                    visemes = current_prep.visemes
                    chunk_text = current_prep.text
                    current_prep = None

                    if not pcm_bytes:
                        # Check if more streamed sentences arrive while skipping empty chunk
                        if pending_text is None and next_fut is None and not stream_eof:
                            nxt = self._next_sentence_from_queue(sent_q, _is_cancelled)
                            if nxt is None:
                                stream_eof = True
                            else:
                                pending_text = nxt
                        chunk_idx += 1
                        continue

                    if "first_audio_play_ts" not in job.timings:
                        job.timings["first_audio_play_ts"] = time.perf_counter()

                    chunk_dur_ms = int(round((len(pcm_bytes) / (SAMPLE_RATE * 2)) * 1000.0))
                    hw_latency_s = float(getattr(out_stream, "latency", 0.065) or 0.065)
                    hw_latency_ms = max(25, min(220, int(round(hw_latency_s * 1000.0))))
                    total_audio_bytes += len(pcm_bytes)
                    total_words += len(chunk_text.split())

                    # Emit complete time-indexed chunk timeline synced to live DAC latency clock
                    self._emit_meta(
                        "voice.tts_chunk",
                        {
                            "speech_id": job.speech_id,
                            "kind": job.kind,
                            "chunk_index": chunk_idx,
                            "text": chunk_text,
                            "duration_ms": chunk_dur_ms,
                            "audio_latency_ms": hw_latency_ms,
                            "frames": visemes,
                        },
                    )

                    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
                    total_frames = len(visemes)
                    batch_frames = 2

                    for f_idx in range(0, total_frames, batch_frames):
                        if _is_cancelled():
                            out_stream.abort()
                            interrupted = True
                            break

                        frame_slice = visemes[f_idx : f_idx + batch_frames]
                        if self._on_word and frame_slice:
                            self._on_word(chunk_text, frame_slice)

                        s0 = f_idx * SAMPLES_PER_FRAME
                        s1 = min(len(samples), (f_idx + batch_frames) * SAMPLES_PER_FRAME)
                        if s1 > s0:
                            block = samples[s0:s1]
                            if len(block) < SAMPLES_PER_FRAME:
                                block = np.pad(block, (0, SAMPLES_PER_FRAME - len(block)))
                            self._current_output_rms = float(
                                np.sqrt(np.mean(block.astype(np.float32) ** 2))
                            )
                            if not first_block_emitted and self._on_playback_milestone:
                                self._on_playback_milestone(
                                    job.kind,
                                    "first_chunk_submitted",
                                    f"device={self._output_device_name} bytes={len(block) * 2}",
                                )
                            out_stream.write(block.reshape(-1, 1))
                            if not first_block_emitted:
                                first_block_emitted = True
                                if self._on_playback_milestone:
                                    self._on_playback_milestone(
                                        job.kind,
                                        "actual_playback_started",
                                        f"device={self._output_device_name}",
                                    )

                        # Mid-chunk opportunistic prefetch if streamed sentence just arrived
                        if (
                            pending_text is None
                            and next_fut is None
                            and not stream_eof
                            and not _is_cancelled()
                        ):
                            try:
                                maybe_next = sent_q.get_nowait()
                                if maybe_next is None:
                                    stream_eof = True
                                else:
                                    next_fut = prefetch_pool.submit(
                                        lambda t=maybe_next: self._prepare_chunk(
                                            t,
                                            combined_cancel,
                                            allow_loading_wait=job.allow_loading_wait,
                                        )
                                    )
                            except queue.Empty:
                                pass

                    if interrupted:
                        break

                    # Only wait for more streamed sentences if EOF sentinel wasn't already seen
                    if (
                        pending_text is None
                        and next_fut is None
                        and not stream_eof
                        and not _is_cancelled()
                    ):
                        nxt = self._next_sentence_from_queue(sent_q, _is_cancelled)
                        if nxt is None:
                            stream_eof = True
                        else:
                            pending_text = nxt

                    has_more = (
                        (pending_text is not None or next_fut is not None)
                        and not _is_cancelled()
                    )
                    if has_more:
                        # 220ms natural conversational breath pause between sentences
                        self._current_output_rms = 0.0
                        total_audio_bytes += SAMPLES_PER_FRAME * 7 * 2
                        out_stream.write(np.zeros((SAMPLES_PER_FRAME * 7, 1), dtype="int16"))
                    chunk_idx += 1

                # Flush hardware DAC output buffer (6 * 32ms = 192ms) so final words never clip
                if not interrupted and not _is_cancelled() and total_audio_bytes > 0:
                    self._current_output_rms = 0.0
                    out_stream.write(np.zeros((SAMPLES_PER_FRAME * 6, 1), dtype="int16"))
        finally:
            combined_cancel.set()
            self._current_output_rms = 0.0
            audio_s = total_audio_bytes / (SAMPLE_RATE * 2) if total_audio_bytes else 0.0
            job.timings["total_audio_ms"] = round(audio_s * 1000.0, 1)
            job.timings["words"] = total_words
            job.timings["actual_wpm"] = (
                round((total_words / audio_s) * 60.0, 1) if audio_s > 0.2 else 0.0
            )

        return interrupted, True

    def _speak_chunk_pyttsx3(self, engine: Any, chunk: str, job: _SpeechJob) -> bool:
        self._active_chunk_text = chunk
        engine.say(chunk)
        while engine.isBusy():
            if (
                job.cancel_event.is_set()
                or self._abort_event.is_set()
                or self._stop_event.is_set()
            ):
                engine.stop()
                return True
            engine.iterate()
            time.sleep(0.02)
        return False

    def _load_vosk_if_configured(self) -> None:
        if self._vosk_model is not None or self._vosk_model_dir is None:
            return
        if not self._vosk_model_dir.exists() or not any(self._vosk_model_dir.iterdir()):
            return
        try:
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            self._vosk_model = Model(str(self._vosk_model_dir))
            logger.info("Loaded Vosk model in TTS worker for forced word lip-sync alignment")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Optional Vosk alignment load skipped: %s", exc)

    def _worker_loop(self) -> None:
        com_initialized = False
        pyttsx3_engine: Any = None

        try:
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:  # noqa: BLE001
                pass

            self._provider_manager.start_primary_async()
            self._provider_manager.init_fallback_com_thread()
            ok_out, out_name, out_err = self.probe_audio_output()
            if self._on_playback_milestone and ok_out:
                self._on_playback_milestone("startup_greeting", "audio_output_ready", out_name)
            elif not ok_out and out_err:
                logger.warning("Initial audio output probe failed: %s", out_err)
            if self._sapi_provider.is_ready():
                self._voices_cache = self._sapi_provider.list_voices()
                self._backend_mode = "pcm_provider"
                self._available = True
            elif self._provider_manager.is_any_available():
                self._backend_mode = "pcm_provider"
                self._available = True
            else:
                import pyttsx3

                pyttsx3_engine = pyttsx3.init()
                voices = pyttsx3_engine.getProperty("voices") or []
                self._voices_cache = [
                    {"id": str(v.id), "name": str(getattr(v, "name", v.id))}
                    for v in voices
                ]
                self._apply_pyttsx3_config(pyttsx3_engine)
                pyttsx3_engine.connect("started-word", self._handle_engine_word)
                pyttsx3_engine.startLoop(False)
                self._backend_mode = "pyttsx3"
                self._available = True
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"TTS initialization failed: {exc}"
            self._available = False
            logger.warning(self._init_error)
        finally:
            self._ready_event.set()

        if not self._available:
            return

        # Initialize Hindi neural TTS & Vosk aligner in background so TTS loop starts immediately
        def _bg_post_ready() -> None:
            self._provider_manager.init_hindi_async()
            if not self._defer_vosk_load:
                self._load_vosk_if_configured()

        threading.Thread(
            target=_bg_post_ready,
            name="jarvis-tts-bg-extras",
            daemon=True,
        ).start()

        try:
            while not self._stop_event.is_set():
                try:
                    job = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if job is None:
                    break

                if job.cancel_event.is_set() or self._abort_event.is_set():
                    job.interrupted = True
                    job.done_event.set()
                    continue

                with self._job_lock:
                    self._active_job = job

                if self._config_dirty and pyttsx3_engine is not None:
                    try:
                        self._apply_pyttsx3_config(pyttsx3_engine)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to apply pyttsx3 config: %s", exc)
                self._config_dirty = False

                interrupted = False
                started_events = False
                try:
                    if self._backend_mode == "pcm_provider":
                        interrupted, started_events = self._speak_chunks_pcm(job)
                    else:
                        chunks = split_into_speech_chunks(job.text)
                        self._speaking_event.set()
                        started_events = True
                        if self._on_start:
                            self._on_start(job.text)
                        self._emit_meta(
                            "voice.tts_started",
                            {
                                "speech_id": job.speech_id,
                                "kind": job.kind,
                                "text": job.text,
                                "provider": "pyttsx3",
                                "voice_profile": "Windows SAPI5",
                            },
                        )
                        for chunk in chunks:
                            if (
                                job.cancel_event.is_set()
                                or self._abort_event.is_set()
                                or self._stop_event.is_set()
                            ):
                                interrupted = True
                                break
                            interrupted = self._speak_chunk_pyttsx3(
                                pyttsx3_engine, chunk, job
                            )
                            if interrupted:
                                break
                except Exception as exc:  # noqa: BLE001
                    job.error = str(exc)
                    logger.warning("TTS playback error: %s", exc)
                    if self._on_error:
                        self._on_error(str(exc))
                finally:
                    with self._job_lock:
                        if self._active_job is job:
                            self._active_job = None
                    job.interrupted = interrupted
                    self._active_chunk_text = ""
                    self._current_output_rms = 0.0
                    self._speaking_event.clear()
                    job.done_event.set()
                    if started_events:
                        self._emit_meta(
                            "voice.tts_finished",
                            {
                                "speech_id": job.speech_id,
                                "kind": job.kind,
                                "interrupted": interrupted,
                                "timings": job.timings,
                            },
                        )
                    if started_events and self._on_finish:
                        self._on_finish(interrupted)
        finally:
            if pyttsx3_engine is not None:
                try:
                    pyttsx3_engine.endLoop()
                except Exception:  # noqa: BLE001
                    pass
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def _handle_engine_word(self, _name: str, location: Any, length: Any) -> None:
        if self._on_word is None or self._abort_event.is_set():
            return
        try:
            start = int(location)
            count = int(length)
            if count <= 0 or start < 0:
                return
            word = self._active_chunk_text[start : start + count].strip()
            if not word:
                return
            visemes = word_to_visemes(word, rate=self._rate)
            if visemes:
                self._on_word(word, visemes)
        except Exception:  # noqa: BLE001
            return
