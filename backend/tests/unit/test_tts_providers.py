"""Unit tests for modular F5-TTS / SAPI5 provider manager, fallback, and chunk coalescing."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from voice.text_to_speech import coalesce_speech_chunks, split_into_speech_chunks
from voice.tts_providers import (
    BaseTtsProvider,
    F5TtsProvider,
    SynthesisResult,
    TtsProviderManager,
)


class _StubProvider(BaseTtsProvider):
    def __init__(self, pid: str, label: str, *, ready: bool = True, loading: bool = False) -> None:
        self.provider_id = pid
        self.display_name = label
        self._ready = ready
        self._loading = loading
        self.fail_next = False
        self.calls: list[str] = []

    def initialize(self) -> None:
        if not self._loading:
            self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    def is_loading(self) -> bool:
        return self._loading

    def wait_until_ready(
        self, timeout_seconds: float, cancel_event: threading.Event | None = None
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while self._loading and time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                return False
            time.sleep(0.01)
        return self._ready

    def synthesize_pcm(
        self,
        text: str,
        *,
        rate: int,
        volume: float,
        cancel_event: threading.Event | None = None,
    ) -> SynthesisResult:
        self.calls.append(text)
        if self.fail_next:
            self._ready = False
            raise RuntimeError("CUDA out of memory")
        return SynthesisResult(
            pcm_bytes=b"\x01\x00" * 320,
            sample_rate=16000,
            provider_id=self.provider_id,
            voice_label=self.display_name,
            infer_seconds=0.05,
            vram_mb=792.0 if self.provider_id == "f5_tts" else None,
        )

    def list_voices(self) -> list[dict[str, str]]:
        return [{"id": self.provider_id, "name": self.display_name}]

    def configure(self, *, voice_id: str | None = None) -> None:
        return

    def shutdown(self) -> None:
        self._ready = False


def test_coalesce_speech_chunks_merges_short_openers_and_bounds_size() -> None:
    raw = split_into_speech_chunks(
        "Done. Your voice settings have been saved safely. "
        "Please feel free to test any phrase whenever you are ready."
    )
    assert len(raw) == 3
    grouped = coalesce_speech_chunks(raw)
    assert grouped[0] == "Done. Your voice settings have been saved safely."
    assert len(grouped) == 2


def test_provider_manager_primary_fallback_and_recovery() -> None:
    primary = _StubProvider("f5_tts", "JARVIS_SHAAN", ready=True)
    fallback = _StubProvider("sapi5", "Microsoft David", ready=True)
    snapshots = []
    mgr = TtsProviderManager(
        primary=primary,
        fallback=fallback,
        preferred_provider="f5_tts",
        on_status_change=snapshots.append,
    )

    assert mgr.status_snapshot().status == "connected"
    assert mgr.status_snapshot().voice_profile == "JARVIS_SHAAN"

    r1 = mgr.synthesize_pcm("Hello Jarvis.", rate=185, volume=1.0)
    assert r1.provider_id == "f5_tts"
    assert primary.calls == ["Hello Jarvis."]
    assert fallback.calls == []

    # Simulate F5 failure -> immediate seamless fallback to SAPI5 without duplicate audio
    primary.fail_next = True
    r2 = mgr.synthesize_pcm("Warning check.", rate=185, volume=1.0)
    assert r2.provider_id == "sapi5"
    assert fallback.calls == ["Warning check."]
    snap = mgr.status_snapshot()
    assert snap.status == "fallback_active"
    assert snap.active_provider == "sapi5"
    assert "CUDA out of memory" in (snap.detail or "")

    # Manual recovery brings primary back online
    primary.fail_next = False
    recovered = mgr.retry_primary()
    assert recovered.status == "connected"
    assert recovered.voice_profile == "JARVIS_SHAAN"


def test_provider_manager_waits_for_loading_and_honors_cancel() -> None:
    primary = _StubProvider("f5_tts", "JARVIS_SHAAN", ready=False, loading=True)
    fallback = _StubProvider("sapi5", "Microsoft David", ready=True)
    mgr = TtsProviderManager(primary=primary, fallback=fallback, preferred_provider="f5_tts")
    assert mgr.status_snapshot().status == "loading"

    def _finish_load() -> None:
        time.sleep(0.06)
        primary._ready = True
        primary._loading = False

    threading.Thread(target=_finish_load, daemon=True).start()
    res = mgr.synthesize_pcm("Startup greeting.", rate=185, volume=1.0)
    assert res.provider_id == "f5_tts"
    assert fallback.calls == []

    # Cancel while loading returns silently without invoking SAPI5
    primary._ready = False
    primary._loading = True
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = mgr.synthesize_pcm(
        "Cancelled phrase.",
        rate=185,
        volume=1.0,
        cancel_event=cancel_ev,
    )
    assert res_cancel.pcm_bytes == b""
    assert fallback.calls == []


def test_f5_provider_missing_worker_reports_error_cleanly(tmp_path: Path) -> None:
    prov = F5TtsProvider(worker_python=tmp_path / "missing_python.exe")
    prov.initialize()
    assert prov.is_loading() is False
    assert prov.is_ready() is False
    assert prov.last_error is not None


def test_medium_speed_calibration_and_chunk0_low_latency_split() -> None:
    from voice.tts_providers.sapi_provider import SapiPcmProvider

    class _FakeVoice:
        Rate = 0
        Volume = 100

    voice = _FakeVoice()
    sapi = SapiPcmProvider()
    sapi._apply_config(voice, rate=145, volume=1.0)
    assert voice.Rate == -1

    # Standard 2-sentence answer must NOT merge Chunk 0 into a huge 150-char batch
    chunks = split_into_speech_chunks(
        "Quantum computing uses quantum bits for fast search. "
        "It explores multiple states concurrently through superposition."
    )
    grouped = coalesce_speech_chunks(chunks)
    assert len(grouped) == 2
    assert len(grouped[0]) < 60


def test_streaming_tts_pcm_terminates_cleanly_at_eof(monkeypatch) -> None:
    from voice.text_to_speech import TextToSpeechEngine

    class _FakeOutStream:
        def __init__(self, **_k) -> None:
            self.writes = 0

        def __enter__(self):
            return self

        def __exit__(self, *_a) -> None:
            return None

        def write(self, _buf) -> None:
            self.writes += 1

        def abort(self) -> None:
            pass

    monkeypatch.setattr("voice.text_to_speech.sd.OutputStream", _FakeOutStream)

    primary = _StubProvider("f5_tts", "JARVIS_SHAAN", ready=True)
    fallback = _StubProvider("sapi5", "Microsoft David", ready=True)
    mgr = TtsProviderManager(primary=primary, fallback=fallback, preferred_provider="f5_tts")
    events: list[tuple[str, dict]] = []
    engine = TextToSpeechEngine(
        rate=145,
        provider_manager=mgr,
        on_speech_meta=lambda etype, payload: events.append((etype, payload)),
    )
    try:
        handle = engine.begin_speech_stream(kind="response")
        assert handle is not None
        handle.push_sentence("First sentence ready now.")
        handle.push_sentence("Second sentence ready right after.")
        handle.push_sentence("Third final sentence.")
        handle.finish()
        assert handle.wait(timeout=4.0) is True
        etypes = [e[0] for e in events]
        assert etypes[0] == "voice.tts_started"
        assert etypes.count("voice.tts_chunk") == 3
        assert etypes[-1] == "voice.tts_finished"
    finally:
        engine.shutdown()
