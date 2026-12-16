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


def test_clean_text_for_speech_normalizes_punctuation_and_strips_surrogates() -> None:
    from voice.text_to_speech import clean_text_for_speech

    raw = "He said \u201cHello\u201d \u2014 it\u2019s great\u2026 bad\udc9dchar!"
    cleaned = clean_text_for_speech(raw)
    assert cleaned == 'He said "Hello" , it\'s great... badchar!'
    # Must encode cleanly as strict UTF-8 without surrogates
    assert cleaned.encode("utf-8")


def test_f5_provider_writes_ascii_json_payload_and_utf8_env(tmp_path: Path) -> None:
    import base64
    import io
    import json

    class _FakeStdin(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.written_lines: list[str] = []

        def write(self, s: str) -> int:
            self.written_lines.append(s)
            return len(s)

        def flush(self) -> None:
            return None

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()

        def poll(self):
            return None

    prov = F5TtsProvider(
        worker_python=tmp_path / "py.exe",
        worker_script=tmp_path / "worker.py",
        profile_path=tmp_path / "profile.json",
    )
    fake_proc = _FakeProc()
    prov._proc = fake_proc  # type: ignore[assignment]
    prov._ready = True

    def _respond_soon() -> None:
        time.sleep(0.02)
        with prov._resp_cond:
            prov._responses[1] = {
                "type": "audio",
                "id": 1,
                "pcm_b64": base64.b64encode(b"\x01\x00" * 16).decode("ascii"),
                "sample_rate": 16000,
            }
            prov._resp_cond.notify_all()

    threading.Thread(target=_respond_soon, daemon=True).start()
    res = prov.synthesize_pcm("Hello \u201cJarvis\u201d \u2014 test\udc9d", rate=145, volume=1.0)
    assert res.provider_id == "f5_tts"
    sent = fake_proc.stdin.written_lines[0].strip()
    # Must be pure ASCII JSON so Windows cp1252 pipes can never produce surrogate bytes
    sent.encode("ascii")
    decoded = json.loads(sent)
    assert decoded["text"] == "Hello \u201cJarvis\u201d \u2014 test"
    prov.shutdown()


def test_voice_manager_callbacks_safe_before_tts_initialized(tmp_path: Path) -> None:
    from core.events import EventBus
    from core.state_machine import AssistantStateMachine
    from voice.voice_manager import VoiceManager

    vm = object.__new__(VoiceManager)
    from voice.startup_lifecycle import StartupLifecycleTracker

    vm._startup = StartupLifecycleTracker()
    vm._event_bus = EventBus()
    vm._state = AssistantStateMachine(vm._event_bus)
    vm._loop = None
    # Must not raise "'VoiceManager' object has no attribute '_tts'"
    vm._sync_provider_startup_milestone()
    vm._handle_tts_provider_status(None)


def test_provider_manager_fast_fallback_when_allow_loading_wait_false() -> None:
    primary = _StubProvider("f5_tts", "JARVIS_SHAAN", ready=False, loading=True)
    fallback = _StubProvider("sapi5", "Microsoft David", ready=True)
    mgr = TtsProviderManager(
        primary=primary,
        fallback=fallback,
        preferred_provider="f5_tts",
        startup_wait_seconds=18.0,
    )

    t0 = time.perf_counter()
    res = mgr.synthesize_pcm(
        "Good morning! I am JARVIS.",
        rate=155,
        volume=1.0,
        allow_loading_wait=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    assert res.provider_id == "sapi5"
    assert fallback.calls == ["Good morning! I am JARVIS."]
    # Primary stays cleanly in 'loading' state rather than being marked failed
    assert mgr.status_snapshot().status == "loading"
