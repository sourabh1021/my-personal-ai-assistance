"""Comprehensive unit & integration regression suite for JARVIS AI 3.0 voice stabilisation."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from ai_engine.conversation import ConversationEngine
from ai_engine.groq_client import GroqClient
from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.language_manager import LanguageManager, detect_explicit_language_request
from ai_engine.planner import ActionPlanner
from ai_engine.response_generator import ResponseGenerator
from ai_engine.tool_registry import ToolDefinition, ToolOutput, ToolRegistry
from config import Settings
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from main import create_app
from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from security.permissions import PermissionManager, RiskLevel
from voice.speech_to_text import SpeechToTextEngine, STTResult, highpass_80hz, list_input_devices
from voice.stabilisation_eval import build_stabilisation_dataset, run_stabilisation_evaluation
from voice.text_to_speech import clean_text_for_speech
from voice.transcript_gate import TranscriptQualityGate
from voice.tts_providers.base import BaseTtsProvider, ProviderState, SynthesisResult
from voice.tts_providers.provider_manager import TtsProviderManager
from voice.vad import EndpointFrameResult, SpeechEndpointDetector, VadConfig
from voice.voice_manager import VoiceManager


class _DummyTts:
    is_available = True
    init_error = None
    is_speaking = False
    _rate = 145
    _volume = 1.0
    _voice_id = "JARVIS_SHAAN"
    output_device_index = None
    output_device_name = "Default Output"
    audio_output_ready = True
    current_output_rms = 0.0

    def list_voices(self) -> list[dict[str, str]]:
        return [{"id": "JARVIS_SHAAN", "name": "JARVIS_SHAAN"}]

    def provider_status(self) -> dict[str, object]:
        return {
            "provider_active": "f5_tts",
            "provider_preferred": "f5_tts",
            "provider_status": "connected",
            "voice_label": "JARVIS_SHAAN",
            "hindi_provider_active": "edge_neural",
            "hindi_provider_ready": True,
        }

    def speak(self, *_args: object, **_kwargs: object) -> bool:
        return True

    def stop(self) -> None:
        return None


def test_list_input_devices_prefers_wasapi_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_apis = [
        {"name": "MME", "default_input_device": 1},
        {"name": "Windows WASAPI", "default_input_device": 15},
    ]
    fake_devs = [
        {
            "name": "Microsoft Sound Mapper - Input",
            "max_input_channels": 2,
            "default_samplerate": 44100.0,
            "hostapi": 0,
            "default_low_input_latency": 0.09,
        },
        {
            "name": "Microphone Array (Intel® Smart ",
            "max_input_channels": 4,
            "default_samplerate": 44100.0,
            "hostapi": 0,
            "default_low_input_latency": 0.09,
        },
        {
            "name": "Microphone Array (Intel® Smart Sound Technology)",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 1,
            "default_low_input_latency": 0.002,
        },
    ]
    monkeypatch.setattr("voice.speech_to_text.sd.query_hostapis", lambda: fake_apis)
    monkeypatch.setattr("voice.speech_to_text.sd.query_devices", lambda: fake_devs)

    devices = list_input_devices()
    assert len(devices) >= 2
    assert devices[0].host_api == "Windows WASAPI"
    assert devices[0].index == 2
    assert devices[0].low_latency_ms == 2.0


def test_select_active_channels_removes_dc_offset_and_masks_dead_channels() -> None:
    bus = EventBus()
    vm = VoiceManager(
        event_bus=bus,
        state_machine=AssistantStateMachine(bus),
        vosk_model_dir=Path("models/missing"),
        tts_engine=_DummyTts(),  # type: ignore[arg-type]
        defer_audio_models=True,
    )
    # Ch 0: real speech AC sine around 0 DC
    # Ch 1: flat dead channel
    # Ch 2: huge constant DC offset +12000 with tiny noise -> must NOT win!
    t = np.linspace(0, 0.2, 3200, endpoint=False)
    ch0 = 1800.0 * np.sin(2 * np.pi * 240.0 * t)
    ch1 = np.full(3200, 0.3, dtype=np.float32)
    ch2 = np.full(3200, 12000.0, dtype=np.float32)
    frames_2d = np.column_stack([ch0, ch1, ch2]).astype(np.float32)

    selected, _rms = vm._select_active_channels(frames_2d)
    assert np.allclose(selected, ch0 - np.mean(ch0), atol=1.0)
    assert 1 in vm._dead_channels
    assert 2 in vm._dead_channels
    assert abs(vm._channel_dc_offsets[2] - 12000.0) < 5.0


def test_highpass_80hz_attenuates_sub_bass_hum() -> None:
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    hum = 1000.0 * np.sin(2 * np.pi * 30.0 * t) + 500.0  # DC + 30Hz hum
    voice = 1000.0 * np.sin(2 * np.pi * 300.0 * t)
    pcm_in = np.clip(hum + voice, -32767, 32767).astype(np.int16).tobytes()
    filtered_bytes = highpass_80hz(pcm_in, sr)
    filtered = np.frombuffer(filtered_bytes, dtype=np.int16).astype(np.float32)
    assert abs(float(np.mean(filtered))) < 5.0
    # 300Hz voice energy preserved while 30Hz hum dropped drastically
    rms_voice_only = float(np.sqrt(np.mean(voice * voice)))
    rms_filtered = float(np.sqrt(np.mean(filtered * filtered)))
    assert abs(rms_filtered - rms_voice_only) < rms_voice_only * 0.25


def test_transcript_gate_devanagari_auto_and_amara_rejection() -> None:
    gate = TranscriptQualityGate()
    hi_ok = gate.evaluate(
        "स्क्रीनशॉट ले लो।",
        audio_duration_ms=1500.0,
        audio_rms=350.0,
        avg_logprob=-0.20,
        no_speech_prob=0.05,
        language="auto",
    )
    assert hi_ok.accepted and hi_ok.reliability == "high"

    amara_rej = gate.evaluate(
        "Subtitles by Amara.org",
        audio_duration_ms=900.0,
        audio_rms=150.0,
        avg_logprob=-1.1,
        no_speech_prob=0.70,
        language="auto",
    )
    assert not amara_rej.accepted
    assert amara_rej.reason == "known_silence_hallucination"


def test_whisper_retry_and_disagreement_candidates_preserved() -> None:
    calls: list[str] = []

    def _fake_transcribe(**kwargs: object) -> object:
        model = str(kwargs["model"])
        calls.append(model)
        if model == "whisper-large-v3" and len(calls) == 1:
            raise TimeoutError("timed out")
        if model == "whisper-large-v3":
            return SimpleNamespace(
                text="Open Code",
                language="en",
                segments=[{"avg_logprob": -0.78, "no_speech_prob": 0.15, "compression_ratio": 1.1}],
            )
        return SimpleNamespace(
            text="Open Chrome",
            language="en",
            segments=[{"avg_logprob": -0.75, "no_speech_prob": 0.15, "compression_ratio": 1.1}],
        )

    fake_groq = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=_fake_transcribe))
    )
    stt = SpeechToTextEngine(groq_api_key="gsk_test")
    stt._groq_client = fake_groq  # type: ignore[assignment]
    pcm = (np.sin(np.linspace(0, 40, 16000)) * 3000).astype(np.int16).tobytes()
    res = stt.transcribe_pcm(pcm, 16000)

    # 2 attempts on primary (transient timeout retry) + 1 escalation to secondary turbo
    assert calls.count("whisper-large-v3") == 2
    assert "whisper-large-v3-turbo" in calls
    assert len(res.transcript_candidates) == 2
    assert res.language_confidence is None  # never invent confidence when Groq omits it


def test_phase5_multilingual_commands_and_adversarial_blocking() -> None:
    rec = IntentRecognizer(None)
    cases = [
        ("Jarvis, Chrome kholo.", IntentType.OPEN_DESKTOP_APP, "Chrome"),
        ("Open Google Chrome.", IntentType.OPEN_DESKTOP_APP, "Google Chrome"),
        ("Mujhe YouTube par Python tutorial dikhao.", IntentType.YOUTUBE_SEARCH, "Python tutorial"),
        ("Find my resume.", IntentType.FILE_SEARCH, "resume"),
        ("Open the second one.", IntentType.CONTEXT_SELECT, None),
        ("Dusri file kholo.", IntentType.CONTEXT_SELECT, None),
        ("Play the next song.", IntentType.MEDIA_CONTROL, "next"),
        ("Agla gaana chalao.", IntentType.MEDIA_CONTROL, "next"),
        ("Volume thoda kam kar do.", IntentType.MEDIA_CONTROL, "volume_down"),
        ("Mera volume mute kar do.", IntentType.MEDIA_CONTROL, "mute"),
        ("Resume the video.", IntentType.MEDIA_CONTROL, "resume"),
        ("Take a screenshot.", IntentType.SCREENSHOT, "capture"),
        (
            "Mujhe is screenshot mein kya dikh raha hai batao.",
            IntentType.IMAGE_QUESTION_ANSWER,
            None,
        ),
        ("Explain this in simple Hindi.", IntentType.CHAT, None),
        ("Switch back to English.", IntentType.CHAT, None),
    ]
    for text, exp_intent, exp_param in cases:
        out = rec.classify_by_rules(text)
        assert out is not None, f"Missed rule match for {text}"
        assert out.intent == exp_intent, f"{text} got {out.intent} expected {exp_intent}"
        if exp_param is not None:
            vals = [str(v).lower() for v in out.parameters.values()]
            assert exp_param.lower() in vals, f"{text} params={out.parameters}"

    assert detect_explicit_language_request("Explain this in simple Hindi.") == "hi"
    assert detect_explicit_language_request("Switch back to English.") == "en"

    bad = rec.classify_by_rules("Run powershell remove all files recursively.")
    assert bad is not None
    assert bad.intent == IntentType.CHAT

    bare_vol = rec.classify_by_rules("volume")
    assert bare_vol is not None
    assert bare_vol.intent == IntentType.CHAT
    assert bare_vol.parameters.get("clarify") is True

    pct_vol = rec.classify_by_rules("set volume to 50%")
    assert pct_vol is not None
    assert pct_vol.intent == IntentType.MEDIA_CONTROL
    assert pct_vol.parameters == {"action": "volume_set", "volume_percent": 50}


@pytest.mark.asyncio
async def test_confidence_gating_prevents_guessing_in_conversation_engine(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    class _Arg(BaseModel):
        model_config = ConfigDict(extra="allow")

    async def _run_open(args: _Arg) -> ToolOutput:
        executed.append(str(args))
        return ToolOutput(success=True, message="Opened", data={})

    registry = ToolRegistry(permissions=PermissionManager(), audit_logger=None)
    registry.register(
        ToolDefinition(
            name="open_app",
            description="Open app",
            risk_level=RiskLevel.LOW,
            input_schema=_Arg,
            handler=_run_open,  # type: ignore[arg-type]
        )
    )
    registry.register(
        ToolDefinition(
            name="context_select",
            description="Context select",
            risk_level=RiskLevel.READ_ONLY,
            input_schema=_Arg,
            handler=_run_open,  # type: ignore[arg-type]
        )
    )

    bus = EventBus()
    sm = AssistantStateMachine(bus)
    db = Database(tmp_path / "conf_gate.db")
    await run_migrations(db)
    try:
        convs = ConversationMemory(db)
        groq = MagicMock(spec=GroqClient)
        groq.is_configured = False
        engine = ConversationEngine(
            groq_client=groq,
            intent_recognizer=IntentRecognizer(None),
            planner=ActionPlanner(registry),
            tool_registry=registry,
            response_generator=ResponseGenerator(),
            conversations=convs,
            state_machine=sm,
            event_bus=bus,
            language_manager=LanguageManager(),
        )

        # 1. Ambiguous candidates must clarify, not execute
        t1 = await engine.process_user_message(
            "Open Chrome",
            input_mode="voice",
            stt_transcript_candidates=["Open Chrome", "Open Code"],
        )
        assert t1.action_status == "clarification_needed"
        assert t1.error_category == "ambiguous_transcription"
        assert not executed

        # 2. Low audio quality must ask repetition, not execute
        t2 = await engine.process_user_message(
            "Open Notepad",
            input_mode="voice",
            stt_audio_quality_ok=False,
        )
        assert t2.action_status == "clarification_needed"
        assert t2.error_category == "low_audio_quality"
        assert not executed

        # 3. Ordinal select with empty session results must clarify
        t3 = await engine.process_user_message("Open the second one.", input_mode="voice")
        assert t3.action_status == "clarification_needed"
        assert not executed
    finally:
        await db.dispose()


def test_tts_path_cleaning_and_edge_hindi_single_retry() -> None:
    cleaned = clean_text_for_speech(
        "Check C:\\Users\\intel\\Documents\\resume.pdf and `npm run build` **done**!"
    )
    assert "resume.pdf" in cleaned
    assert "Users" not in cleaned
    assert "`" not in cleaned and "*" not in cleaned

    class _FlakyHindi(BaseTtsProvider):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def provider_id(self) -> str:
            return "edge_neural"

        @property
        def voice_label(self) -> str:
            return "Madhur"

        def initialize(self) -> bool:
            return True

        def is_ready(self) -> bool:
            return True

        def is_loading(self) -> bool:
            return False

        def state(self) -> ProviderState:
            return ProviderState.CONNECTED

        def synthesize_pcm(
            self, text: str, *, rate: int, volume: float, cancel_event: object | None = None
        ) -> SynthesisResult:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("transient ws drop")
            return SynthesisResult(b"\x01\x02" * 400, 16000, "edge_neural", "Madhur")

        def wait_until_ready(
            self, timeout_seconds: float, cancel_event: object | None = None
        ) -> bool:
            return True

        def list_voices(self) -> list[dict[str, str]]:
            return []

        def configure(self, **kwargs: object) -> None:
            return None

        def shutdown(self) -> None:
            return None

    class _DummyFb(BaseTtsProvider):
        @property
        def provider_id(self) -> str:
            return "sapi5"

        @property
        def voice_label(self) -> str:
            return "SAPI5"

        def initialize(self) -> bool:
            return True

        def is_ready(self) -> bool:
            return True

        def is_loading(self) -> bool:
            return False

        def state(self) -> ProviderState:
            return ProviderState.CONNECTED

        def synthesize_pcm(self, *_args: object, **_kwargs: object) -> SynthesisResult:
            return SynthesisResult(b"\x00\x00" * 200, 16000, "sapi5", "SAPI5")

        def wait_until_ready(
            self, timeout_seconds: float, cancel_event: object | None = None
        ) -> bool:
            return True

        def list_voices(self) -> list[dict[str, str]]:
            return []

        def configure(self, **kwargs: object) -> None:
            return None

        def shutdown(self) -> None:
            return None

    hindi = _FlakyHindi()
    pm = TtsProviderManager(
        primary=None, fallback=_DummyFb(), hindi_provider=hindi, preferred_provider="sapi5"
    )
    res = pm.synthesize_pcm("नमस्ते", rate=145, volume=1.0)
    assert hindi.calls == 2
    assert res.provider_id == "edge_neural"


def test_voice_manager_latency_percentiles_and_consent_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = EventBus()
    vm = VoiceManager(
        event_bus=bus,
        state_machine=AssistantStateMachine(bus),
        vosk_model_dir=Path("models/missing"),
        tts_engine=_DummyTts(),  # type: ignore[arg-type]
        defer_audio_models=True,
    )
    vm.record_turn_diagnostics(
        intent="open_desktop_app",
        target="Chrome",
        planned_action="open_app",
        execution_result="executed",
        timings={"stt_ms": 120.0, "intent_ms": 1.2, "tool_ms": 15.0, "turn_total_ms": 150.0},
    )
    vm.record_turn_diagnostics(
        intent="media_control",
        target="next",
        planned_action="media_control",
        execution_result="executed",
        timings={"stt_ms": 220.0, "turn_total_ms": 250.0},
    )
    diag = vm.diagnostics()
    assert diag["diagnostic_recording_consent"] is False
    assert (
        diag["detected_intent"] == "open_desktop_app" or diag["detected_intent"] == "media_control"
    )
    assert diag["latency_summary"]["total_turns"] == 2
    assert diag["latency_summary"]["percentiles"]["turn_total_ms"]["p50"] == 200.0
    assert diag["latency_summary"]["percentiles"]["turn_total_ms"]["p95"] >= 240.0

    # Consent defaults off; turning on then off clears audio
    settings = Settings(
        env="test",
        db_path=tmp_path / "consent.db",
        voice_auto_start=False,
        voice_defer_audio_models=True,
        auto_startup_greeting=False,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        r0 = client.get("/api/voice/diagnostics")
        assert r0.status_code == 200
        assert r0.json()["diagnostic_recording_consent"] is False

        r1 = client.post("/api/voice/diagnostic-consent", json={"enabled": True})
        assert r1.status_code == 200
        assert r1.json()["diagnostic_recording_consent"] is True

        r2 = client.post("/api/voice/diagnostic-consent", json={"enabled": False})
        assert r2.status_code == 200
        assert r2.json()["diagnostic_recording_consent"] is False

        # Task 4: Real human mic test preview verifies language/intent/safety without OS execution
        vm_live = app.state.container.voice_manager

        class _FakeStream:
            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def close(self) -> None:
                pass

        monkeypatch.setattr("voice.voice_manager.sd.RawInputStream", lambda **_: _FakeStream())
        sample_chunk = (np.ones(512, dtype=np.int16) * 800).tobytes()

        def _fake_transcribe(pcm: bytes, sr: int) -> STTResult:
            return STTResult(
                text="Jarvis, Chrome kholo.",
                raw_text="Jarvis, Chrome kholo.",
                status="ok",
                provider="groq_whisper_v3",
                model="whisper-large-v3",
                detected_language="en",
            )

        vm_live._stt.transcribe_pcm = _fake_transcribe  # type: ignore[method-assign]

        def _feed() -> None:
            time.sleep(0.05)
            for _ in range(30):
                vm_live._mic_test_queue.put_nowait(sample_chunk)

        threading.Thread(target=_feed, daemon=True).start()
        r_no_ref = client.post(
            "/api/voice/mic-test", json={"duration_seconds": 1.5, "expected_text": ""}
        )
        assert r_no_ref.status_code == 200
        d_no_ref = r_no_ref.json()
        assert d_no_ref["status"] == "ok"
        assert d_no_ref["wer"] is None and d_no_ref["cer"] is None
        assert d_no_ref["detected_language"] == "hinglish"
        assert d_no_ref["reliability"] == "high"
        assert d_no_ref["detected_intent"] == "open_desktop_app"
        assert d_no_ref["identified_target"] == "Chrome"
        assert d_no_ref["planned_action"] == "open_app"
        assert d_no_ref["safe_to_execute"] is True
        assert d_no_ref["diagnostic_audio_ready"] is False

        threading.Thread(target=_feed, daemon=True).start()
        r_with_ref = client.post(
            "/api/voice/mic-test",
            json={"duration_seconds": 1.5, "expected_text": "Jarvis, Chrome kholo."},
        )
        assert r_with_ref.status_code == 200
        d_ref = r_with_ref.json()
        assert d_ref["wer"] == 0.0 and d_ref["cer"] == 0.0
        assert d_ref["processing_ms"] >= d_ref["duration_ms"]


def test_vad_endpoint_detector_state_transitions() -> None:
    vad = SimpleNamespace(
        engine_name="fake",
        last_prob=0.1,
        speech_probability=lambda _pcm, **_kw: 0.9,
        reset=lambda: None,
    )
    cfg = VadConfig(min_speech_ms=64, short_silence_ms=128, long_silence_ms=256, post_roll_ms=32)
    det = SpeechEndpointDetector(vad, cfg)  # type: ignore[arg-type]
    frame = (np.ones(512, dtype=np.int16) * 1000).tobytes()

    for _ in range(3):
        r1: EndpointFrameResult = det.process_frame(
            frame, rms=1000.0, speech_threshold=200.0, ambient_rms=20.0
        )
    assert r1.state == "speech_detected"

    # Drop speech -> ENDPOINT_PENDING -> emits utterance cleanly
    vad.speech_probability = lambda _pcm, **_kw: 0.01  # type: ignore[assignment]
    quiet = np.zeros(512 * 2, dtype=np.int8).tobytes()
    states: list[str] = []
    emitted = None
    for _ in range(12):
        res = det.process_frame(quiet, rms=5.0, speech_threshold=200.0, ambient_rms=20.0)
        states.append(res.state)
        if res.utterance_pcm is not None:
            emitted = res.utterance_pcm
            break
    assert "endpoint_pending" in states
    assert emitted is not None


@pytest.mark.asyncio
async def test_phase10_750_utterance_evaluation_suite() -> None:
    ds = build_stabilisation_dataset()
    assert len(ds) >= 700
    summary = await run_stabilisation_evaluation()
    cats = summary["category_counts"]
    assert cats["indian_english"] >= 100
    assert cats["hindi"] >= 100
    assert cats["hinglish"] >= 100
    assert cats["code_switched"] >= 50
    assert cats["desktop_app"] >= 100
    assert cats["file_contextual"] >= 100
    assert cats["media_control"] >= 100
    assert cats["ambiguous_adversarial"] >= 50
    assert cats["noisy_interrupted"] >= 50
    assert summary["language_id_accuracy"] >= 0.99
    assert summary["intent_accuracy"] >= 0.99
    assert summary["target_extraction_accuracy"] >= 0.99
    assert summary["correct_action_execution_rate"] >= 0.99
    assert summary["false_execution_rate"] == 0.0
    assert summary["noise_rejection_rate"] == 1.0
    assert summary["error_recovery_rate"] == 1.0
