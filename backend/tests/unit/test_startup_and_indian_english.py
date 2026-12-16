"""Tests for Part A Automatic Startup Greeting and Part B Indian English ASR/Intents."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from ai_engine.intent import IntentRecognizer, IntentType
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from voice.indian_english_eval import INDIAN_ENGLISH_EVAL_DATASET, evaluate_prediction
from voice.startup_lifecycle import build_startup_greeting_text, time_of_day_greeting
from voice.vocabulary import DEFAULT_CONTEXT_VOCABULARY, VoiceVocabulary
from voice.voice_manager import VoiceManager


def test_time_of_day_and_honest_health_greeting() -> None:
    assert time_of_day_greeting(9) == "Good morning!"
    assert time_of_day_greeting(14) == "Good afternoon!"
    assert time_of_day_greeting(20) == "Good evening!"

    healthy = build_startup_greeting_text(
        groq_configured=True,
        ai_connected=True,
        audio_output_ready=True,
        tts_provider="f5_tts",
        mic_available=True,
        local_hour=9,
    )
    assert healthy.startswith("Good morning! I am JARVIS, your personal AI desktop assistant.")
    assert "All systems are initializing." in healthy
    assert "How may I assist you today?" in healthy

    degraded = build_startup_greeting_text(
        groq_configured=True,
        ai_connected=False,
        audio_output_ready=True,
        tts_provider="sapi5",
        mic_available=False,
        local_hour=19,
    )
    assert degraded.startswith("Good evening!")
    assert "All systems are initializing." not in degraded
    assert "AI cloud service is currently offline" in degraded
    assert "no active microphone input was detected" in degraded
    assert "Windows SAPI5 voice fallback" in degraded


async def test_startup_greeting_once_session_guard_and_post_listen(
    tmp_path: Path, monkeypatch
) -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)

    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.audio_output_ready = True
    fake_tts.init_error = None
    fake_tts.is_speaking = False
    fake_tts._rate = 145
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.speak.return_value = True
    fake_tts.list_voices.return_value = []

    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None

    class _FakeStream:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr("voice.voice_manager.sd.RawInputStream", lambda **_: _FakeStream())

    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path,
        tts_engine=fake_tts,
        wake_detector=fake_wake,
        auto_startup_greeting=True,
        auto_listen_after_greeting=True,
    )
    vm.bind_loop(asyncio.get_running_loop())

    async def _noop_cmd(_text: str) -> str:
        return "ok"

    vm.set_command_callback(_noop_cmd)

    res1 = vm.trigger_startup_greeting_once(
        "", session_id="launch-abc-123", auto_listen_after=True
    )
    assert res1["started"] is True
    assert res1["already_triggered"] is False

    # Same session_id or duplicate frontend reload must NEVER replay
    res2 = vm.trigger_startup_greeting_once(
        "", session_id="launch-abc-123", auto_listen_after=True
    )
    assert res2["started"] is False
    assert res2["already_triggered"] is True

    # Simulate TTS greeting completion -> automatically opens continuous microphone
    vm._handle_tts_finish(False)
    await asyncio.sleep(0.25)
    assert vm.status()["active"] is True
    assert vm.status()["voice_mode"] == "continuous"
    await vm.shutdown()


def test_startup_greeting_disabled_and_unavailable_audio_graceful(tmp_path: Path) -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)

    fake_tts = MagicMock()
    fake_tts.is_available = False
    fake_tts.audio_output_ready = False
    fake_tts.init_error = "No output audio device"
    fake_tts.is_speaking = False
    fake_tts._rate = 145
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.list_voices.return_value = []

    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path,
        tts_engine=fake_tts,
        auto_startup_greeting=False,
        auto_listen_after_greeting=False,
    )
    res_off = vm.trigger_startup_greeting_once("", session_id="s-disabled")
    assert res_off["started"] is False
    assert res_off["already_triggered"] is True
    assert fake_tts.speak.call_count == 0

    # Audio output unavailable fails gracefully without crashing
    vm2 = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path,
        tts_engine=fake_tts,
        auto_startup_greeting=True,
        auto_listen_after_greeting=False,
    )
    res_no_audio = vm2.trigger_startup_greeting_once("", session_id="s-no-audio")
    assert res_no_audio["started"] is False
    assert res_no_audio["startup_status"]["phase"] == "failed"


def test_settings_persistence_and_backend_restart_greeting_suppression(test_app) -> None:
    with TestClient(test_app) as client:
        s0 = client.get("/api/settings")
        assert s0.status_code == 200
        assert s0.json()["auto_startup_greeting"] is True

        upd = client.patch(
            "/api/settings",
            json={"auto_startup_greeting": False, "custom_vocabulary": ["NPTEL", "VTU"]},
        )
        assert upd.status_code == 200
        assert upd.json()["auto_startup_greeting"] is False
        assert "NPTEL" in upd.json()["custom_vocabulary"]

        # Re-enable and verify launch session ID prevents duplicate greeting across restart check
        client.patch("/api/settings", json={"auto_startup_greeting": True})
        test_app.state.container.voice_manager.trigger_startup_greeting_once(
            "Good morning!", session_id="electron-launch-99", auto_listen_after=False
        )
        g_dup = client.post(
            "/api/voice/startup-greeting",
            json={"session_id": "electron-launch-99", "auto_listen_after": False},
        )
        assert g_dup.status_code == 200
        assert g_dup.json()["started"] is False
        assert g_dup.json()["already_triggered"] is True


def test_vocabulary_and_indian_english_dataset_and_natural_intents() -> None:
    vocab = VoiceVocabulary()
    for required in ("RNSIT", "Bengaluru", "Karnataka", "FastAPI", "PostgreSQL", "ChatGPT"):
        assert required in DEFAULT_CONTEXT_VOCABULARY
    vocab.set_custom_terms(["Sourabh", "VTU"])
    prompt = vocab.build_whisper_prompt()
    assert "Bengaluru" in prompt and "VTU" in prompt and len(prompt) <= 580

    assert len(INDIAN_ENGLISH_EVAL_DATASET) >= 50
    sample = INDIAN_ENGLISH_EVAL_DATASET[0]
    ev = evaluate_prediction(sample, sample.text)
    assert ev["wer"] == 0.0 and ev["first_word_ok"] and ev["last_word_ok"]

    rec = IntentRecognizer()
    # Part B.10 natural command disambiguation
    r1 = rec.classify_by_rules("Open Google search for machine learning tutorial.")
    assert r1 is not None and r1.intent == IntentType.SEARCH_WEB
    assert r1.parameters["query"].lower() == "machine learning tutorial"

    r2 = rec.classify_by_rules("I want to watch a Python tutorial on YouTube.")
    assert r2 is not None and r2.intent == IntentType.YOUTUBE_PLAY
    assert "python tutorial" in r2.parameters["query"].lower()

    r3 = rec.classify_by_rules("Can you open my project folder?")
    assert r3 is not None and r3.intent == IntentType.FILE_SEARCH

    r4 = rec.classify_by_rules("Please increase the volume a little.")
    assert r4 is not None and r4.intent == IntentType.MEDIA_CONTROL
    assert r4.parameters["action"] == "volume_up"

    r5 = rec.classify_by_rules("Open my recent PDF document.")
    assert r5 is not None and r5.intent == IntentType.FILE_SEARCH
    assert r5.parameters.get("extension") == "pdf"

    r6 = rec.classify_by_rules("Please search for artificial intelligence internships.")
    assert r6 is not None and r6.intent == IntentType.SEARCH_WEB


def test_startup_greeting_starts_immediately_even_while_primary_tts_loading(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    bus = EventBus()
    sm = AssistantStateMachine(bus)

    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.audio_output_ready = True
    fake_tts.output_device_name = "Test Speakers"
    fake_tts.init_error = None
    fake_tts.is_speaking = False
    fake_tts._rate = 155
    fake_tts._volume = 1.0
    fake_tts._voice_id = "JARVIS_SHAAN"
    fake_tts.provider_status.return_value = SimpleNamespace(
        active_provider="f5_tts",
        preferred_provider="f5_tts",
        voice_profile="JARVIS_SHAAN",
        status="loading",
        detail="Loading CUDA...",
        vram_mb=None,
    )
    fake_tts.speak.return_value = True

    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path / "missing_vosk",
        tts_engine=fake_tts,
        auto_startup_greeting=True,
        auto_listen_after_greeting=False,
    )
    res = vm.trigger_startup_greeting_once("", session_id="fast-launch-1")
    assert res["started"] is True
    assert res["waiting_for_provider"] is False
    fake_tts.speak.assert_called_once()
    assert fake_tts.speak.call_args.kwargs.get("kind") == "startup_greeting"
