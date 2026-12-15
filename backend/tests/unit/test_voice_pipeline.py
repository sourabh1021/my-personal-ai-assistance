"""Unit tests for voice cleaning, interruption, calibration, wake word, and VoiceManager."""

import asyncio
import time
from pathlib import Path
from unittest.mock import MagicMock

import speech_recognition as sr

from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine
from voice.interruption import InterruptionCoordinator
from voice.speech_to_text import SpeechToTextEngine, STTResult, calibrate_threshold, compute_rms
from voice.text_to_speech import clean_text_for_speech, split_into_speech_chunks
from voice.voice_manager import VoiceManager
from voice.wake_word import VoskWakeWordDetector


def test_tts_markdown_and_url_cleaning() -> None:
    raw = (
        "## Answer\nCheck [this link](https://example.com) and https://foo.bar/test.\n"
        "Here is **bold** and `code`.\n```python\nprint(1)\n```"
    )
    cleaned = clean_text_for_speech(raw)
    assert "https://" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "this link" in cleaned

    chunks = split_into_speech_chunks("First sentence. Second sentence! Third?")
    assert chunks == ["First sentence.", "Second sentence!", "Third?"]


def test_interruption_coordinator_stop_wait_cancel_and_dedup() -> None:
    coord = InterruptionCoordinator(
        dedup_window_seconds=2.0,
        barge_in_frames_required=3,
        tts_echo_guard_seconds=0.1,
    )
    assert coord.classify_phrase("Stop speaking!") == "stop"
    assert coord.classify_phrase("Wait") == "wait"
    assert coord.classify_phrase("Cancel.") == "cancel"
    assert coord.classify_phrase("Open Notepad") == "command"

    assert coord.is_duplicate("Open Notepad", now=10.0) is False
    assert coord.is_duplicate("open notepad", now=10.5) is True
    assert coord.is_duplicate("open notepad", now=12.5) is False

    coord.mark_tts_started(now=20.0)
    assert coord.check_barge_in(2000.0, 300.0, now=20.05) is False
    assert coord.check_barge_in(2000.0, 300.0, now=20.2) is False
    assert coord.check_barge_in(2000.0, 300.0, now=20.3) is False
    assert coord.check_barge_in(2000.0, 300.0, now=20.4) is True


def test_ambient_calibration_and_rms() -> None:
    quiet = b"\x10\x00" * 512
    loud = b"\x00\x10" * 512
    assert compute_rms(loud) > compute_rms(quiet)
    ambient, threshold = calibrate_threshold([quiet, quiet, quiet], sensitivity=0.5)
    assert threshold > ambient


def test_stt_handles_unknown_speech_and_network_errors() -> None:
    stt = SpeechToTextEngine()
    stt._recognizer.recognize_google = MagicMock(side_effect=sr.UnknownValueError())
    res_unknown = stt.transcribe_pcm(b"\x01\x00" * 1024)
    assert res_unknown.status == "unknown_speech"
    assert res_unknown.text == ""

    stt._recognizer.recognize_google = MagicMock(side_effect=sr.RequestError("offline"))
    res_net = stt.transcribe_pcm(b"\x01\x00" * 1024)
    assert res_net.status == "network_error"

    # Quiet laptop speech is gain-normalized mildly (max 4x) without boosting noise/silence
    dead_silence = b"\x02\x00" * 128
    assert SpeechToTextEngine._normalize_pcm(dead_silence) == dead_silence
    soft_speech = b"\x58\x02" * 128  # sample amplitude 600 -> 4x = 2400
    boosted = __import__("numpy").frombuffer(
        SpeechToTextEngine._normalize_pcm(soft_speech), dtype=__import__("numpy").int16
    )
    assert 2000 <= int(boosted.max()) <= 2500

    # Groq Whisper primary fast path + graceful fallback on client failure
    stt._groq_client = MagicMock()
    stt._groq_client.audio.transcriptions.create.return_value = MagicMock(text="Open YouTube")
    res_wh = stt.transcribe_pcm(soft_speech, 16000)
    assert res_wh.status == "ok"
    assert res_wh.provider == "groq_whisper_v3"
    assert res_wh.model == "whisper-large-v3"
    assert res_wh.text == "Open YouTube"

    stt._groq_client.audio.transcriptions.create.side_effect = RuntimeError("timeout")
    stt._recognizer.recognize_google = MagicMock(
        return_value={"alternative": [{"transcript": "fallback text", "confidence": 0.9}]}
    )
    res_fb = stt.transcribe_pcm(soft_speech, 16000)
    assert res_fb.status == "ok"
    assert res_fb.provider == "google_speech_recognition"
    assert res_fb.text == "fallback text"


def test_vosk_wake_detector_reports_missing_model_cleanly(tmp_path: Path) -> None:
    detector = VoskWakeWordDetector(tmp_path / "missing_model", wake_word="jarvis")
    assert detector.is_ready is False
    assert detector.init_error is not None
    assert detector.process_pcm(b"\x00\x00" * 512) is False


async def test_voice_manager_wake_continuous_and_shutdown(tmp_path: Path, monkeypatch) -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)

    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.init_error = None
    fake_tts.is_speaking = False
    fake_tts._rate = 185
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.speak.return_value = True
    fake_tts.list_voices.return_value = []

    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None
    fake_wake.process_pcm.side_effect = [True, False, False]

    fake_stt = MagicMock()
    fake_stt.transcribe_pcm.return_value = STTResult(
        text="What time is it?", status="ok", provider="mock"
    )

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
        stt_engine=fake_stt,
        wake_detector=fake_wake,
        conversation_timeout=2.0,
    )
    handled_commands: list[str] = []

    async def on_cmd(text: str) -> str:
        handled_commands.append(text)
        return "It is 11:15 PM."

    vm.set_command_callback(on_cmd)
    loop = asyncio.get_running_loop()
    status = vm.start(loop, continuous=False)
    assert status["active"] is True
    assert status["microphone_ready"] is True

    # Feed calibration frames, wait for calibration, trigger wake word, then send utterance
    quiet = b"\x05\x00" * 512
    loud = b"\x00\x20" * 512
    for _ in range(4):
        vm._audio_queue.put_nowait(quiet)
    await asyncio.sleep(0.85)  # allow ambient noise calibration to finish

    vm._audio_queue.put_nowait(quiet)  # triggers fake_wake -> True ("Yes, I am listening.")
    await asyncio.sleep(0.35)  # allow wake response + queue clear

    for _ in range(4):
        vm._audio_queue.put_nowait(loud)
    for _ in range(15):
        vm._audio_queue.put_nowait(quiet)

    deadline = time.monotonic() + 3.0
    while not handled_commands and time.monotonic() < deadline:
        await asyncio.sleep(0.05)

    assert handled_commands == ["What time is it?"]
    fake_tts.speak.assert_any_call("Yes, I am listening.", wait=True)

    await vm.shutdown()
    assert vm.status()["active"] is False
    assert vm._worker_thread is None


async def test_wake_word_loop_preserves_speaking_state_during_tts(
    tmp_path: Path, monkeypatch
) -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)
    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.init_error = None
    fake_tts.is_speaking = True
    fake_tts._rate = 185
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.list_voices.return_value = []

    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None
    fake_wake.process_pcm.return_value = False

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
    )
    vm.start(asyncio.get_running_loop(), continuous=False)
    await asyncio.sleep(0.75)  # ambient calibration finishes
    await sm.transition(AssistantState.SPEAKING, reason="tts.started", force=True)

    quiet = b"\x02\x00" * 512
    for _ in range(5):
        vm._audio_queue.put_nowait(quiet)
    await asyncio.sleep(0.25)

    # Wake-word loop must NOT overwrite SPEAKING with IDLE while audio plays
    assert sm.state == AssistantState.SPEAKING
    await vm.shutdown()


def test_interruption_adapts_to_speaker_echo_and_triggers_barge_in() -> None:
    coord = InterruptionCoordinator(
        barge_in_frames_required=3,
        tts_echo_guard_seconds=0.40,
    )
    coord.mark_tts_started(now=100.0)

    # Calibrate echo ratio during the initial audio guard window (~0.75 mic/tts gain)
    for dt in (0.05, 0.15, 0.25):
        assert (
            coord.check_barge_in(
                4500.0, 260.0, now=100.0 + dt, tts_output_rms=6000.0
            )
            is False
        )

    # After guard passes, normal louder TTS echo (~6000 mic for 8000 TTS) must NOT self-interrupt
    for dt in (0.50, 0.56, 0.62, 0.68):
        assert (
            coord.check_barge_in(
                6000.0, 260.0, now=100.0 + dt, tts_output_rms=8000.0
            )
            is False
        )

    # Sustained user speech exceeding the adaptive echo ceiling triggers real barge-in
    assert coord.check_barge_in(13000.0, 260.0, now=100.75, tts_output_rms=8000.0) is False
    assert coord.check_barge_in(13000.0, 260.0, now=100.81, tts_output_rms=8000.0) is False
    assert coord.check_barge_in(13000.0, 260.0, now=100.87, tts_output_rms=8000.0) is True


async def test_wake_word_resets_and_drains_echo_after_tts_finishes(
    tmp_path: Path, monkeypatch
) -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)
    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.init_error = None
    fake_tts.is_speaking = True
    fake_tts.current_output_rms = 0.0
    fake_tts._rate = 185
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.list_voices.return_value = []

    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None
    fake_wake.process_pcm.return_value = False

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
    )
    vm.start(asyncio.get_running_loop(), continuous=False)
    await asyncio.sleep(1.0)

    quiet = b"\x02\x00" * 512
    # Feed a frame while speaking to arm was_tts_speaking, then put another stale frame
    vm._audio_queue.put_nowait(quiet)
    await asyncio.sleep(0.25)
    vm._audio_queue.put_nowait(quiet)
    fake_tts.is_speaking = False

    await asyncio.sleep(0.65)
    assert fake_wake.reset.call_count >= 1
    assert fake_wake.process_pcm.call_count == 0
    await vm.shutdown()


def test_startup_lifecycle_tracker_milestones() -> None:
    from voice.startup_lifecycle import MILESTONE_ORDER, StartupLifecycleTracker

    tracker = StartupLifecycleTracker()
    snap0 = tracker.snapshot()
    assert snap0["phase"] == "initializing"
    assert snap0["missing"] == list(MILESTONE_ORDER[1:])

    tracker.set_output_device("Speakers (Realtek(R) Audio)")
    for step in MILESTONE_ORDER[:6]:
        tracker.mark(step, detail=f"{step} ok")
    assert tracker.snapshot()["phase"] == "initializing"

    tracker.mark("greeting_requested", detail="intro")
    assert tracker.snapshot()["phase"] == "requested"

    tracker.mark("first_chunk_generated", detail="synth")
    assert tracker.snapshot()["phase"] == "synthesizing"
    tracker.mark("first_chunk_submitted", detail="out")
    tracker.mark("actual_playback_started", detail="playing")
    assert tracker.snapshot()["phase"] == "playing"
    tracker.mark("greeting_finished", detail="done")

    final_snap = tracker.snapshot()
    assert final_snap["phase"] == "completed"
    assert final_snap["missing"] == []
    assert "Realtek" in final_snap["audio_output_device"]


def test_voice_manager_4ch_array_downmix_and_click_rejection(tmp_path: Path) -> None:
    import numpy as np

    bus = EventBus()
    sm = AssistantStateMachine(bus)
    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.init_error = None
    fake_tts.is_speaking = False
    fake_tts._rate = 145
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.list_voices.return_value = []

    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None

    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path,
        tts_engine=fake_tts,
        wake_detector=fake_wake,
    )

    # Simulate 4-ch 44.1 kHz mic array: ch0/ch1 carry voice (~3000), ch2/ch3 dead (0)
    vm._stream_samplerate = 44100
    vm._stream_channels = 4
    n_native = 2048  # ~46ms so at least one 512-sample 16 kHz block emits
    t = np.arange(n_native, dtype=np.float32)
    sine = (np.sin(2.0 * np.pi * 400.0 * t / 44100.0) * 3000.0).astype(np.int16)
    interleaved = np.zeros((n_native, 4), dtype=np.int16)
    interleaved[:, 0] = sine
    interleaved[:, 1] = sine
    chunks = vm._downmix_and_resample(interleaved.tobytes())
    assert len(chunks) >= 1
    out_rms = compute_rms(chunks[0])
    # Must preserve real amplitude (> 1800 RMS) rather than getting diluted by dead channels
    assert out_rms > 1800.0

    # Single brief click (< threshold * 1.45) followed by silence must NOT trigger capture
    vm._ambient_rms = 80.0
    vm._speech_threshold = 380.0
    click_sample = np.full(512, 430, dtype=np.int16).tobytes()
    quiet = np.full(512, 20, dtype=np.int16).tobytes()
    vm._audio_queue.put_nowait(click_sample)
    for _ in range(4):
        vm._audio_queue.put_nowait(quiet)
    captured = vm._capture_utterance(idle_timeout=0.35)
    assert captured is None


def test_sinc_resample_snr_english_guard_and_diagnostic_audio(tmp_path: Path) -> None:
    import numpy as np

    from voice.speech_to_text import SpeechToTextEngine, sinc_resample_mono

    # Verify continuous windowed-sinc preserves >45 dB SNR on 44.1 kHz -> 16 kHz tone
    sr_in, sr_out = 44100, 16000
    t = np.arange(sr_in, dtype=np.float64) / sr_in
    sig = np.sin(2.0 * np.pi * 1000.0 * t) * 10000.0
    y = sinc_resample_mono(sig, sr_in, sr_out)
    t_out = np.arange(len(y), dtype=np.float64) / sr_out
    ref = np.sin(2.0 * np.pi * 1000.0 * t_out) * 10000.0
    snr_db = 10.0 * float(
        np.log10(np.sum(ref[32:-32] ** 2) / np.sum((y[32:-32] - ref[32:-32]) ** 2))
    )
    assert snr_db > 45.0

    # Cross-script & short diacritic noise hallucinations rejected; normal English + surrogates safe
    from voice.text_to_speech import clean_text_for_speech

    assert SpeechToTextEngine._is_plausible_english_transcript("Lies вам.") is False
    assert SpeechToTextEngine._is_plausible_english_transcript("Léan eso.") is False
    assert SpeechToTextEngine._is_plausible_english_transcript("Pósmusik.") is False
    assert SpeechToTextEngine._is_plausible_english_transcript("Hello Jarvis, how are you?") is True
    assert clean_text_for_speech("Hello \udc9d 🎧 world") == "Hello world"

    # Native 4-ch DSP upgrade computes per-channel RMS, stores temporary WAV, and wipes cleanly
    bus = EventBus()
    sm = AssistantStateMachine(bus)
    fake_tts = MagicMock()
    fake_tts.is_available = True
    fake_tts.init_error = None
    fake_tts.is_speaking = False
    fake_tts._rate = 145
    fake_tts._volume = 1.0
    fake_tts._voice_id = ""
    fake_tts.list_voices.return_value = []
    fake_wake = MagicMock()
    fake_wake.wake_word = "jarvis"
    fake_wake.is_ready = True
    fake_wake.model = None
    fake_wake.init_error = None

    vm = VoiceManager(
        event_bus=bus,
        state_machine=sm,
        vosk_model_dir=tmp_path,
        tts_engine=fake_tts,
        wake_detector=fake_wake,
    )
    vm._stream_samplerate = 44100
    vm._stream_channels = 4
    n_s = 22050  # 0.5s
    t_s = np.arange(n_s, dtype=np.float32) / 44100.0
    arr = np.zeros((n_s, 4), dtype=np.int16)
    tone = (np.sin(2.0 * np.pi * 600.0 * t_s) * 2000.0).astype(np.int16)
    arr[:, 0] = tone
    arr[:, 1] = tone
    hq_pcm, metrics = vm._build_hq_pcm_from_native(
        [arr], b"", vad_start_ms=0.0, vad_end_ms=500.0
    )
    assert len(hq_pcm) > 0
    assert len(metrics["per_channel_rms"]) == 4
    assert metrics["per_channel_rms"][0] > 1200.0
    assert metrics["per_channel_rms"][2] == 0.0
    assert metrics["resampling_quality"] == "kaiser_windowed_sinc_58db"
    assert vm.get_diagnostic_audio() is not None
    assert vm.clear_diagnostic_audio()["cleared"] is True
    assert vm.get_diagnostic_audio() is None


def test_complete_spoken_explanation_and_numbered_list_preservation() -> None:
    from ai_engine.response_generator import ResponseGenerator
    from ai_engine.tool_registry import ToolOutput
    from voice.text_to_speech import coalesce_speech_chunks

    long_explanation = (
        "## Artificial Intelligence Overview\n"
        "1. **Machine learning** allows computers to learn patterns from historical data.\n"
        "2. **Neural networks** model complex relationships across layers.\n"
        + "This detailed explanation includes numerous practical real-world examples. " * 14
    )
    chunks = coalesce_speech_chunks(split_into_speech_chunks(long_explanation))
    joined = " ".join(chunks)
    # Numbered lists are kept attached to their steps instead of splitting into bare "1."
    assert "1: Machine learning" in joined
    assert "2: Neural networks" in joined
    # Zero silent cutoff on long multi-paragraph explanations
    assert len(joined) > 950

    gen = ResponseGenerator()
    spoken = gen.to_spoken_summary(
        "image_analyze",
        ToolOutput(success=True, message=long_explanation, data={}),
    )
    assert len(spoken) > 950
    assert spoken.endswith("examples.")



