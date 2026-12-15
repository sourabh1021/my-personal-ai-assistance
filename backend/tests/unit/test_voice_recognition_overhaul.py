"""Phase 9 Voice Recognition Overhaul regression tests (VAD, hybrid ASR, gate, calibration)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ai_engine.intent import IntentRecognizer
from core.events import EventBus
from core.state_machine import AssistantStateMachine
from voice.evaluation import DEFAULT_EVALUATION_DATASET, compute_wer_cer
from voice.speech_to_text import SpeechToTextEngine, highpass_80hz
from voice.transcript_gate import UNCERTAIN_REPEAT_PROMPT, TranscriptQualityGate
from voice.vad import DEFAULT_VAD_MODEL_PATH, SileroVadDetector, SpeechEndpointDetector, VadConfig
from voice.voice_manager import VoiceManager


def test_silero_vad_loads_and_endpoints_noise_vs_pauses() -> None:
    vad = SileroVadDetector(model_path=DEFAULT_VAD_MODEL_PATH, sample_rate=16000)
    assert vad.engine_name == "silero_onnx"
    silence_frame = np.zeros(512, dtype=np.int16).tobytes()
    prob_sil = vad.speech_probability(silence_frame, rms=0.0)
    assert prob_sil < 0.2

    # DSP fallback test: verifies transient burst rejection & long pause tolerance
    dsp_vad = SileroVadDetector(model_path=Path("missing_silero.onnx"), sample_rate=16000)
    assert dsp_vad.engine_name == "dsp_fallback"
    cfg = VadConfig(
        pre_roll_ms=160,
        post_roll_ms=128,
        min_speech_ms=128,
        short_silence_ms=320,
        long_silence_ms=640,
        long_speech_switch_ms=256,
    )
    detector = SpeechEndpointDetector(dsp_vad, cfg)
    loud_frame = (np.sin(2.0 * np.pi * 300.0 * np.arange(512) / 16000.0) * 3500.0).astype(
        np.int16
    ).tobytes()
    quiet_frame = np.full(512, 10, dtype=np.int16).tobytes()

    # Feed sustained speech (12 frames = 384 ms) + brief natural pause (12 frames = 384 ms)
    for _ in range(12):
        res = detector.process_frame(
            loud_frame, rms=2400.0, speech_threshold=350.0, ambient_rms=80.0
        )
        assert res.utterance_pcm is None
    for _ in range(12):
        # 12 frames = 384 ms < 640 ms long_silence -> must NOT cut off during natural pause
        res = detector.process_frame(
            quiet_frame, rms=10.0, speech_threshold=350.0, ambient_rms=80.0
        )
        assert res.utterance_pcm is None
    # Resume speech then finish with >640 ms silence -> emits complete combined utterance
    for _ in range(4):
        detector.process_frame(loud_frame, rms=2400.0, speech_threshold=350.0, ambient_rms=80.0)
    final_res = None
    for _ in range(25):
        out = detector.process_frame(
            quiet_frame, rms=10.0, speech_threshold=350.0, ambient_rms=80.0
        )
        if out.utterance_pcm is not None:
            final_res = out
            break
    assert final_res is not None
    assert len(final_res.utterance_pcm or b"") >= 30 * 512 * 2


def test_transcript_quality_gate_commands_noise_echo_and_rate() -> None:
    gate = TranscriptQualityGate(echo_window_seconds=5.0)
    gate.record_spoken_tts("Opening YouTube and playing your music right now.", now=100.0)

    # Legitimate short commands must ALWAYS pass cleanly
    for cmd in ("Hi", "No", "Stop", "Yes", "Open Chrome"):
        dec = gate.evaluate(cmd, audio_duration_ms=420.0, audio_rms=550.0, now=101.0)
        assert dec.accepted is True, f"Short command rejected: {cmd}"

    # Reject speaker TTS echo bleed
    echo_dec = gate.evaluate(
        "Opening YouTube and playing music right now",
        audio_duration_ms=1400.0,
        audio_rms=450.0,
        now=101.5,
    )
    assert echo_dec.accepted is False
    assert echo_dec.reason == "speaker_tts_echo"

    # Reject hallucinations, repetitions, impossible word rates, and high no_speech_prob
    assert gate.evaluate("Thank you for watching.", audio_duration_ms=800.0).accepted is False
    assert gate.evaluate("play play play play", audio_duration_ms=900.0).uncertain is True
    assert gate.evaluate(
        "one two three four five six seven", audio_duration_ms=250.0
    ).uncertain is True
    assert (
        gate.evaluate(
            "Mumbled random words", no_speech_prob=0.85, audio_duration_ms=600.0
        ).uncertain
        is True
    )
    assert UNCERTAIN_REPEAT_PROMPT == "Sorry, I didn't catch that. Could you please repeat?"


def test_hybrid_asr_escalates_only_when_uncertain() -> None:
    stt = SpeechToTextEngine(
        primary_model="whisper-large-v3",
        secondary_model="whisper-large-v3-turbo",
    )
    calls: list[str] = []

    stage = 1

    def _mock_create(**kwargs):
        calls.append(kwargs["model"])
        if stage == 1:
            return SimpleNamespace(
                text="Open Chrome",
                segments=[{"avg_logprob": -0.22, "no_speech_prob": 0.01, "compression_ratio": 1.0}],
            )
        # Stage 2: uncertain primary (-0.95 logprob) triggers escalation to secondary
        if kwargs["model"] == "whisper-large-v3":
            return SimpleNamespace(
                text="Chair GPT",
                segments=[{"avg_logprob": -0.95, "no_speech_prob": 0.15, "compression_ratio": 1.0}],
            )
        return SimpleNamespace(
            text="ChatGPT",
            segments=[{"avg_logprob": -0.18, "no_speech_prob": 0.01, "compression_ratio": 1.0}],
        )

    stt._groq_client = MagicMock()
    stt._groq_client.audio.transcriptions.create.side_effect = _mock_create
    pcm = (np.sin(2.0 * np.pi * 400.0 * np.arange(8000) / 16000.0) * 3000.0).astype(
        np.int16
    ).tobytes()

    res_confident = stt.transcribe_pcm(pcm, 16000)
    assert res_confident.status == "ok"
    assert res_confident.text == "Open Chrome"
    assert res_confident.escalated is False
    assert calls == ["whisper-large-v3"]  # Confident turn: zero wasted secondary API calls

    calls.clear()
    stage = 2
    res_escalated = stt.transcribe_pcm(pcm, 16000)
    assert res_escalated.status == "ok"
    assert res_escalated.text == "ChatGPT"
    assert res_escalated.escalated is True
    assert calls == ["whisper-large-v3", "whisper-large-v3-turbo"]


def test_dominant_channel_avoids_clipping_and_percentile_norm_boosts_quiet_voice(
    tmp_path: Path,
) -> None:
    # Single plosive spike >= 7500 must NOT disable gain normalization for quiet AC voice
    t_sig = np.arange(2000, dtype=np.float32) / 16000.0
    arr = (np.sin(2.0 * np.pi * 350.0 * t_sig) * 520.0).astype(np.int16)
    arr[500] = 12000  # isolated spike
    hp = highpass_80hz(arr.tobytes(), 16000)
    norm = SpeechToTextEngine._normalize_pcm(hp)
    norm_arr = np.frombuffer(norm, dtype=np.int16)
    # 99.5th percentile is still quiet (~520), so body receives gentle conservative boost
    assert float(np.sqrt(np.mean(norm_arr[:400].astype(np.float32) ** 2))) > 600.0

    # Dominant clean channel selection skips clipping channel 0 and picks clean channel 1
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
    multi = np.zeros((1000, 4), dtype=np.int16)
    multi[:, 0] = 32760  # clipping faulty mic channel
    multi[:, 1] = 2400   # clean voice channel
    selected, _rms = vm._select_active_channels(multi.astype(np.float32))
    assert float(np.max(np.abs(selected))) < 5000.0


def test_evaluation_dataset_wer_cer_and_any_song_intent() -> None:
    short_cnt = sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "short")
    med_cnt = sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "medium")
    long_cnt = sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "long")
    assert short_cnt >= 30
    assert med_cnt >= 20
    assert long_cnt >= 10

    wer_exact, cer_exact = compute_wer_cer("Open Chrome", "open chrome.")
    assert wer_exact == 0.0 and cer_exact == 0.0
    wer_err, cer_err = compute_wer_cer("ChatGPT who is Prime Minister", "Chair GPT who is")
    assert wer_err > 0.3 and cer_err > 0.2

    # Verify previously failing log phrase "Play any song." produces strict QueryInput args only
    from ai_engine.planner import ActionPlanner
    from ai_engine.tool_registry import ToolRegistry
    from security.audit_log import AuditLogger
    from security.permissions import PermissionManager

    rec = IntentRecognizer()
    intent_res = rec.classify_by_rules("Play any song.")
    assert intent_res is not None
    assert intent_res.parameters == {"query": "popular trending song", "any_song": True}
    reg = ToolRegistry(PermissionManager(), AuditLogger(None))  # type: ignore[arg-type]
    from ai_engine.tool_registry import QueryInput, ToolDefinition
    from security.permissions import RiskLevel

    reg.register(
        ToolDefinition(
            name="youtube_play",
            description="Play on YouTube",
            risk_level=RiskLevel.LOW,
            input_schema=QueryInput,
            handler=lambda _a: None,  # type: ignore[arg-type, return-value]
            implemented=True,
        )
    )
    plan = ActionPlanner(reg).build_plan(intent_res)
    assert plan.actions[0].arguments == {"query": "popular trending song"}


def test_calibration_and_mic_test_prompt_comparison(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time as _t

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
    fake_stt = MagicMock()
    fake_stt.primary_model = "whisper-large-v3"
    fake_stt.quality_gate = TranscriptQualityGate()
    fake_stt.transcribe_pcm.return_value = SimpleNamespace(
        text="Open Chrome",
        raw_text="Open Chrome",
        status="ok",
        provider="groq_whisper_v3",
        model="whisper-large-v3",
        error=None,
        confidence=0.92,
        escalated=False,
        avg_logprob=-0.16,
        no_speech_prob=0.01,
        gate_reason="ok",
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
    )
    ambient_frame = np.full(512, 40, dtype=np.int16).tobytes()
    speech_frame = np.full(512, 1600, dtype=np.int16).tobytes()

    def _feed_cal() -> None:
        _t.sleep(0.05)
        for _ in range(25):
            vm._mic_test_queue.put_nowait(ambient_frame)
        _t.sleep(0.55)
        for _ in range(45):
            vm._mic_test_queue.put_nowait(speech_frame)

    t = threading.Thread(target=_feed_cal, daemon=True)
    t.start()
    cal = vm.calibrate_microphone(ambient_seconds=0.5, speech_seconds=1.0)
    assert cal["status"] == "ok"
    assert cal["estimated_snr_db"] > 20.0
    assert cal["clipping_detected"] is False
    assert cal["recommended_threshold"] > cal["ambient_rms"]

    # Prompt comparison test computes WER cleanly
    def _feed_test() -> None:
        _t.sleep(0.05)
        for _ in range(55):
            vm._mic_test_queue.put_nowait(speech_frame)

    t2 = threading.Thread(target=_feed_test, daemon=True)
    t2.start()
    res = vm.run_mic_test(duration_seconds=1.5, expected_text="Open Chrome")
    assert res["status"] == "ok"
    assert res["transcript"] == "Open Chrome"
    assert res["wer"] == 0.0
    assert res["stt_model"] == "whisper-large-v3"
