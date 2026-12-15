"""Unit tests for TTS viseme generation and PCM audio alignment."""

import numpy as np

from voice.text_to_speech import TextToSpeechEngine
from voice.visemes import (
    CANONICAL_VISEMES,
    align_visemes_to_pcm,
    amplitude_envelope_to_visemes,
    text_to_visemes,
    word_to_phoneme_visemes,
    word_to_visemes,
)


def test_word_to_visemes_maps_distinct_phoneme_shapes() -> None:
    frames = word_to_visemes("power", rate=185)
    visemes = [f["viseme"] for f in frames]
    assert visemes[0] == "PP"  # 'p' bilabial closure
    assert "oh" in visemes or "ou" in visemes  # 'o' / 'w' rounded
    assert all(f["duration_ms"] > 0 for f in frames)

    fast_frames = word_to_visemes("power", rate=260)
    assert sum(f["duration_ms"] for f in fast_frames) < sum(f["duration_ms"] for f in frames)


def test_all_15_canonical_visemes_are_reachable_and_punctuation_adds_pauses() -> None:
    pangram = (
        "Alpha, bravo, charlie! Delta echo foxtrot? "
        "Hotel india, papa queue sierra tango think uniform victor whisky, zero."
    )
    frames = text_to_visemes(pangram, rate=185)
    produced = {f["viseme"] for f in frames}
    missing = set(CANONICAL_VISEMES) - produced
    assert not missing, f"Missing canonical visemes: {missing}"

    # Comma and sentence stops must emit explicit longer silent pauses than bare word breaks
    sil_durations = [f["duration_ms"] for f in frames if f["viseme"] == "sil"]
    assert max(sil_durations) >= 180
    assert min(sil_durations) <= 50


def test_amplitude_envelope_fallback_and_nonalpha_pcm_alignment() -> None:
    sr = 16000
    silence = np.zeros(int(sr * 0.16), dtype=np.int16)
    t = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
    tone = (np.sin(2 * np.pi * 240 * t) * 16000).astype(np.int16)
    pcm = np.concatenate([silence, tone, silence]).tobytes()

    env_frames = amplitude_envelope_to_visemes(pcm, sample_rate=sr, frame_ms=32)
    assert env_frames[0]["viseme"] == "sil"
    assert any(f["viseme"] in ("aa", "oh") and f["jaw_open"] > 0.2 for f in env_frames)

    # Punctuation-only text safely falls back to amplitude envelope during PCM alignment
    fallback_aligned = align_visemes_to_pcm("...", pcm, sample_rate=sr, frame_ms=32)
    assert any(f["viseme"] != "sil" for f in fallback_aligned)


def test_tts_word_callback_extracts_spoken_word_and_stops_on_abort() -> None:
    captured: list[tuple[str, list[dict]]] = []
    engine = object.__new__(TextToSpeechEngine)
    engine._rate = 185
    engine._on_word = lambda w, v: captured.append((w, v))
    engine._abort_event = __import__("threading").Event()
    engine._active_chunk_text = "Hello Jarvis"

    engine._handle_engine_word("utterance", 6, 6)
    assert len(captured) == 1
    assert captured[0][0] == "Jarvis"
    assert len(captured[0][1]) > 0

    engine._abort_event.set()
    engine._handle_engine_word("utterance", 0, 5)
    assert len(captured) == 1


def test_align_visemes_to_pcm_tracks_voiced_vs_silent_intervals() -> None:
    sr = 16000
    silence = np.zeros(int(sr * 0.16), dtype=np.int16)
    t = np.linspace(0, 0.32, int(sr * 0.32), endpoint=False)
    tone = (np.sin(2 * np.pi * 220 * t) * 14000).astype(np.int16)
    pcm = np.concatenate([silence, tone, silence]).tobytes()

    frames = align_visemes_to_pcm("Hello mama fox", pcm, sample_rate=sr, frame_ms=32)
    assert len(frames) >= 18
    # Leading and trailing silence must remain sil / jaw_open == 0
    assert frames[0]["viseme"] == "sil"
    assert frames[0]["jaw_open"] == 0.0
    assert frames[-1]["viseme"] == "sil"
    assert frames[-1]["jaw_open"] == 0.0
    # Middle voiced region must produce non-silent visemes
    mid_visemes = {f["viseme"] for f in frames[6:-6]}
    assert mid_visemes - {"sil"}


def test_g2p_phonetic_lexicon_and_vosk_forced_alignment(monkeypatch) -> None:
    import json

    # Silent letters & irregular pronunciations resolve phonetically, not orthographically
    assert word_to_phoneme_visemes("know")[0] == "nn"
    assert word_to_phoneme_visemes("phone")[0] == "FF"
    assert word_to_phoneme_visemes("one")[0] == "ou"
    assert word_to_phoneme_visemes("jarvis")[0] == "CH"

    class _FakeRec:
        def __init__(self, *_a, **_k) -> None:
            pass

        def SetWords(self, _flag: bool) -> None:
            pass

        def AcceptWaveform(self, _pcm: bytes) -> bool:
            return True

        def FinalResult(self) -> str:
            return json.dumps(
                {
                    "result": [
                        {"word": "hello", "start": 0.16, "end": 0.38, "conf": 1.0},
                        {"word": "jarvis", "start": 0.45, "end": 0.72, "conf": 1.0},
                    ]
                }
            )

    monkeypatch.setattr("vosk.KaldiRecognizer", _FakeRec)
    sr = 16000
    silence1 = np.zeros(int(sr * 0.16), dtype=np.int16)
    t = np.linspace(0, 0.56, int(sr * 0.56), endpoint=False)
    tone = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16)
    pcm = np.concatenate([silence1, tone, silence1]).tobytes()

    aligned = align_visemes_to_pcm(
        "hello jarvis",
        pcm,
        sample_rate=sr,
        frame_ms=32,
        vosk_model=object(),
    )
    assert len(aligned) >= 24
    # Before word start (0..160ms -> frames 0..4) and pause gap -> silence
    assert aligned[0]["viseme"] == "sil"
    assert aligned[12]["viseme"] == "sil"
    # During "jarvis" window (450..720ms) -> non-silent phonemes
    jarvis_window = {f["viseme"] for f in aligned[15:22]}
    assert jarvis_window - {"sil"}
    assert "start_ms" in aligned[0] and "end_ms" in aligned[0]


def test_mms_fa_char_spans_forced_alignment() -> None:
    sr = 16000
    silence = np.zeros(int(sr * 0.16), dtype=np.int16)
    t = np.linspace(0, 0.56, int(sr * 0.56), endpoint=False)
    tone = (np.sin(2 * np.pi * 220 * t) * 14000).astype(np.int16)
    pcm = np.concatenate([silence, tone, silence]).tobytes()

    char_spans = [
        {"word": "ma", "chars": [{"s": 160, "e": 220}, {"s": 220, "e": 300}]},
        {"word": "po", "chars": [{"s": 480, "e": 540}, {"s": 540, "e": 640}]},
    ]
    frames = align_visemes_to_pcm(
        "ma po",
        pcm,
        sample_rate=sr,
        frame_ms=32,
        char_spans=char_spans,
    )
    assert len(frames) >= 24
    # Frame at ~176ms ('m') -> PP; ~240ms ('a') -> aa; ~384ms gap -> sil; ~560ms ('o') -> oh
    assert frames[0]["viseme"] == "sil"
    assert frames[5]["viseme"] == "PP"
    assert frames[7]["viseme"] == "aa"
    assert frames[12]["viseme"] == "sil"
    assert frames[17]["viseme"] == "oh"


