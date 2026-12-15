"""Speech recognition evaluation suite: WER/CER metrics and reproducible test dataset."""

from __future__ import annotations

import json
import re
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_for_eval(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^\w\s']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Return `(wer, cer)` using normalized token and character Levenshtein distance."""
    ref_norm = _normalize_for_eval(reference)
    hyp_norm = _normalize_for_eval(hypothesis)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    if not ref_words:
        wer = 0.0 if not hyp_words else 1.0
    else:
        wer = round(_levenshtein(ref_words, hyp_words) / float(len(ref_words)), 4)

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    if not ref_chars:
        cer = 0.0 if not hyp_chars else 1.0
    else:
        cer = round(_levenshtein(ref_chars, hyp_chars) / float(len(ref_chars)), 4)

    return wer, cer


@dataclass(frozen=True, slots=True)
class EvalSample:
    """Single reference sample in the evaluation dataset."""

    sample_id: str
    bucket: str  # 'short' | 'medium' | 'long'
    category: str
    text: str


DEFAULT_EVALUATION_DATASET: list[EvalSample] = [
    # --- 32 Short Utterances ---
    EvalSample("short_01", "short", "greeting", "Hello"),
    EvalSample("short_02", "short", "greeting", "Hi Jarvis"),
    EvalSample("short_03", "short", "greeting", "Good morning"),
    EvalSample("short_04", "short", "polite", "Thank you"),
    EvalSample("short_05", "short", "polite", "Thanks"),
    EvalSample("short_06", "short", "confirm", "Yes"),
    EvalSample("short_07", "short", "confirm", "No"),
    EvalSample("short_08", "short", "control", "Stop"),
    EvalSample("short_09", "short", "control", "Cancel"),
    EvalSample("short_10", "short", "control", "Wait"),
    EvalSample("short_11", "short", "command", "Open Chrome"),
    EvalSample("short_12", "short", "command", "Open Notepad"),
    EvalSample("short_13", "short", "command", "Open Calculator"),
    EvalSample("short_14", "short", "command", "Open YouTube"),
    EvalSample("short_15", "short", "command", "Open GitHub"),
    EvalSample("short_16", "short", "command", "Open Gmail"),
    EvalSample("short_17", "short", "command", "Open ChatGPT"),
    EvalSample("short_18", "short", "command", "Pause music"),
    EvalSample("short_19", "short", "command", "Resume video"),
    EvalSample("short_20", "short", "command", "Next track"),
    EvalSample("short_21", "short", "command", "Mute volume"),
    EvalSample("short_22", "short", "command", "Unmute audio"),
    EvalSample("short_23", "short", "command", "Volume up"),
    EvalSample("short_24", "short", "command", "Take a screenshot"),
    EvalSample("short_25", "short", "command", "Read my screen"),
    EvalSample("short_26", "short", "command", "Start webcam"),
    EvalSample("short_27", "short", "command", "Stop webcam"),
    EvalSample("short_28", "short", "info", "What time is it?"),
    EvalSample("short_29", "short", "info", "Today's date"),
    EvalSample("short_30", "short", "command", "Open VS Code"),
    EvalSample("short_31", "short", "command", "Play any song"),
    EvalSample("short_32", "short", "greeting", "How are you?"),
    # --- 22 Medium-Length Sentences ---
    EvalSample(
        "med_01", "medium", "indian_english_entity",
        "ChatGPT who is the Prime Minister of India?",
    ),
    EvalSample(
        "med_02", "medium", "indian_english_song",
        "Play Saiyaara song on YouTube right now.",
    ),
    EvalSample(
        "med_03", "medium", "college_vocab",
        "Open my semester timetable and college attendance sheet.",
    ),
    EvalSample(
        "med_04", "medium", "college_vocab",
        "Search my resume PDF in the Documents folder.",
    ),
    EvalSample(
        "med_05", "medium", "tech_terms",
        "Explain FastAPI dependency injection and async locks.",
    ),
    EvalSample(
        "med_06", "medium", "tech_terms",
        "Compare SQLite and PostgreSQL for desktop applications.",
    ),
    EvalSample(
        "med_07", "medium", "numbers_dates",
        "Remind me on December 15, 2026 at 6:30 PM to submit the assignment.",
    ),
    EvalSample(
        "med_08", "medium", "numbers_dates",
        "Set system volume to 45 percent and check battery level.",
    ),
    EvalSample(
        "med_09", "medium", "names",
        "Hey Jarvis, remember that my name is Sourabh.",
    ),
    EvalSample(
        "med_10", "medium", "web_search",
        "Search Google for Python machine learning tutorials.",
    ),
    EvalSample(
        "med_11", "medium", "platform_query",
        "Ask Perplexity about recent advances in solar battery storage.",
    ),
    EvalSample(
        "med_12", "medium", "conversation",
        "Could you please explain artificial intelligence in simple terms?",
    ),
    EvalSample(
        "med_13", "medium", "conversation",
        "Do you remember what project I am working on today?",
    ),
    EvalSample(
        "med_14", "medium", "vision",
        "Take a screenshot of this window and summarize the error message.",
    ),
    EvalSample(
        "med_15", "medium", "vision",
        "How many people are visible in front of the camera?",
    ),
    EvalSample(
        "med_16", "medium", "indian_english",
        "Open NPTEL Python programming notes on my desktop.",
    ),
    EvalSample(
        "med_17", "medium", "indian_english",
        "Check my Flipkart order status and open Gmail.",
    ),
    EvalSample(
        "med_18", "medium", "numbers",
        "Calculate the compound interest on 25000 rupees at 8 percent.",
    ),
    EvalSample(
        "med_19", "medium", "tech_terms",
        "Why did PyTorch CUDA initialization take forty seconds on startup?",
    ),
    EvalSample(
        "med_20", "medium", "command",
        "Find Python project files modified this week in D drive.",
    ),
    EvalSample(
        "med_21", "medium", "conversation",
        "Tell me something interesting about space exploration.",
    ),
    EvalSample(
        "med_22", "medium", "tech_terms",
        "Run unit tests using pytest and report any failing assertions.",
    ),
    # --- 10 Long Spoken Paragraphs ---
    EvalSample(
        "long_01",
        "long",
        "technical_explanation",
        (
            "Artificial intelligence works by training mathematical models on large collections "
            "of examples so the system can recognize patterns, answer questions accurately, "
            "and assist users with everyday tasks on Windows computers."
        ),
    ),
    EvalSample(
        "long_02",
        "long",
        "college_project",
        (
            "For my final year engineering project presentation tomorrow morning, I need to "
            "demonstrate real time voice recognition, smooth three D avatar lip synchronization, "
            "and reliable browser automation without any crashes."
        ),
    ),
    EvalSample(
        "long_03",
        "long",
        "natural_pauses",
        (
            "First, open Visual Studio Code in the main workspace, then search YouTube for "
            "a calm instrumental study playlist, and finally remind me at eight o clock to "
            "review my database migration script."
        ),
    ),
    EvalSample(
        "long_04",
        "long",
        "software_architecture",
        (
            "In a modular desktop assistant, speech capture runs in a dedicated audio thread, "
            "voice activity detection trims leading silence and background noise, and validated "
            "transcripts flow safely through the tool registry."
        ),
    ),
    EvalSample(
        "long_05",
        "long",
        "indian_english_conv",
        (
            "Good afternoon Jarvis, today we are testing how clearly you understand natural "
            "Indian English accents, common software engineering terminology, dates like January "
            "twenty sixth, and multi step desktop instructions."
        ),
    ),
    EvalSample(
        "long_06",
        "long",
        "vision_workflow",
        (
            "Please capture the active window, run optical character recognition on the visible "
            "terminal traceback, identify which Python module raised the exception, and "
            "explain how to fix it step by step."
        ),
    ),
    EvalSample(
        "long_07",
        "long",
        "media_followup",
        (
            "Play an acoustic Arijit Singh song on YouTube, lower the Windows speaker volume to "
            "thirty five percent so it stays gentle in the background, and let me know when "
            "you are ready for the next command."
        ),
    ),
    EvalSample(
        "long_08",
        "long",
        "study_notes",
        (
            "Create a structured study note summarizing operating system scheduling algorithms, "
            "including first come first served, shortest job next, priority scheduling, and "
            "round robin time slicing."
        ),
    ),
    EvalSample(
        "long_09",
        "long",
        "diagnostics_check",
        (
            "Open Settings and check whether the Intel Smart Sound microphone array is calibrated "
            "properly, make sure the signal to noise ratio is healthy, and verify that Whisper "
            "transcribes complete sentences cleanly."
        ),
    ),
    EvalSample(
        "long_10",
        "long",
        "conversational_story",
        (
            "When someone interrupts the assistant mid sentence, audio playback must stop "
            "immediately, the state machine must return safely to listening mode, and the new "
            "question must be processed without losing conversation context."
        ),
    ),
]


def add_synthetic_noise_pcm(
    pcm_16k: bytes, snr_db: float = 10.0, *, seed: int = 42
) -> bytes:
    """Mix stationary zero-mean room noise at target SNR for robustness benchmarking."""
    sig = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32)
    if sig.size == 0:
        return pcm_16k
    sig_rms = float(np.sqrt(np.mean(sig * sig)))
    if sig_rms <= 1e-3:
        return pcm_16k
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=sig.size).astype(np.float32)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise *= target_noise_rms
    mixed = np.clip(sig + noise, -32767.0, 32767.0).astype(np.int16)
    return mixed.tobytes()


def write_wav_16k_mono(path: Path, pcm_16k: bytes, sample_rate: int = 16000) -> None:
    """Persist 16-bit mono PCM audio to WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_16k)


def export_dataset_manifest(path: Path) -> None:
    """Write evaluation dataset metadata JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "counts": {
            "short": sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "short"),
            "medium": sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "medium"),
            "long": sum(1 for s in DEFAULT_EVALUATION_DATASET if s.bucket == "long"),
            "total": len(DEFAULT_EVALUATION_DATASET),
        },
        "samples": [asdict(s) for s in DEFAULT_EVALUATION_DATASET],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
