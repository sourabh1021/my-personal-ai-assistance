"""Dedicated 55-sentence Indian English evaluation suite & granular ASR metrics."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from voice.evaluation import compute_wer_cer


@dataclass(frozen=True, slots=True)
class IndianEvalSample:
    """Single reference utterance in the Indian English evaluation dataset."""

    sample_id: str
    category: str
    bucket: str  # 'short' | 'medium' | 'long' | 'technical'
    text: str
    key_terms: tuple[str, ...] = ()


INDIAN_ENGLISH_EVAL_DATASET: list[IndianEvalSample] = [
    # 1. Simple questions (5)
    IndianEvalSample(
        "ie_q1", "simple_questions", "medium",
        "What is the weather in Bengaluru?", ("Bengaluru",),
    ),
    IndianEvalSample(
        "ie_q2", "simple_questions", "medium",
        "Who is the Prime Minister of India?",
    ),
    IndianEvalSample("ie_q3", "simple_questions", "short", "What time is it right now?"),
    IndianEvalSample("ie_q4", "simple_questions", "short", "What is today's date?"),
    IndianEvalSample(
        "ie_q5", "simple_questions", "medium",
        "How far is Mysuru from Bengaluru?", ("Bengaluru",),
    ),
    # 2. Everyday conversations (5)
    IndianEvalSample(
        "ie_c1", "everyday_conversations", "medium",
        "Can you explain this in simple English?",
    ),
    IndianEvalSample(
        "ie_c2", "everyday_conversations", "short",
        "Good morning Jarvis, how are you doing today?", ("Jarvis",),
    ),
    IndianEvalSample(
        "ie_c3", "everyday_conversations", "short",
        "Thank you very much for the help.",
    ),
    IndianEvalSample(
        "ie_c4", "everyday_conversations", "medium",
        "Actually I have a presentation tomorrow morning.",
    ),
    IndianEvalSample(
        "ie_c5", "everyday_conversations", "medium",
        "Tell me one interesting fact about space exploration.",
    ),
    # 3. Application-opening commands (5)
    IndianEvalSample(
        "ie_a1", "application_opening", "short",
        "Jarvis, open Google Chrome.", ("Jarvis", "Google Chrome"),
    ),
    IndianEvalSample(
        "ie_a2", "application_opening", "short",
        "Open Visual Studio Code.", ("Visual Studio Code",),
    ),
    IndianEvalSample("ie_a3", "application_opening", "short", "Open Notepad please."),
    IndianEvalSample("ie_a4", "application_opening", "short", "Launch Windows Calculator."),
    IndianEvalSample("ie_a5", "application_opening", "short", "Open VS Code now.", ("VS Code",)),
    # 4. Website & Google search commands (5)
    IndianEvalSample(
        "ie_w1", "website_google_search", "medium",
        "Search Google for machine learning tutorials.", ("Google", "Machine Learning"),
    ),
    IndianEvalSample(
        "ie_w2", "website_google_search", "medium",
        "Open Google search for artificial intelligence internships.",
        ("Google", "Artificial Intelligence"),
    ),
    IndianEvalSample(
        "ie_w3", "website_google_search", "short",
        "Open ChatGPT in browser.", ("ChatGPT",),
    ),
    IndianEvalSample("ie_w4", "website_google_search", "short", "Open GitHub.", ("GitHub",)),
    IndianEvalSample(
        "ie_w5", "website_google_search", "medium",
        "Please search for Python FastAPI documentation.", ("Python", "FastAPI"),
    ),
    # 5. File & folder commands (5)
    IndianEvalSample("ie_f1", "file_folder", "short", "Open my project folder."),
    IndianEvalSample("ie_f2", "file_folder", "short", "Open my recent PDF document."),
    IndianEvalSample("ie_f3", "file_folder", "medium", "Find my college resume in Documents."),
    IndianEvalSample("ie_f4", "file_folder", "short", "Open Downloads folder."),
    IndianEvalSample(
        "ie_f5", "file_folder", "medium",
        "Search for Python project files on desktop.", ("Python",),
    ),
    # 6. YouTube commands (5)
    IndianEvalSample(
        "ie_y1", "youtube", "medium",
        "Play some relaxing music on YouTube.", ("YouTube",),
    ),
    IndianEvalSample(
        "ie_y2", "youtube", "medium",
        "I want to watch a Python tutorial on YouTube.", ("Python", "YouTube"),
    ),
    IndianEvalSample("ie_y3", "youtube", "short", "Pause the YouTube video.", ("YouTube",)),
    IndianEvalSample(
        "ie_y4", "youtube", "short",
        "Play Arijit Singh songs on YouTube.", ("YouTube",),
    ),
    IndianEvalSample("ie_y5", "youtube", "short", "Resume playback."),
    # 7. System-control commands (5)
    IndianEvalSample("ie_s1", "system_control", "short", "Increase the volume a little."),
    IndianEvalSample("ie_s2", "system_control", "short", "Decrease the speaker volume."),
    IndianEvalSample("ie_s3", "system_control", "medium", "Take a screenshot of my desktop."),
    IndianEvalSample("ie_s4", "system_control", "short", "Check battery percentage and RAM."),
    IndianEvalSample("ie_s5", "system_control", "short", "Mute system audio."),
    # 8. Technical terminology (6)
    IndianEvalSample(
        "ie_t1", "technical_terminology", "technical",
        "Explain this Python code.", ("Python",),
    ),
    IndianEvalSample(
        "ie_t2", "technical_terminology", "technical",
        "How do React and Electron communicate with FastAPI?",
        ("React", "Electron", "FastAPI"),
    ),
    IndianEvalSample(
        "ie_t3", "technical_terminology", "technical",
        "Compare MongoDB and PostgreSQL performance for web apps.",
        ("MongoDB", "PostgreSQL"),
    ),
    IndianEvalSample(
        "ie_t4", "technical_terminology", "technical",
        "Explain Machine Learning and Deep Learning differences.",
        ("Machine Learning", "Deep Learning"),
    ),
    IndianEvalSample(
        "ie_t5", "technical_terminology", "technical",
        "How does Computer Vision work with Microsoft Windows?",
        ("Computer Vision", "Microsoft", "Windows"),
    ),
    IndianEvalSample(
        "ie_t6", "technical_terminology", "technical",
        "What is Groq API latency for JavaScript apps?",
        ("Groq", "JavaScript"),
    ),
    # 9. Indian names & locations (5)
    IndianEvalSample(
        "ie_n1", "indian_names_locations", "medium",
        "Remember that I study at RNSIT in Bengaluru, Karnataka.",
        ("RNSIT", "Bengaluru", "Karnataka"),
    ),
    IndianEvalSample(
        "ie_n2", "indian_names_locations", "medium",
        "Check trains from Bengaluru to Mangaluru tomorrow.",
        ("Bengaluru",),
    ),
    IndianEvalSample(
        "ie_n3", "indian_names_locations", "medium",
        "My friend Ananya lives in Indiranagar Bengaluru.",
        ("Bengaluru",),
    ),
    IndianEvalSample(
        "ie_n4", "indian_names_locations", "medium",
        "Search Karnataka VTU semester exam schedule.",
        ("Karnataka",),
    ),
    IndianEvalSample(
        "ie_n5", "indian_names_locations", "medium",
        "Remind Sourabh about the AI review at five PM.",
    ),
    # 10. Short commands (5)
    IndianEvalSample("ie_sh1", "short_commands", "short", "Yes"),
    IndianEvalSample("ie_sh2", "short_commands", "short", "No"),
    IndianEvalSample("ie_sh3", "short_commands", "short", "Stop"),
    IndianEvalSample("ie_sh4", "short_commands", "short", "Hello"),
    IndianEvalSample("ie_sh5", "short_commands", "short", "Thank you"),
    # 11. Longer sentences with natural pauses (4)
    IndianEvalSample(
        "ie_l1",
        "long_with_pauses",
        "long",
        (
            "Hello Jarvis, first open Google Chrome, and then search for Artificial Intelligence "
            "internships in Bengaluru Karnataka."
        ),
        ("Jarvis", "Google Chrome", "Artificial Intelligence", "Bengaluru", "Karnataka"),
    ),
    IndianEvalSample(
        "ie_l2",
        "long_with_pauses",
        "long",
        (
            "For our RNSIT engineering demo, we built the desktop interface in React and Electron, "
            "connected it to Python FastAPI, and stored data in PostgreSQL."
        ),
        ("RNSIT", "React", "Electron", "Python", "FastAPI", "PostgreSQL"),
    ),
    IndianEvalSample(
        "ie_l3",
        "long_with_pauses",
        "long",
        (
            "Please take a screenshot of my Visual Studio Code window, explain the Python error "
            "step by step, and save the summary note."
        ),
        ("Visual Studio Code", "Python"),
    ),
    IndianEvalSample(
        "ie_l4",
        "long_with_pauses",
        "long",
        (
            "Can you compare Deep Learning object detection with traditional Computer Vision "
            "methods and explain which works faster on Windows laptops?"
        ),
        ("Deep Learning", "Computer Vision", "Windows"),
    ),
]


def _norm_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s']", " ", text.lower()).strip()
    return [w for w in cleaned.split() if w]


def evaluate_prediction(
    sample: IndianEvalSample, hypothesis: str, *, latency_ms: float = 0.0, ok: bool = True
) -> dict[str, Any]:
    """Compute WER, CER, first/last word preservation, and key-term accuracy."""
    wer, cer = compute_wer_cer(sample.text, hypothesis)
    ref_words = _norm_tokens(sample.text)
    hyp_words = _norm_tokens(hypothesis)
    first_match = bool(ref_words and hyp_words and ref_words[0] == hyp_words[0])
    last_match = bool(ref_words and hyp_words and ref_words[-1] == hyp_words[-1])
    hyp_joined = " ".join(hyp_words)
    term_hits = 0
    for term in sample.key_terms:
        t_norm = " ".join(_norm_tokens(term))
        if t_norm and t_norm in hyp_joined:
            term_hits += 1
    term_acc = (
        round(term_hits / float(len(sample.key_terms)), 4) if sample.key_terms else None
    )
    return {
        "id": sample.sample_id,
        "category": sample.category,
        "bucket": sample.bucket,
        "ref": sample.text,
        "hyp": hypothesis,
        "wer": wer,
        "cer": cer,
        "first_word_ok": first_match,
        "last_word_ok": last_match,
        "term_accuracy": term_acc,
        "latency_ms": latency_ms,
        "ok": ok,
    }


def export_indian_english_manifest(path: Path) -> None:
    """Export the 55-sentence Indian English dataset manifest JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for item in INDIAN_ENGLISH_EVAL_DATASET:
        counts[item.category] = counts.get(item.category, 0) + 1
    payload = {
        "total": len(INDIAN_ENGLISH_EVAL_DATASET),
        "categories": counts,
        "samples": [asdict(s) for s in INDIAN_ENGLISH_EVAL_DATASET],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
