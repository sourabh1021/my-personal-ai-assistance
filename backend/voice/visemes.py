"""Phonetic G2P and Vosk constrained forced-alignment synchronized with synthesized TTS audio."""

import json
import logging
import re
from typing import Any, TypedDict

import numpy as np

from voice.multilingual_phonetics import devanagari_to_roman_hinglish, has_devanagari

logger = logging.getLogger("jarvis.voice.visemes")

CANONICAL_VISEMES: tuple[str, ...] = (
    "sil",
    "PP",
    "FF",
    "TH",
    "DD",
    "kk",
    "CH",
    "SS",
    "nn",
    "RR",
    "aa",
    "E",
    "ih",
    "oh",
    "ou",
)


class VisemeFrame(TypedDict, total=False):
    """Single timed mouth articulation shape."""

    viseme: str
    jaw_open: float
    lip_round: float
    lip_wide: float
    duration_ms: int
    start_ms: int
    end_ms: int


# Kinematics (jaw_open, lip_round, lip_wide, relative_duration_weight) per canonical viseme.
VISEME_KINEMATICS: dict[str, tuple[float, float, float, float]] = {
    "sil": (0.0, 0.0, 0.0, 0.8),
    "PP": (0.0, 0.04, 0.16, 0.68),
    "FF": (0.08, 0.05, 0.30, 0.95),
    "TH": (0.22, 0.05, 0.35, 0.90),
    "DD": (0.18, 0.05, 0.36, 0.68),
    "kk": (0.24, 0.10, 0.28, 0.68),
    "CH": (0.22, 0.56, 0.12, 0.95),
    "SS": (0.12, 0.04, 0.58, 0.95),
    "nn": (0.18, 0.05, 0.36, 0.85),
    "RR": (0.24, 0.50, 0.14, 0.90),
    "aa": (0.68, 0.12, 0.34, 1.45),
    "E": (0.42, 0.04, 0.72, 1.35),
    "ih": (0.24, 0.0, 0.84, 1.30),
    "oh": (0.52, 0.84, 0.04, 1.45),
    "ou": (0.20, 0.96, 0.0, 1.40),
}

# Curated ARPAbet-derived viseme pronunciations for high-frequency English & JARVIS core words.
# Avoids spelling traps (silent letters, irregular vowels, contractions, proper nouns).
PRONUNCIATION_LEXICON: dict[str, tuple[str, ...]] = {
    "a": ("aa",),
    "ai": ("E", "ih"),
    "all": ("oh", "DD"),
    "always": ("oh", "DD", "ou", "E", "ih", "SS"),
    "am": ("aa", "PP"),
    "an": ("aa", "nn"),
    "and": ("aa", "nn", "DD"),
    "answer": ("aa", "nn", "SS", "RR"),
    "are": ("aa", "RR"),
    "artificial": ("aa", "RR", "DD", "ih", "FF", "ih", "CH", "DD"),
    "assistant": ("aa", "SS", "ih", "SS", "DD", "nn", "DD"),
    "be": ("PP", "ih"),
    "been": ("PP", "ih", "nn"),
    "before": ("PP", "ih", "FF", "oh", "RR"),
    "bye": ("PP", "aa", "ih"),
    "can": ("kk", "aa", "nn"),
    "clear": ("kk", "DD", "ih", "RR"),
    "close": ("kk", "DD", "oh", "ou", "SS"),
    "complete": ("kk", "aa", "PP", "DD", "ih", "DD"),
    "completed": ("kk", "aa", "PP", "DD", "ih", "DD", "E", "DD"),
    "computer": ("kk", "aa", "PP", "PP", "ih", "ou", "DD", "RR"),
    "confirm": ("kk", "aa", "nn", "FF", "RR", "PP"),
    "could": ("kk", "ou", "DD"),
    "cpu": ("SS", "ih", "PP", "ih", "ou"),
    "date": ("DD", "E", "ih", "DD"),
    "desktop": ("DD", "E", "SS", "kk", "DD", "oh", "PP"),
    "do": ("DD", "ou"),
    "done": ("DD", "aa", "nn"),
    "eight": ("E", "ih", "DD"),
    "excellent": ("E", "kk", "SS", "aa", "DD", "aa", "nn", "DD"),
    "explain": ("E", "kk", "SS", "PP", "DD", "E", "ih", "nn"),
    "five": ("FF", "aa", "ih", "FF"),
    "for": ("FF", "oh", "RR"),
    "four": ("FF", "oh", "RR"),
    "from": ("FF", "RR", "aa", "PP"),
    "good": ("kk", "ou", "DD"),
    "goodbye": ("kk", "ou", "DD", "PP", "aa", "ih"),
    "google": ("kk", "ou", "kk", "DD"),
    "gpu": ("CH", "ih", "PP", "ih", "ou"),
    "great": ("kk", "RR", "E", "ih", "DD"),
    "have": ("aa", "FF"),
    "hello": ("aa", "E", "DD", "oh", "ou"),
    "help": ("aa", "E", "DD", "PP"),
    "here": ("ih", "RR"),
    "hi": ("aa", "ih"),
    "how": ("aa", "ou"),
    "i": ("aa", "ih"),
    "im": ("aa", "ih", "PP"),
    "ive": ("aa", "ih", "FF"),
    "ill": ("aa", "ih", "DD"),
    "intelligence": ("ih", "nn", "DD", "E", "DD", "ih", "CH", "aa", "nn", "SS"),
    "is": ("ih", "SS"),
    "it": ("ih", "DD"),
    "its": ("ih", "DD", "SS"),
    "jarvis": ("CH", "aa", "RR", "FF", "ih", "SS"),
    "just": ("CH", "aa", "SS", "DD"),
    "know": ("nn", "oh", "ou"),
    "light": ("DD", "aa", "ih", "DD"),
    "listen": ("DD", "ih", "SS", "nn"),
    "listening": ("DD", "ih", "SS", "nn", "ih", "nn"),
    "machine": ("PP", "aa", "CH", "ih", "nn"),
    "make": ("PP", "E", "ih", "kk"),
    "mama": ("PP", "aa", "PP", "aa"),
    "me": ("PP", "ih"),
    "meet": ("PP", "ih", "DD"),
    "morning": ("PP", "oh", "RR", "nn", "ih", "nn"),
    "music": ("PP", "ou", "SS", "ih", "kk"),
    "my": ("PP", "aa", "ih"),
    "name": ("nn", "E", "ih", "PP"),
    "need": ("nn", "ih", "DD"),
    "neural": ("nn", "ou", "RR", "aa", "DD"),
    "new": ("nn", "ou"),
    "nice": ("nn", "aa", "ih", "SS"),
    "night": ("nn", "aa", "ih", "DD"),
    "no": ("nn", "oh", "ou"),
    "notepad": ("nn", "oh", "ou", "DD", "PP", "aa", "DD"),
    "now": ("nn", "aa", "ou"),
    "of": ("aa", "FF"),
    "off": ("oh", "FF"),
    "ok": ("oh", "kk", "E", "ih"),
    "okay": ("oh", "kk", "E", "ih"),
    "on": ("oh", "nn"),
    "one": ("ou", "aa", "nn"),
    "open": ("oh", "PP", "aa", "nn"),
    "or": ("oh", "RR"),
    "our": ("aa", "ou", "RR"),
    "papa": ("PP", "aa", "PP", "aa"),
    "pause": ("PP", "oh", "SS"),
    "people": ("PP", "ih", "PP", "DD"),
    "personal": ("PP", "RR", "SS", "aa", "nn", "aa", "DD"),
    "phone": ("FF", "oh", "nn"),
    "photo": ("FF", "oh", "DD", "oh"),
    "play": ("PP", "DD", "E", "ih"),
    "please": ("PP", "DD", "ih", "SS"),
    "quantum": ("kk", "ou", "aa", "nn", "DD", "aa", "PP"),
    "question": ("kk", "ou", "E", "SS", "CH", "aa", "nn"),
    "ready": ("RR", "E", "DD", "ih"),
    "right": ("RR", "aa", "ih", "DD"),
    "say": ("SS", "E", "ih"),
    "search": ("SS", "RR", "CH"),
    "see": ("SS", "ih"),
    "shaan": ("CH", "aa", "nn"),
    "should": ("CH", "ou", "DD"),
    "show": ("CH", "oh", "ou"),
    "so": ("SS", "oh", "ou"),
    "sorry": ("SS", "oh", "RR", "ih"),
    "speaking": ("SS", "PP", "ih", "kk", "ih", "nn"),
    "start": ("SS", "DD", "aa", "RR", "DD"),
    "stop": ("SS", "DD", "oh", "PP"),
    "sure": ("CH", "ou", "RR"),
    "system": ("SS", "ih", "SS", "DD", "aa", "PP"),
    "systems": ("SS", "ih", "SS", "DD", "aa", "PP", "SS"),
    "task": ("DD", "aa", "SS", "kk"),
    "tell": ("DD", "E", "DD"),
    "thank": ("TH", "aa", "nn", "kk"),
    "thanks": ("TH", "aa", "nn", "kk", "SS"),
    "that": ("TH", "aa", "DD"),
    "the": ("TH", "aa"),
    "their": ("TH", "E", "RR"),
    "them": ("TH", "E", "PP"),
    "there": ("TH", "E", "RR"),
    "these": ("TH", "ih", "SS"),
    "they": ("TH", "E", "ih"),
    "think": ("TH", "ih", "nn", "kk"),
    "thinking": ("TH", "ih", "nn", "kk", "ih", "nn"),
    "this": ("TH", "ih", "SS"),
    "those": ("TH", "oh", "ou", "SS"),
    "three": ("TH", "RR", "ih"),
    "time": ("DD", "aa", "ih", "PP"),
    "to": ("DD", "ou"),
    "today": ("DD", "ou", "DD", "E", "ih"),
    "two": ("DD", "ou"),
    "understand": ("aa", "nn", "DD", "RR", "SS", "DD", "aa", "nn", "DD"),
    "use": ("ou", "SS"),
    "very": ("FF", "E", "RR", "ih"),
    "video": ("FF", "ih", "DD", "ih", "oh"),
    "voice": ("FF", "oh", "ih", "SS"),
    "wait": ("ou", "E", "ih", "DD"),
    "want": ("ou", "oh", "nn", "DD"),
    "warning": ("ou", "oh", "RR", "nn", "ih", "nn"),
    "was": ("ou", "aa", "SS"),
    "water": ("ou", "oh", "DD", "RR"),
    "way": ("ou", "E", "ih"),
    "we": ("ou", "ih"),
    "weather": ("ou", "E", "TH", "RR"),
    "welcome": ("ou", "E", "DD", "kk", "aa", "PP"),
    "what": ("ou", "aa", "DD"),
    "when": ("ou", "E", "nn"),
    "where": ("ou", "E", "RR"),
    "which": ("ou", "ih", "CH"),
    "who": ("aa", "ou"),
    "why": ("ou", "aa", "ih"),
    "will": ("ou", "ih", "DD"),
    "windows": ("ou", "ih", "nn", "DD", "oh", "SS"),
    "with": ("ou", "ih", "TH"),
    "without": ("ou", "ih", "TH", "aa", "ou", "DD"),
    "word": ("ou", "RR", "DD"),
    "work": ("ou", "RR", "kk"),
    "world": ("ou", "RR", "DD"),
    "would": ("ou", "ou", "DD"),
    "write": ("RR", "aa", "ih", "DD"),
    "yes": ("ih", "E", "SS"),
    "you": ("ou",),
    "your": ("ou", "oh", "RR"),
    "youtube": ("ou", "DD", "ou", "PP"),
}

DIGRAPH_RULES: dict[str, tuple[str, ...]] = {
    "tion": ("CH", "aa", "nn"),
    "sion": ("CH", "aa", "nn"),
    "ough": ("oh",),
    "igh": ("aa", "ih"),
    "th": ("TH",),
    "sh": ("CH",),
    "ch": ("CH",),
    "ph": ("FF",),
    "wh": ("ou",),
    "qu": ("kk", "ou"),
    "kn": ("nn",),
    "wr": ("RR",),
    "ck": ("kk",),
    "ng": ("nn",),
    "er": ("RR",),
    "ir": ("RR",),
    "ur": ("RR",),
    "or": ("oh", "RR"),
    "ar": ("aa", "RR"),
    "oo": ("ou",),
    "ee": ("ih",),
    "ea": ("ih",),
    "ou": ("aa", "ou"),
    "ow": ("oh", "ou"),
    "oa": ("oh",),
    "ai": ("E", "ih"),
    "ay": ("E", "ih"),
    "oi": ("oh", "ih"),
    "oy": ("oh", "ih"),
    "au": ("oh",),
    "aw": ("oh",),
}

CHAR_TO_VISEME: dict[str, str] = {
    "a": "aa",
    "e": "E",
    "i": "ih",
    "o": "oh",
    "u": "ou",
    "y": "ih",
    "p": "PP",
    "b": "PP",
    "m": "PP",
    "f": "FF",
    "v": "FF",
    "t": "DD",
    "d": "DD",
    "l": "DD",
    "n": "nn",
    "s": "SS",
    "z": "SS",
    "c": "kk",
    "k": "kk",
    "g": "kk",
    "q": "kk",
    "j": "CH",
    "r": "RR",
    "w": "ou",
    "h": "aa",
    "x": "SS",
}

DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}


def word_to_phoneme_visemes(word: str) -> list[str]:
    """Resolve English, Hinglish, or Devanagari token to canonical pronunciation visemes."""
    if has_devanagari(word):
        word = devanagari_to_roman_hinglish(word)
    clean = re.sub(r"[^a-z0-9]", "", word.lower())
    if not clean:
        return []
    if clean in DIGIT_WORDS:
        clean = DIGIT_WORDS[clean]
    elif clean.isdigit():
        out: list[str] = []
        for d in clean[:4]:
            out.extend(word_to_phoneme_visemes(DIGIT_WORDS[d]))
        return out

    if clean in PRONUNCIATION_LEXICON:
        return list(PRONUNCIATION_LEXICON[clean])

    # Handle regular plural/past/gerund suffixes using stem lexicon when available
    if clean.endswith("ing") and len(clean) > 4:
        stem = clean[:-3]
        if stem in PRONUNCIATION_LEXICON:
            return [*PRONUNCIATION_LEXICON[stem], "ih", "nn"]
    if clean.endswith("ed") and len(clean) > 3 and clean[:-2] in PRONUNCIATION_LEXICON:
        return [*PRONUNCIATION_LEXICON[clean[:-2]], "DD"]
    if clean.endswith("s") and len(clean) > 2 and clean[:-1] in PRONUNCIATION_LEXICON:
        return [*PRONUNCIATION_LEXICON[clean[:-1]], "SS"]

    seq: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        matched_rule = False
        for size in (4, 3, 2):
            sub = clean[i : i + size]
            if len(sub) == size and sub in DIGRAPH_RULES:
                for vis in DIGRAPH_RULES[sub]:
                    if not seq or seq[-1] != vis:
                        seq.append(vis)
                i += size
                matched_rule = True
                break
        if matched_rule:
            continue

        ch = clean[i]
        nxt = clean[i + 1] if i + 1 < n else ""
        # Silent trailing -e (except tiny words like 'he', 'be', 'me', 'we')
        if ch == "e" and i == n - 1 and n >= 3:
            break
        # Silent -mb ending
        if ch == "b" and i == n - 1 and i > 0 and clean[i - 1] == "m":
            break
        # Soft c / g before e, i, y
        if ch == "c" and nxt in ("e", "i", "y"):
            vis = "SS"
        elif ch == "g" and nxt in ("e", "i", "y"):
            vis = "CH"
        else:
            vis = CHAR_TO_VISEME.get(ch, "sil")

        if vis != "sil" and (not seq or seq[-1] != vis):
            seq.append(vis)
        i += 1
    return seq[:12]


def _make_frame(viseme: str, duration_ms: int, energy: float = 1.0) -> VisemeFrame:
    jaw, rnd, wide, _ = VISEME_KINEMATICS.get(viseme, VISEME_KINEMATICS["sil"])
    if viseme == "sil":
        return {
            "viseme": "sil",
            "jaw_open": 0.0,
            "lip_round": 0.0,
            "lip_wide": 0.0,
            "duration_ms": duration_ms,
        }
    amp = 0.40 + 0.60 * max(0.0, min(1.0, energy))
    return {
        "viseme": viseme,
        "jaw_open": round(min(1.0, jaw * amp), 3),
        "lip_round": round(min(1.0, rnd * max(0.68, amp)), 3),
        "lip_wide": round(min(1.0, wide * max(0.68, amp)), 3),
        "duration_ms": duration_ms,
    }


def word_to_visemes(word: str, *, rate: int = 145) -> list[VisemeFrame]:
    """Convert a spoken word into a rate-scaled sequence of phonetic viseme frames."""
    phonemes = word_to_phoneme_visemes(word)
    if not phonemes:
        return []
    speed_scale = max(0.55, min(1.6, 145.0 / max(90, rate)))
    base_ms = 66.0 * speed_scale
    frames: list[VisemeFrame] = []
    for vis in phonemes:
        weight = VISEME_KINEMATICS.get(vis, VISEME_KINEMATICS["sil"])[3]
        dur = max(28, int(round(base_ms * weight)))
        frames.append(_make_frame(vis, dur, energy=0.92))
    return frames[:12]


def text_to_visemes(text: str, *, rate: int = 145) -> list[VisemeFrame]:
    """Convert English, Hinglish, or Hindi text into rate-scaled visemes."""
    if has_devanagari(text):
        text = devanagari_to_roman_hinglish(text)
    speed_scale = max(0.55, min(1.6, 145.0 / max(90, rate)))
    seq: list[VisemeFrame] = []
    for token in re.findall(r"[A-Za-z0-9']+[A-Za-z0-9]*|[.,!?;:—।-]", text):
        if token in (",", ";", ":"):
            seq.append(_make_frame("sil", int(140 * speed_scale), 0.0))
            continue
        if token in (".", "!", "?", "—", "।"):
            seq.append(_make_frame("sil", int(240 * speed_scale), 0.0))
            continue
        wframes = word_to_visemes(token, rate=rate)
        if not wframes:
            continue
        seq.extend(wframes)
        seq.append(_make_frame("sil", int(38 * speed_scale), 0.0))
    return seq


def amplitude_envelope_to_visemes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 32,
) -> list[VisemeFrame]:
    """Pure audio-amplitude fallback timeline when phonetic tokens are unavailable."""
    if not pcm_bytes:
        return []
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    step = max(160, int(sample_rate * frame_ms / 1000))
    num_frames = max(1, (len(samples) + step - 1) // step)
    rms_values = [
        float(np.sqrt(np.mean(samples[i * step : (i + 1) * step] ** 2)))
        if len(samples[i * step : (i + 1) * step]) > 0
        else 0.0
        for i in range(num_frames)
    ]
    peak = float(np.percentile(rms_values, 92)) if rms_values else 0.05
    scale = max(0.03, peak)

    frames: list[VisemeFrame] = []
    for idx, r in enumerate(rms_values):
        energy = min(1.0, max(0.0, r / scale))
        start_ms = idx * frame_ms
        end_ms = (idx + 1) * frame_ms
        if energy < 0.08:
            f = _make_frame("sil", frame_ms, 0.0)
        else:
            shape = "aa" if energy >= 0.45 else "oh"
            f = _make_frame(shape, frame_ms, energy)
        f["start_ms"] = start_ms
        f["end_ms"] = end_ms
        frames.append(f)
    return frames


def _vosk_align_words(
    text: str,
    pcm_bytes: bytes,
    sample_rate: int,
    vosk_model: Any,
) -> list[dict[str, Any]]:
    """Run constrained-grammar Vosk recognition to recover real acoustic word timestamps."""
    words = [re.sub(r"[^a-z']", "", w.lower()) for w in re.findall(r"[A-Za-z0-9']+", text)]
    # Expand simple contractions cleanly so small Vosk vocab matches both forms
    vocab: list[str] = []
    for w in words:
        if not w:
            continue
        if w not in vocab:
            vocab.append(w)
        if "'" in w:
            for part in w.split("'"):
                if part and part not in vocab:
                    vocab.append(part)
    if not vocab:
        return []
    if "[unk]" not in vocab:
        vocab.append("[unk]")

    try:
        from vosk import KaldiRecognizer

        rec = KaldiRecognizer(vosk_model, sample_rate, json.dumps(vocab))
        rec.SetWords(True)
        rec.AcceptWaveform(pcm_bytes)
        res = json.loads(rec.FinalResult())
        raw_items = res.get("result") or []
        return [
            {
                "word": str(item.get("word", "")).lower(),
                "start_ms": max(0, int(round(float(item.get("start", 0.0)) * 1000.0))),
                "end_ms": max(0, int(round(float(item.get("end", 0.0)) * 1000.0))),
            }
            for item in raw_items
            if item.get("word") and item.get("word") != "[unk]"
        ]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Vosk constrained word alignment skipped: %s", exc)
        return []


def _assign_phonemes_weighted(
    phonemes: list[str],
    interval_start_ms: int,
    interval_end_ms: int,
    norm_energies: list[float],
    frame_ms: int,
    out_frames: list[VisemeFrame],
) -> None:
    """Distribute phonemes proportionally by class weight inside [start_ms, end_ms]."""
    total_ms = max(frame_ms, interval_end_ms - interval_start_ms)
    weights = [VISEME_KINEMATICS.get(p, VISEME_KINEMATICS["sil"])[3] for p in phonemes]
    weight_sum = max(0.01, sum(weights))

    # Build cumulative end boundaries for each phoneme inside the word window
    boundaries: list[tuple[float, str]] = []
    acc = 0.0
    for vis, w in zip(phonemes, weights, strict=True):
        acc += w / weight_sum
        boundaries.append((acc, vis))

    f_start = max(0, interval_start_ms // frame_ms)
    f_end = min(len(out_frames), max(f_start + 1, (interval_end_ms + frame_ms - 1) // frame_ms))
    for fi in range(f_start, f_end):
        mid_ms = (fi + 0.5) * frame_ms
        rel = (mid_ms - interval_start_ms) / total_ms
        rel = min(1.0, max(0.0, rel))
        chosen = phonemes[-1]
        for b_end, vis in boundaries:
            if rel <= b_end + 1e-6:
                chosen = vis
                break
        energy = norm_energies[fi] if fi < len(norm_energies) else 0.7
        if energy < 0.05:
            frame = _make_frame("sil", frame_ms, 0.0)
        else:
            frame = _make_frame(chosen, frame_ms, max(0.32, energy))
        frame["start_ms"] = fi * frame_ms
        frame["end_ms"] = (fi + 1) * frame_ms
        out_frames[fi] = frame


def _assign_mms_word_spans(
    char_spans: list[dict[str, Any]],
    norm_energies: list[float],
    frame_ms: int,
    out_frames: list[VisemeFrame],
) -> bool:
    """Place phonemes on true 20ms MMS_FA acoustic character onset trajectories."""
    if not char_spans:
        return False

    valid_words = [w for w in char_spans if w.get("chars")]
    if not valid_words:
        return False

    total_ms = len(out_frames) * frame_ms
    for w_idx, wobj in enumerate(valid_words):
        chars = wobj["chars"]
        word = str(wobj.get("word", ""))
        phonemes = word_to_phoneme_visemes(word)
        if not phonemes or not chars:
            continue

        word_start_ms = max(0, int(chars[0]["s"]) - 16)
        next_word_ms = (
            max(0, int(valid_words[w_idx + 1]["chars"][0]["s"]) - 16)
            if w_idx + 1 < len(valid_words)
            else total_ms
        )
        word_end_ms = min(next_word_ms, max(word_start_ms + 32, int(chars[-1]["e"]) + 45))

        # Resample measured CTC character onset anchors linearly onto phoneme count
        m = len(chars)
        p = len(phonemes)
        char_onsets = [max(word_start_ms, int(c["s"])) for c in chars]
        char_onsets[0] = word_start_ms
        if p == 1:
            p_bounds = [(word_start_ms, word_end_ms)]
        else:
            p_onsets: list[int] = [word_start_ms]
            for k in range(1, p):
                src_pos = (k / p) * m
                lo = min(m - 1, int(src_pos))
                hi = min(m - 1, lo + 1)
                frac = src_pos - lo
                interp = int(round(char_onsets[lo] * (1.0 - frac) + char_onsets[hi] * frac))
                p_onsets.append(max(p_onsets[-1] + 16, min(word_end_ms - 16, interp)))
            p_bounds = [
                (p_onsets[k], p_onsets[k + 1] if k + 1 < p else word_end_ms)
                for k in range(p)
            ]

        for ph, (s_ms, e_ms) in zip(phonemes, p_bounds, strict=True):
            f0 = max(0, s_ms // frame_ms)
            f1 = min(len(out_frames), max(f0 + 1, (e_ms + frame_ms - 1) // frame_ms))
            for fi in range(f0, f1):
                energy = norm_energies[fi] if fi < len(norm_energies) else 0.7
                if energy < 0.10:
                    continue
                frame = _make_frame(ph, frame_ms, max(0.20, energy))
                frame["start_ms"] = fi * frame_ms
                frame["end_ms"] = (fi + 1) * frame_ms
                out_frames[fi] = frame
    return True


def align_visemes_to_pcm(
    text: str,
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    rate: int = 145,
    frame_ms: int = 32,
    vosk_model: Any = None,
    char_spans: list[dict[str, Any]] | None = None,
) -> list[VisemeFrame]:
    """Align spoken phonemes to real PCM via MMS_FA spans -> Vosk words -> RMS envelope."""
    if not pcm_bytes:
        return []

    if has_devanagari(text):
        text = devanagari_to_roman_hinglish(text)

    tokens = [t for t in re.findall(r"[A-Za-z0-9']+", text) if re.sub(r"[^a-z0-9]", "", t.lower())]
    token_phonemes = [word_to_phoneme_visemes(tok) for tok in tokens]
    all_phonemes = [p for plist in token_phonemes for p in plist]
    if not all_phonemes:
        return amplitude_envelope_to_visemes(
            pcm_bytes,
            sample_rate=sample_rate,
            frame_ms=frame_ms,
        )

    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    step = max(160, int(sample_rate * frame_ms / 1000))
    num_frames = max(1, (len(samples) + step - 1) // step)

    rms_values: list[float] = []
    for idx in range(num_frames):
        seg = samples[idx * step : (idx + 1) * step]
        rms_values.append(float(np.sqrt(np.mean(seg * seg))) if len(seg) > 0 else 0.0)

    peak = float(np.percentile(rms_values, 92)) if rms_values else 0.05
    scale = max(0.03, peak)
    norm_energies = [min(1.0, max(0.0, r / scale)) for r in rms_values]

    # Pre-fill timeline with closed/sil frames
    aligned: list[VisemeFrame] = []
    for idx in range(num_frames):
        f = _make_frame("sil", frame_ms, 0.0)
        f["start_ms"] = idx * frame_ms
        f["end_ms"] = (idx + 1) * frame_ms
        aligned.append(f)

    # 0. Highest-accuracy path: GPU MMS_FA 20ms forced sub-word alignment
    if char_spans and _assign_mms_word_spans(char_spans, norm_energies, frame_ms, aligned):
        return aligned

    # 1. Second path: acoustic forced word alignment using local Vosk model
    if vosk_model is not None:
        aligned_words = _vosk_align_words(text, pcm_bytes, sample_rate, vosk_model)
        # Only use Vosk anchors when reasonable coverage of spoken words is achieved
        if aligned_words and len(aligned_words) >= max(1, int(len(tokens) * 0.55)):
            t_idx = 0
            for item in aligned_words:
                w_norm = re.sub(r"[^a-z0-9]", "", item["word"])
                phonemes: list[str] = []
                # Match forward cleanly in expected token list
                matched = False
                for probe in range(t_idx, min(len(tokens), t_idx + 3)):
                    tok_norm = re.sub(r"[^a-z0-9]", "", tokens[probe].lower())
                    if tok_norm == w_norm or (w_norm and w_norm in tok_norm):
                        phonemes = token_phonemes[probe]
                        t_idx = probe + 1
                        matched = True
                        break
                if not matched:
                    phonemes = word_to_phoneme_visemes(item["word"])
                if not phonemes:
                    continue
                _assign_phonemes_weighted(
                    phonemes,
                    item["start_ms"],
                    item["end_ms"],
                    norm_energies,
                    frame_ms,
                    aligned,
                )
            return aligned

    # 2. Fallback path: acoustic voiced-interval distribution with weighted phoneme durations
    voiced_indices = [i for i, e in enumerate(norm_energies) if e >= 0.08]
    if not voiced_indices:
        return aligned

    # Build cumulative phoneme weights over voiced speech intervals
    weights = [VISEME_KINEMATICS.get(p, VISEME_KINEMATICS["sil"])[3] for p in all_phonemes]
    w_total = max(0.01, sum(weights))
    cum_bounds: list[tuple[float, str]] = []
    acc = 0.0
    for vis, w in zip(all_phonemes, weights, strict=True):
        acc += w / w_total
        cum_bounds.append((acc, vis))

    voiced_total = max(1, len(voiced_indices))
    for pos, fi in enumerate(voiced_indices):
        rel = (pos + 0.5) / voiced_total
        chosen = all_phonemes[-1]
        for b_end, vis in cum_bounds:
            if rel <= b_end + 1e-6:
                chosen = vis
                break
        f = _make_frame(chosen, frame_ms, norm_energies[fi])
        f["start_ms"] = fi * frame_ms
        f["end_ms"] = (fi + 1) * frame_ms
        aligned[fi] = f

    return aligned
