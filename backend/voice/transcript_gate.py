"""Transcript validation quality gate protecting LLM and ToolRegistry from ASR garbage."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass

UNCERTAIN_REPEAT_PROMPT = "Sorry, I didn't catch that. Could you please repeat?"

_SHORT_VALID_COMMANDS: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hey jarvis",
        "hi jarvis",
        "yes",
        "yeah",
        "yep",
        "no",
        "nope",
        "stop",
        "cancel",
        "wait",
        "ok",
        "okay",
        "thanks",
        "thank you",
        "pause",
        "pause music",
        "resume",
        "resume music",
        "continue",
        "play",
        "next",
        "next song",
        "next track",
        "previous",
        "previous song",
        "skip",
        "replay",
        "repeat",
        "back",
        "mute",
        "mute audio",
        "unmute",
        "unmute audio",
        "louder",
        "quieter",
        "stop music",
        "open first",
        "open second",
        "open third",
        "open last",
        "confirm",
        "help",
        "jarvis",
        "screenshot",
        "battery",
        "haan",
        "nahi",
        "ruko",
        "kholo",
        "band karo",
        "rok do",
        "chala do",
        "aage",
        "peeche",
        "badhao",
        "kam karo",
        "suno",
        "dikhao",
        "batao",
        "chala",
        "हाँ",
        "नहीं",
        "रुको",
        "खोलो",
        "बंद करो",
        "दिखाओ",
        "बताओ",
    }
)

_HALLUCINATION_EXACT: frozenset[str] = frozenset(
    {
        "thank you for watching",
        "thanks for watching",
        "please subscribe",
        "subscribe to my channel",
        "subtitles by the amara org community",
        "subtitles by amara org",
        "amara org",
        "you",
        "bye",
        "hmm",
        "hm",
        "mm",
        "uh",
        "um",
        "ah",
        "oh",
        "shh",
        "jarvis sourabh saiyaara youtube notepad",
        "jarvis sourabh saiyaara youtube notepad pause music",
        "jarvis desktop assistant natural english conversation",
        "jarvis windows desktop assistant english commands and conversation",
        "indian english and conversational windows commands",
    }
)


def is_plausible_multilingual_transcript(text: str, *, allow_devanagari: bool = True) -> bool:
    """Validate Latin, Devanagari, and mixed Latin+Devanagari transcripts while rejecting noise."""
    stripped = text.strip()
    if not stripped:
        return False
    letters = [ch for ch in stripped if ch.isalpha()]
    if not letters:
        return False
    valid_letters = sum(
        1
        for ch in letters
        if ("a" <= ch.lower() <= "z") or (allow_devanagari and "\u0900" <= ch <= "\u097f")
    )
    if (valid_letters / len(letters)) < 0.78:
        return False
    words = stripped.split()
    has_foreign_script = any(
        not (("a" <= ch.lower() <= "z") or (allow_devanagari and "\u0900" <= ch <= "\u097f"))
        for ch in letters
    )
    if has_foreign_script and len(words) <= 3:
        return False
    norm = re.sub(r"[^a-z\u0900-\u097f\s]", "", stripped.lower()).strip()
    if not norm:
        return False
    if norm in _HALLUCINATION_EXACT and norm not in _SHORT_VALID_COMMANDS:
        return False
    return True


def is_plausible_english_transcript(text: str) -> bool:
    """Reject cross-script Whisper noise and foreign-script diacritic hallucinations."""
    return is_plausible_multilingual_transcript(text, allow_devanagari=False)


def _normalize_words(text: str) -> list[str]:
    norm = re.sub(r"[^\w\s]", " ", text.lower()).strip()
    return [w for w in norm.split() if w]


def _has_excessive_repetition(words: list[str]) -> bool:
    """Detect degenerate Whisper decoding loops ('play play play play')."""
    if len(words) < 4:
        return False
    streak = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            streak += 1
            if streak >= 4:
                return True
        else:
            streak = 1
    # Check 2-word repeating loop (>=3 consecutive pairs)
    if len(words) >= 6:
        for i in range(len(words) - 5):
            pair = (words[i], words[i + 1])
            if (words[i + 2], words[i + 3]) == pair and (words[i + 4], words[i + 5]) == pair:
                return True
    return False


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Structured outcome from TranscriptQualityGate."""

    accepted: bool
    reason: str
    uncertain: bool
    raw_text: str
    cleaned_text: str
    reliability: str = "high"  # high | medium | low


class TranscriptQualityGate:
    """Validates raw ASR transcripts using duration, confidence, echo, and hallucination checks."""

    def __init__(self, *, echo_window_seconds: float = 5.0) -> None:
        self._echo_window_seconds = echo_window_seconds
        self._recent_tts: deque[tuple[float, list[str]]] = deque(maxlen=8)
        self._rejected_count = 0
        self._last_rejection_reason: str | None = None

    @property
    def rejected_count(self) -> int:
        return self._rejected_count

    @property
    def last_rejection_reason(self) -> str | None:
        return self._last_rejection_reason

    def record_spoken_tts(self, text: str, *, now: float | None = None) -> None:
        """Register recent assistant TTS text to detect speaker-to-mic acoustic echo bleed."""
        words = _normalize_words(text)
        if len(words) >= 2:
            ts = now if now is not None else time.monotonic()
            self._recent_tts.append((ts, words))

    def is_tts_echo(self, transcript: str, *, now: float | None = None) -> bool:
        """Return True when transcript matches JARVIS's own very recent spoken output."""
        words = _normalize_words(transcript)
        if len(words) < 3:
            return False
        ts = now if now is not None else time.monotonic()
        t_set = set(words)
        for spoken_at, spoken_words in list(self._recent_tts):
            if (ts - spoken_at) > self._echo_window_seconds:
                continue
            s_set = set(spoken_words)
            overlap = len(t_set & s_set) / float(max(1, len(t_set)))
            if overlap >= 0.8 and len(words) <= len(spoken_words) + 2:
                return True
        return False

    def evaluate(
        self,
        transcript: str,
        *,
        audio_duration_ms: float = 0.0,
        audio_rms: float = 0.0,
        avg_logprob: float | None = None,
        no_speech_prob: float | None = None,
        compression_ratio: float | None = None,
        language: str = "en",
        now: float | None = None,
    ) -> GateDecision:
        """Decide whether transcript is reliable enough for IntentRecognizer/LLM."""
        raw = transcript.strip()
        if not raw:
            return self._reject("empty_transcript", raw, uncertain=False)

        norm_phrase = " ".join(_normalize_words(raw))
        if not norm_phrase:
            return self._reject("punctuation_only", raw, uncertain=False)

        words = norm_phrase.split()
        is_allowlisted_short = norm_phrase in _SHORT_VALID_COMMANDS or (
            len(words) <= 3
            and words[0]
            in {
                "open",
                "play",
                "search",
                "find",
                "mute",
                "pause",
                "kholo",
                "chalao",
                "खोलो",
                "चलाओ",
            }
        )

        # 1. Known Whisper hallucination / cross-script check (allow Devanagari in auto/hi/hinglish)
        lang_code = language.split("-", 1)[0].lower()
        if lang_code == "en":
            if not is_plausible_english_transcript(raw):
                return self._reject("non_english_or_hallucination", raw, uncertain=True)
        elif not is_plausible_multilingual_transcript(raw, allow_devanagari=True):
            return self._reject("unsupported_script_or_hallucination", raw, uncertain=True)

        if norm_phrase in _HALLUCINATION_EXACT and not is_allowlisted_short:
            return self._reject("known_silence_hallucination", raw, uncertain=False)
        if (
            "indian english and conversational windows commands" in norm_phrase
            or "preserve technical terms" in norm_phrase
        ):
            return self._reject("prompt_echo_hallucination", raw, uncertain=False)

        # 2. Check recent TTS speaker echo bleed
        if self.is_tts_echo(raw, now=now):
            return self._reject("speaker_tts_echo", raw, uncertain=False)

        # 3. Excessive repetition loops
        if _has_excessive_repetition(words):
            return self._reject("repetitive_decode_loop", raw, uncertain=True)

        # 4. Whisper telemetry uncertainty checks
        if compression_ratio is not None and compression_ratio > 2.45:
            return self._reject("high_compression_ratio", raw, uncertain=True)

        if no_speech_prob is not None and no_speech_prob > 0.72:
            if not (is_allowlisted_short and audio_rms >= 260.0 and no_speech_prob < 0.88):
                return self._reject("high_no_speech_prob", raw, uncertain=True)

        if avg_logprob is not None and avg_logprob < -1.18 and not is_allowlisted_short:
            return self._reject("low_whisper_confidence", raw, uncertain=True)

        # 5. Duration vs word count sanity (blocks tiny noise becoming multi-word hallucination)
        if audio_duration_ms > 0:
            if audio_duration_ms < 140.0 and not is_allowlisted_short:
                return self._reject("audio_too_short", raw, uncertain=False)
            if audio_duration_ms < 420.0 and len(words) >= 6:
                return self._reject("implausible_word_rate", raw, uncertain=True)

        # 6. Extremely low signal strength combined with weak logprob
        if audio_rms > 0 and audio_rms < 75.0 and (avg_logprob is None or avg_logprob < -0.65):
            if not is_allowlisted_short:
                return self._reject("weak_signal_low_confidence", raw, uncertain=True)

        borderline = (
            (avg_logprob is not None and avg_logprob < -0.78)
            or (no_speech_prob is not None and no_speech_prob > 0.62)
        )
        if borderline:
            reliability = "low"
        elif (
            (avg_logprob is not None and avg_logprob < -0.45)
            or (no_speech_prob is not None and no_speech_prob > 0.48)
        ):
            reliability = "medium"
        else:
            reliability = "high"

        return GateDecision(
            accepted=True,
            reason="ok",
            uncertain=borderline,
            raw_text=raw,
            cleaned_text=raw,
            reliability=reliability,
        )

    def _reject(self, reason: str, raw: str, *, uncertain: bool) -> GateDecision:
        self._rejected_count += 1
        self._last_rejection_reason = reason
        return GateDecision(
            accepted=False,
            reason=reason,
            uncertain=uncertain,
            raw_text=raw,
            cleaned_text="",
            reliability="low",
        )
