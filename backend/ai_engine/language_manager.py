"""Centralized multilingual language detection, session continuity, and response policy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

LanguagePreference = Literal["auto", "en", "hi", "hinglish"]
DetectedLanguage = Literal["en", "hi", "hinglish"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F]+")

# Unambiguous Romanized Hindi / Hinglish lexical markers (excludes English homographs)
_STRONG_HINGLISH_WORDS: frozenset[str] = frozenset(
    {
        "kya",
        "kaise",
        "kaisa",
        "kaisi",
        "kyu",
        "kyun",
        "kyon",
        "kab",
        "kahan",
        "kaun",
        "kitna",
        "kitni",
        "kitne",
        "mujhe",
        "mujhko",
        "mera",
        "meri",
        "mere",
        "humara",
        "hamara",
        "tumhara",
        "aapka",
        "aapki",
        "aapke",
        "aapko",
        "aap",
        "tum",
        "hoon",
        "hun",
        "hai",
        "hain",
        "hoga",
        "hogi",
        "honge",
        "tha",
        "thi",
        "karo",
        "kardo",
        "karna",
        "karke",
        "karta",
        "karti",
        "karte",
        "chahiye",
        "chahta",
        "chahti",
        "samjhao",
        "samjha",
        "samjhaao",
        "samajh",
        "batao",
        "bata",
        "batana",
        "bataiye",
        "kholo",
        "khol",
        "kholna",
        "chalao",
        "chala",
        "band",
        "roko",
        "rok",
        "badhao",
        "badha",
        "ghatao",
        "ghata",
        "zyada",
        "jyada",
        "thoda",
        "thodi",
        "bahut",
        "bohot",
        "accha",
        "achha",
        "theek",
        "thik",
        "sahi",
        "galat",
        "nahi",
        "nahin",
        "haan",
        "ji",
        "yaar",
        "bhai",
        "dost",
        "aaj",
        "kal",
        "abhi",
        "baad",
        "pehle",
        "pehla",
        "pehli",
        "dusra",
        "dusri",
        "doosra",
        "doosri",
        "teesra",
        "teesri",
        "aakhri",
        "pichhla",
        "pichla",
        "agla",
        "agli",
        "wala",
        "wali",
        "wale",
        "mein",
        "liye",
        "saath",
        "baare",
        "bare",
        "tarah",
        "waise",
        "lekin",
        "magar",
        "kyunki",
        "isliye",
        "agar",
        "phir",
        "bhi",
        "sirf",
        "bas",
        "dekho",
        "dekh",
        "suno",
        "sun",
        "likho",
        "dhoondo",
        "dhundo",
        "dhundho",
        "bhejo",
        "lagao",
        "gaana",
        "gana",
        "awaaz",
        "awaz",
        "madad",
        "shukriya",
        "dhanyawad",
        "namaste",
        "namaskar",
        "kripaya",
        "kripya",
        "subah",
        "shaam",
        "raat",
        "waqt",
        "samay",
        "tareekh",
        "mausam",
        "khabar",
        "samachar",
        "chhota",
        "bada",
        "naya",
        "nayi",
        "purana",
        "purani",
        "yaad",
        "rakhna",
        "rakho",
        "bhool",
        "jao",
        "karwa",
        "padho",
        "padh",
        "dikhao",
        "dikha",
    }
)

# Contextual Hinglish markers that are unambiguous in multi-word phrases
_HINGLISH_BIGRAMS: tuple[str, ...] = (
    "kar do",
    "kar de",
    "kar dena",
    "kar le",
    "kar lo",
    "rok do",
    "band kar",
    "chala do",
    "badha do",
    "kam kar",
    "le lo",
    "de do",
    "bata do",
    "samjha do",
    "set kar",
    "open kar",
    "search kar",
    "play kar",
    "check kar",
    "start kar",
    "stop kar",
    "save kar",
    "delete kar",
    "summarize kar",
    "explain kar",
    "translate kar",
    "ke liye",
    "ke baare",
    "ke bare",
    "ki tarah",
    "ka code",
    "ki file",
    "ka matlab",
    "se pehle",
    "pe search",
    "par search",
)

_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "is",
        "are",
        "am",
        "was",
        "were",
        "what",
        "where",
        "when",
        "why",
        "how",
        "which",
        "who",
        "whom",
        "explain",
        "describe",
        "please",
        "could",
        "would",
        "should",
        "can",
        "will",
        "shall",
        "this",
        "that",
        "these",
        "those",
        "with",
        "without",
        "about",
        "from",
        "into",
        "your",
        "you",
        "have",
        "has",
        "had",
        "does",
        "did",
        "for",
        "and",
        "not",
        "but",
        "tell",
        "show",
        "find",
        "open",
        "close",
        "play",
        "pause",
        "resume",
        "search",
        "today",
        "tomorrow",
        "weather",
        "current",
        "time",
        "date",
    }
)

_NEUTRAL_SHORT_TOKENS: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "confirm",
        "cancel",
        "stop",
        "wait",
        "pause",
        "resume",
        "next",
        "previous",
        "replay",
        "mute",
        "unmute",
        "thanks",
        "thank",
        "hello",
        "hi",
        "hey",
        "jarvis",
    }
)


@dataclass(frozen=True, slots=True)
class LanguageAnalysis:
    """Detailed result of analyzing the language of a user turn."""

    detected_language: DetectedLanguage
    response_language: DetectedLanguage
    script: Literal["latin", "devanagari", "mixed", "other"]
    is_code_switched: bool
    explicit_override: LanguagePreference | None = None
    confidence: float = 0.85
    reason: str = ""


def normalize_whisper_language_tag(raw_lang: str | None) -> DetectedLanguage | None:
    """Map Groq/Whisper language strings ('English', 'en', 'Hindi', 'hi') cleanly."""
    if not raw_lang:
        return None
    val = raw_lang.strip().lower()
    if val in {"en", "eng", "english"} or val.startswith("en-"):
        return "en"
    if val in {"hi", "hin", "hindi"} or val.startswith("hi-"):
        return "hi"
    if val in {"hinglish", "hi-en"}:
        return "hinglish"
    return None


def detect_explicit_language_request(text: str) -> LanguagePreference | None:
    """Detect explicit user commands to switch reply language."""
    lower = re.sub(r"\s+", " ", text.strip().lower())
    if not lower:
        return None

    # Explicit automatic mode restoration
    if re.search(
        r"\b(?:auto(?:matic)?\s+language|language\s+(?:on\s+)?auto|follow my language)\b",
        lower,
    ):
        return "auto"

    # Explicit Hinglish switch
    if re.search(
        r"\b(?:speak|reply|respond|answer|talk|explain|write|chat|switch)\b.*\bhinglish\b"
        r"|\bhinglish\s+(?:mein|me|main)\s+(?:bolo|batao|samjhao|baat\s+karo|jawab\s+do|reply)\b"
        r"|\bin\s+hinglish\b",
        lower,
    ):
        return "hinglish"

    # Explicit Hindi switch (Latin or Devanagari)
    if re.search(
        r"\b(?:speak|reply|respond|answer|talk|explain|write|chat|switch)\b.*\bhindi\b"
        r"|\bhindi\s+(?:mein|me|main)\s+(?:bolo|batao|samjhao|baat\s+karo|jawab\s+do|reply)\b"
        r"|\bin\s+(?:[a-z]+\s+){0,2}hindi\b",
        lower,
    ) or re.search(
        r"हिंदी\s+में\s+(?:बोलो|बताओ|समझाओ|बात\s+करो|जवाब\s+दो|लिखो)",
        text,
    ):
        return "hi"

    # Explicit English switch (Latin or Devanagari)
    if re.search(
        r"\b(?:speak|reply|respond|answer|talk|explain|write|chat|switch)\b.*\benglish\b"
        r"|\benglish\s+(?:mein|me|main)\s+(?:bolo|batao|samjhao|baat\s+karo|jawab\s+do|reply)\b"
        r"|\bin\s+(?:[a-z]+\s+){0,2}english\b",
        lower,
    ) or re.search(
        r"(?:अंग्रेजी|इंग्लिश)\s+में\s+(?:बोलो|बताओ|समझाओ|बात\s+करो|जवाब\s+दो)",
        text,
    ):
        return "en"

    return None


def analyze_utterance_language(
    text: str,
    *,
    stt_detected_language: str | None = None,
    stt_confidence: float | None = None,
    stt_is_code_switched: bool = False,
    session_preferred: DetectedLanguage | None = None,
    user_preference: LanguagePreference = "auto",
) -> LanguageAnalysis:
    """Classify utterance into 'en', 'hi', or 'hinglish' using script, lexicon, STT, and context."""
    cleaned = text.strip()
    explicit = detect_explicit_language_request(cleaned)

    dev_chars = len(_DEVANAGARI_RE.findall(cleaned))
    lat_chars = len(_LATIN_RE.findall(cleaned))
    total_alpha = dev_chars + lat_chars

    if dev_chars > 0 and lat_chars > 0:
        script: Literal["latin", "devanagari", "mixed", "other"] = "mixed"
    elif dev_chars > 0:
        script = "devanagari"
    elif lat_chars > 0:
        script = "latin"
    else:
        script = "other"

    words = _WORD_RE.findall(cleaned.lower())
    latin_words = [w for w in words if _LATIN_RE.search(w) and not _DEVANAGARI_RE.search(w)]
    hinglish_hits = [w for w in latin_words if w in _STRONG_HINGLISH_WORDS]
    lower_spaced = f" {' '.join(latin_words)} "
    bigram_hits = sum(1 for bg in _HINGLISH_BIGRAMS if f" {bg} " in lower_spaced)
    english_hits = [w for w in latin_words if w in _ENGLISH_STOPWORDS]

    stt_lang = normalize_whisper_language_tag(stt_detected_language)
    is_code_switched = bool(stt_is_code_switched)

    # 1. Mixed Devanagari + Latin text
    if script == "mixed":
        is_code_switched = True
        dev_words = [w for w in words if _DEVANAGARI_RE.search(w)]
        dev_ratio = dev_chars / max(1, total_alpha)
        has_hinglish_latin = bool(hinglish_hits) or bigram_hits > 0
        # Devanagari words carry much fewer codepoints per word than Latin tech terms
        # ("को" = 2 chars vs "programming" = 11 chars), so compare word presence too.
        if has_hinglish_latin:
            if len(dev_words) > len(hinglish_hits) and dev_ratio >= 0.20:
                detected: DetectedLanguage = "hi"
                conf = 0.9
                reason = "devanagari_dominant_code_switched"
            else:
                detected = "hinglish"
                conf = 0.88
                reason = "mixed_devanagari_hinglish"
        elif len(dev_words) >= 2 or dev_chars >= 2:
            detected = "hi"
            conf = 0.9
            reason = "devanagari_with_english_terms"
        else:
            detected = "en"
            conf = 0.8
            reason = "mixed_script_latin_dominant"
    # 2. Pure Devanagari text
    elif script == "devanagari":
        detected = "hi"
        conf = 0.97
        reason = "devanagari_script"
    # 3. Latin text (English vs Hinglish vs STT Hindi-in-Latin)
    elif script == "latin":
        hinglish_score = len(hinglish_hits) + (bigram_hits * 1.5)
        english_score = len(english_hits)
        non_neutral_latin = [w for w in latin_words if w not in _NEUTRAL_SHORT_TOKENS]

        # Short neutral utterance ("ok", "yes", "Chrome", "next") -> keep session continuity
        if (
            not non_neutral_latin
            or (len(latin_words) <= 2 and hinglish_score == 0 and english_score == 0)
        ) and session_preferred is not None:
            detected = session_preferred
            conf = 0.72
            reason = "neutral_utterance_session_continuity"
        elif hinglish_score >= 1.5 or (hinglish_score >= 1.0 and len(latin_words) <= 6):
            detected = "hinglish"
            is_code_switched = is_code_switched or bool(english_hits) or (
                len(latin_words) > len(hinglish_hits)
            )
            conf = min(0.96, 0.78 + 0.05 * hinglish_score)
            reason = "hinglish_lexical_and_bigram_markers"
        elif stt_lang == "hi" and (
            hinglish_score >= 1.0 or (stt_confidence is None or stt_confidence >= 0.55)
        ):
            # Whisper heard Hindi speech and emitted Romanized or mixed Latin words
            detected = "hinglish"
            is_code_switched = True
            conf = 0.8
            reason = "whisper_hindi_latin_transcription"
        elif hinglish_score >= 1.0 and english_score <= 1:
            detected = "hinglish"
            is_code_switched = True
            conf = 0.78
            reason = "single_hinglish_marker"
        else:
            detected = "en"
            conf = 0.9 if english_score >= 1 or stt_lang == "en" else 0.78
            reason = "english_lexical_and_script"
    else:
        detected = session_preferred or "en"
        conf = 0.6
        reason = "non_alphabetic_fallback"

    # Determine response language following policy:
    # Explicit per-turn request > Manual user preference > Detected utterance language
    if explicit is not None and explicit != "auto":
        response_lang: DetectedLanguage = explicit
    elif user_preference != "auto":
        response_lang = user_preference
    else:
        response_lang = detected

    return LanguageAnalysis(
        detected_language=detected,
        response_language=response_lang,
        script=script,
        is_code_switched=is_code_switched,
        explicit_override=explicit,
        confidence=round(conf, 3),
        reason=reason,
    )


class LanguageManager:
    """Maintains user language preferences, per-session language continuity, and telemetry."""

    def __init__(self, preference: LanguagePreference = "auto") -> None:
        self._preference: LanguagePreference = (
            preference if preference in {"auto", "en", "hi", "hinglish"} else "auto"
        )
        self._session_languages: dict[str, DetectedLanguage] = {}
        self._last_detected_language: DetectedLanguage = "en"
        self._last_response_language: DetectedLanguage = (
            "en" if self._preference == "auto" else self._preference
        )
        self._last_is_code_switched: bool = False

    @property
    def preference(self) -> LanguagePreference:
        return self._preference

    @property
    def last_detected_language(self) -> DetectedLanguage:
        return self._last_detected_language

    @property
    def last_response_language(self) -> DetectedLanguage:
        return self._last_response_language

    @property
    def last_is_code_switched(self) -> bool:
        return self._last_is_code_switched

    def set_preference(self, preference: str) -> LanguagePreference:
        cleaned = preference.strip().lower()
        if cleaned in {"auto", "en", "hi", "hinglish"}:
            self._preference = cleaned  # type: ignore[assignment]
            if cleaned != "auto":
                self._last_response_language = cleaned  # type: ignore[assignment]
        return self._preference

    def get_session_language(self, conversation_id: str | None) -> DetectedLanguage | None:
        if not conversation_id:
            return None
        return self._session_languages.get(conversation_id)

    def set_session_language(self, conversation_id: str | None, lang: DetectedLanguage) -> None:
        if conversation_id:
            self._session_languages[conversation_id] = lang

    def process_turn(
        self,
        text: str,
        *,
        conversation_id: str | None = None,
        stt_detected_language: str | None = None,
        stt_confidence: float | None = None,
        stt_is_code_switched: bool = False,
    ) -> LanguageAnalysis:
        """Analyze turn language, handle explicit overrides, and update session state."""
        session_pref = self.get_session_language(conversation_id)
        analysis = analyze_utterance_language(
            text,
            stt_detected_language=stt_detected_language,
            stt_confidence=stt_confidence,
            stt_is_code_switched=stt_is_code_switched,
            session_preferred=session_pref,
            user_preference=self._preference,
        )

        # Update session-level preferred language when an explicit language switch was requested
        # or when detected language has solid confidence (avoiding jitter on short/neutral inputs).
        if analysis.explicit_override is not None:
            if analysis.explicit_override == "auto":
                self._preference = "auto"
                self.set_session_language(conversation_id, analysis.detected_language)
            else:
                self.set_session_language(conversation_id, analysis.explicit_override)
        elif conversation_id and (
            session_pref is None or analysis.confidence >= 0.78
        ):
            self.set_session_language(conversation_id, analysis.response_language)

        self._last_detected_language = analysis.detected_language
        self._last_response_language = analysis.response_language
        self._last_is_code_switched = analysis.is_code_switched
        return analysis

    @staticmethod
    def build_response_directive(analysis: LanguageAnalysis) -> str:
        """Build a clear LLM system instruction enforcing the target response language."""
        lang = analysis.response_language
        if lang == "hi":
            return (
                "Active Response Language: Hindi (Devanagari).\n"
                "- Reply naturally in conversational Hindi using Devanagari script.\n"
                "- Keep standard English technical terms, product/app names, code identifiers, "
                "file paths, and numbers in English (e.g., Python, API, recursion, VS Code, CPU) "
                "instead of forcing awkward textbook Hindi translations.\n"
                "- Avoid overly formal or Sanskritized Hindi unless the user specifically asks."
            )
        if lang == "hinglish":
            return (
                "Active Response Language: Hinglish (Romanized Hindi + English).\n"
                "- Reply naturally in conversational Indian Hinglish using Latin script "
                "(e.g., 'Haan, recursion mein function khud ko call karta hai...').\n"
                "- Preserve English technical terminology, programming terms, app names, "
                "file paths, and numbers cleanly.\n"
                "- Sound natural, warm, and idiomatic — do not output Devanagari script unless "
                "the user asks for Hindi script."
            )
        return (
            "Active Response Language: English.\n"
            "- Reply clearly and naturally in English."
        )

    def status_snapshot(self, conversation_id: str | None = None) -> dict[str, Any]:
        """Return non-sensitive live language telemetry for API and UI."""
        session_lang = self.get_session_language(conversation_id)
        return {
            "language_preference": self._preference,
            "detected_input_language": self._last_detected_language,
            "current_response_language": (
                self._preference
                if self._preference != "auto"
                else (session_lang or self._last_response_language)
            ),
            "is_code_switched": self._last_is_code_switched,
        }
