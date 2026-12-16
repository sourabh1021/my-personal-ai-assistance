"""Configurable Indian-English & developer contextual vocabulary for Whisper decoding hints."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_CONTEXT_VOCABULARY: tuple[str, ...] = (
    "JARVIS",
    "ChatGPT",
    "Groq",
    "Python",
    "JavaScript",
    "VS Code",
    "Visual Studio Code",
    "GitHub",
    "YouTube",
    "Google",
    "Google Chrome",
    "Microsoft",
    "Windows",
    "RNSIT",
    "Bengaluru",
    "Karnataka",
    "Artificial Intelligence",
    "Machine Learning",
    "Deep Learning",
    "Computer Vision",
    "FastAPI",
    "React",
    "Electron",
    "MongoDB",
    "PostgreSQL",
    "playback",
    "playlist",
    "pause",
    "resume",
    "unpause",
    "skip",
    "track",
    "rewind",
    "fast-forward",
    "volume",
    "mute",
    "unmute",
    "Arijit Singh",
    "previous",
    "replay",
    "repeat",
)


@dataclass(slots=True)
class VoiceVocabulary:
    """Manages contextual ASR hint terms without forced post-decode dictionary rewriting."""

    base_terms: tuple[str, ...] = DEFAULT_CONTEXT_VOCABULARY
    custom_terms: list[str] = field(default_factory=list)

    def all_terms(self) -> list[str]:
        """Return deduplicated ordered vocabulary terms preserving custom extensions."""
        seen: set[str] = set()
        merged: list[str] = []
        for term in (*self.base_terms, *self.custom_terms):
            cleaned = str(term).strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                merged.append(cleaned)
        return merged

    def set_custom_terms(self, terms: list[str]) -> list[str]:
        """Update custom vocabulary additions safely."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for t in terms:
            val = str(t).strip()
            if val and val.lower() not in seen:
                seen.add(val.lower())
                cleaned.append(val)
        self.custom_terms = cleaned
        return self.all_terms()

    def build_whisper_prompt(
        self, max_chars: int = 560, *, language_mode: str = "auto"
    ) -> str:
        """Build a compact multilingual Whisper prompt within Whisper's token budget."""
        if language_mode == "en":
            prefix = "Indian English and conversational Windows commands. Key terms: "
        else:
            prefix = (
                "English, Hindi (हिंदी), and Hinglish Windows commands. "
                "Preserve technical terms: "
            )
        terms_out: list[str] = []
        running = len(prefix)
        for term in self.all_terms():
            addition = (", " if terms_out else "") + term
            if running + len(addition) + 1 > max_chars:
                break
            terms_out.append(term)
            running += len(addition)
        if not terms_out:
            return "English, Hindi, and Hinglish Windows assistant commands."
        return f"{prefix}{', '.join(terms_out)}."
