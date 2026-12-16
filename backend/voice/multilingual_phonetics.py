"""Language-aware Devanagari detection and phonetic Romanization for TTS & viseme sync."""

from __future__ import annotations

import re

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_DEV_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "अं": "am",
    "अः": "ah",
}

_DEV_MATRAS: dict[str, str] = {
    "ा": "aa",
    "ि": "i",
    "ी": "ee",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ं": "n",
    "ँ": "n",
    "ः": "h",
    "्": "",  # virama suppresses inherent 'a'
    "़": "",
}

_DEV_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
}

_DEV_DIGITS: dict[str, str] = {
    "०": "0",
    "१": "1",
    "२": "2",
    "३": "3",
    "४": "4",
    "५": "5",
    "६": "6",
    "७": "7",
    "८": "8",
    "९": "9",
}


def has_devanagari(text: str) -> bool:
    """Return True if *text* contains any Devanagari character."""
    return bool(_DEVANAGARI_RE.search(text))


def devanagari_to_roman_hinglish(text: str) -> str:
    """Convert Devanagari into readable phonetic Romanized Hindi, keeping English/numbers."""
    if not text or not has_devanagari(text):
        return text

    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "।" or ch == "॥":
            out.append(".")
            i += 1
            continue
        if ch in _DEV_DIGITS:
            out.append(_DEV_DIGITS[ch])
            i += 1
            continue
        if ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
            i += 1
            continue
        if ch in _DEV_CONSONANTS:
            cons = _DEV_CONSONANTS[ch]
            nxt = text[i + 1] if i + 1 < n else ""
            # Handle nukta after consonant (e.g. ज + ़ -> z, फ + ़ -> f)
            if nxt == "़":
                nukta_map = {
                    "क": "q",
                    "ख": "kh",
                    "ग": "gh",
                    "ज": "z",
                    "ड": "r",
                    "ढ": "rh",
                    "फ": "f",
                }
                cons = nukta_map.get(ch, cons)
                i += 1
                nxt = text[i + 1] if i + 1 < n else ""
            out.append(cons)
            if nxt == "्":
                i += 2
                continue
            if nxt in _DEV_MATRAS:
                out.append(_DEV_MATRAS[nxt])
                i += 2
                continue
            # Inherent schwa 'a' unless word-final consonant with >1 char
            next_is_dev = bool(nxt and ("\u0900" <= nxt <= "\u097f") and nxt not in {"।", "॥"})
            if next_is_dev or len(out) == 1:
                out.append("a")
            i += 1
            continue
        if ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1

    joined = "".join(out)
    return re.sub(r"\s+", " ", joined).strip()
