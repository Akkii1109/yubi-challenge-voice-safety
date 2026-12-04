"""Streaming adversarial text canonicalizer & cross-chunk ASR buffer."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict

# Confusable Cyrillic/Greek/fullwidth homoglyphs mapped to ASCII equivalents.
_HOMOGLYPH_MAP: Dict[int, str] = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic а
        "\u0435": "e",  # Cyrillic е
        "\u043e": "o",  # Cyrillic о
        "\u0440": "p",  # Cyrillic р
        "\u0441": "c",  # Cyrillic с
        "\u0443": "y",  # Cyrillic у
        "\u0445": "x",  # Cyrillic х
        "\u0456": "i",  # Cyrillic і
        "\u03b1": "a",  # Greek α
        "\u03bf": "o",  # Greek ο
        "\u200b": "",   # Zero-width space
        "\u200c": "",   # ZWNJ
        "\u200d": "",   # ZWJ
        "\ufeff": "",   # BOM
        "\u00ad": "",   # Soft hyphen
    }
)

_NUMBER_WORDS: Dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_LEET_MAP: Dict[str, str] = {
    "@": "a",
    "$": "s",
    "!": "i",
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
}

_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACED_SINGLE_CHARS_RE = re.compile(r"(?<=\b[a-zA-Z0-9])(?:[\s._-](?=[a-zA-Z0-9]\b))+")
_SPOKEN_DIGITS_RUN_RE = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[\s,-]*){3,}",
    re.IGNORECASE,
)


def _replace_spoken_digits(match: re.Match[str]) -> str:
    tokens = re.findall(r"[a-zA-Z]+", match.group(0).lower())
    return "".join(_NUMBER_WORDS[t] for t in tokens if t in _NUMBER_WORDS)


def canonicalize_text(text: str) -> str:
    """Normalize Unicode homoglyphs, zero-width obfuscation, and whitespace."""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text).translate(_HOMOGLYPH_MAP)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def canonicalize_for_pii(text: str) -> str:
    """Convert spoken digit runs and spaced characters into compact sequences for PII checks."""
    base = canonicalize_text(text)
    with_digits = _SPOKEN_DIGITS_RUN_RE.sub(_replace_spoken_digits, base)
    # Collapse separators inside digit runs like "4111-2222 3333 4444" or "4 1 1 1"
    collapsed = _SPACED_SINGLE_CHARS_RE.sub("", with_digits)
    return collapsed


def canonicalize_for_policy(text: str) -> str:
    """Normalize obfuscated policy-violating words (e.g. 'k.i.l.l', 'a r r e s t', leetspeak)."""
    base = canonicalize_text(text).lower()
    # Collapse single-letter obfuscations such as "p.o.l.i.c.e" or "a r r e s t"
    de_spaced = _SPACED_SINGLE_CHARS_RE.sub("", base)
    # Only convert leet symbols inside alphabetic contexts so numbers aren't corrupted
    tokens = de_spaced.split(" ")
    cleaned_tokens = []
    for tok in tokens:
        if any(c.isalpha() for c in tok):
            cleaned_tokens.append("".join(_LEET_MAP.get(c, c) for c in tok))
        else:
            cleaned_tokens.append(tok)
    return " ".join(cleaned_tokens)


class StreamingTurnBuffer:
    """Per-call/speaker overlap window to detect split-chunk violations across ASR chunks."""

    __slots__ = ("_overlap_chars", "_tails")

    def __init__(self, overlap_chars: int = 48) -> None:
        self._overlap_chars = overlap_chars
        self._tails: Dict[str, str] = {}

    def push_and_window(self, key: str, text: str) -> str:
        prev_tail = self._tails.get(key, "")
        combined = f"{prev_tail} {text}".strip() if prev_tail else text
        self._tails[key] = text[-self._overlap_chars :]
        return combined

    def push_and_seam(self, key: str, text: str, head_chars: int = 48) -> tuple[str, str]:
        """Update tail and return (prev_tail, boundary_seam_only)."""
        prev_tail = self._tails.get(key, "")
        self._tails[key] = text[-self._overlap_chars :]
        if not prev_tail:
            return "", ""
        return prev_tail, f"{prev_tail} {text[:head_chars]}"

    def clear(self, key: str) -> None:
        self._tails.pop(key, None)
