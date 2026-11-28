"""Text normalisation that preserves meaning.

We never rewrite numbers, units or chemical names in stored text: citations must quote the
source faithfully. Normalisation is limited to encoding artefacts and whitespace.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
_PUNCT = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", " ": " ", " ": " ", " ": " ",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿­]")
_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


class TextNormalizer:
    def normalize(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFC", text)
        for src, dst in _LIGATURES.items():
            text = text.replace(src, dst)
        for src, dst in _PUNCT.items():
            text = text.replace(src, dst)
        text = _CONTROL.sub("", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _HYPHEN_BREAK.sub(r"\1\2", text)
        text = _MULTI_SPACE.sub(" ", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = _MULTI_NEWLINE.sub("\n\n", text)
        return text.strip()


def digits_to_ascii(text: str) -> str:
    """Used for comparisons only (e.g. dosage grounding), never for stored text."""
    return text.translate(_DEVANAGARI_DIGITS)


def find_repeated_lines(pages: list[list[str]], *, min_ratio: float = 0.5, edge: int = 3) -> set[str]:
    """Detect running headers/footers: lines recurring at page edges on most pages.

    Digits are masked so "Page 3" and "Page 4" count as the same line.
    """
    if len(pages) < 3:
        return set()
    counter: Counter[str] = Counter()
    for lines in pages:
        candidates = {re.sub(r"\d+", "#", ln.strip().lower()) for ln in lines[:edge] + lines[-edge:]}
        counter.update(c for c in candidates if c)
    threshold = max(2, int(len(pages) * min_ratio))
    return {line for line, count in counter.items() if count >= threshold and len(line) < 120}


def is_repeated_line(line: str, repeated: set[str]) -> bool:
    return re.sub(r"\d+", "#", line.strip().lower()) in repeated
