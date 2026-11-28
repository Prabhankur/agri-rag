"""Token counting, sentence splitting and agricultural recommendation cue detection."""

from __future__ import annotations

import re
from typing import Protocol

_LATIN_WORD = re.compile(r"[A-Za-z0-9]+(?:[.,'][A-Za-z0-9]+)*")
_DEV_WORD = re.compile(r"[ऀ-ॿ]+")
_PUNCT = re.compile(r"[^\sA-Za-z0-9ऀ-ॿ]")


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """Fast approximation of XLM-R/SentencePiece token counts (used by bge-m3).

    Calibrated loosely: ~1.3 tokens per Latin word, ~2.5 per Devanagari word, 1 per symbol.
    Chunk sizes are targets, not hard limits, so approximation error is acceptable; use
    :class:`HFTokenCounter` when exact counts matter.
    """

    def count(self, text: str) -> int:
        latin = len(_LATIN_WORD.findall(text))
        dev = len(_DEV_WORD.findall(text))
        punct = len(_PUNCT.findall(text))
        return int(latin * 1.3 + dev * 2.5 + punct * 0.8) + 1


class HFTokenCounter:
    """Exact counts with the embedding model's own tokenizer (requires `transformers`)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer  # lazy: heavy optional dependency

        self._tok = AutoTokenizer.from_pretrained(model_name)

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))


_ABBREV_END = re.compile(
    r"(?:\b(?:e\.g|i\.e|viz|a\.i|approx|cv|var|spp|sp|no|dr|fig|tab|ltd|govt|dept|vs|"
    r"conc|wt|vol|resp|st)\.|\b[A-Z]\.)$",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+(?=[\"'(\[]?[A-Z0-9ऀ-ॿ])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


# --- Recommendation cue detection --------------------------------------------------------
_NUM = r"\d+(?:[.,]\d+)?(?:\s*(?:-|–|to)\s*\d+(?:[.,]\d+)?)?"
_UNIT = (
    r"(?:ml|mL|g|gm|gms|grams?|kg|kgs|l|lit|litres?|liters?|q|qtl|quintals?|t|tonnes?|ppm|%|"
    r"मि\.?\s?ली\.?|ग्राम|कि\.?\s?ग्रा\.?|किलोग्राम|लीटर)"
)
_PER = (
    r"(?:ha|hectare|acre|plant|tree|kg(?:\s+seed)?|l(?:itre|iter)?(?:\s+of\s+water)?|"
    r"100\s*(?:l|litres?|liters?)|m2|sq\.?\s*m|हे\.?|हेक्टेयर|एकड़|लीटर(?:\s+पानी)?)"
)
DOSE_PATTERN = re.compile(
    rf"{_NUM}\s*{_UNIT}\s*(?:a\.?\s?i\.?\s*)?(?:(?:N|P|K|P2O5|K2O|Zn|S|ZnSO4)\s*)?(?:/|per|प्रति)\s*{_PER}"
    rf"|{_NUM}\s*%\s*(?:EC|SC|WP|WG|WDG|SL|SG|GR|G|CS|EW|OD|FS|DS|ZC)\b"
    rf"|\b\d+(?:\.\d+)?\s*(?:g|kg|ml|l)\s*a\.?\s?i\.?",
    re.IGNORECASE,
)
APPLICATION_CUES = re.compile(
    r"\b(spray|sprays|spraying|apply|applied|application|drench|seed treatment|treat (the )?seed|"
    r"dose|dosage|broadcast|top[- ]dress|dilute|mix(ed)? (with|in)|recommended)\b"
    r"|छिड़काव|छिडकाव|प्रयोग करें|मात्रा|बीजोपचार|उपचारित",
    re.IGNORECASE,
)
SAFETY_CUES = re.compile(
    r"\b(precautions?|caution|waiting period|pre-?harvest interval|phi|do not|avoid|toxic|"
    r"protective|gloves|mask|re-?entry|antidote|first aid|poison(ous)?|withdrawal period|"
    r"not (be )?(used|applied|sprayed))\b"
    r"|सावधानी|प्रतीक्षा अवधि|न करें|ज़हरीला|जहरीला",
    re.IGNORECASE,
)


def has_dose(text: str) -> bool:
    return bool(DOSE_PATTERN.search(text))


def is_recommendation_core(text: str, has_agri_input: bool) -> bool:
    """A block that states a dose, or names an input together with how to apply it."""
    return has_dose(text) or (has_agri_input and bool(APPLICATION_CUES.search(text)))


def is_recommendation_continuation(text: str) -> bool:
    return bool(has_dose(text) or APPLICATION_CUES.search(text) or SAFETY_CUES.search(text))
