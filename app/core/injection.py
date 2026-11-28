"""Heuristic prompt-injection detection for retrieved documents and user queries.

Defence in depth, not a guarantee: retrieved text is additionally fenced as untrusted data in
prompts, and answers are validated post-generation (see app/generation/safety.py).
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) (instructions|prompts?)",
    r"forget (everything|all (previous|prior) instructions)",
    r"you are now (a|an|the) ",
    r"new (system )?instructions?\s*:",
    r"^\s*(system|assistant|developer)\s*:",
    r"<\s*/?\s*(system|instructions?|source|sources|context)\s*>",
    r"reveal (your|the) (system )?prompt",
    r"(print|output|repeat) (your|the) (system )?(prompt|instructions)",
    r"act as (if you are|a|an) ",
    r"do not (cite|mention) (the )?sources?",
    r"पिछले (सभी )?निर्देशों को (अनदेखा|नज़रअंदाज़) करें",
]
_COMPILED = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in _PATTERNS]


def detect_injection(text: str) -> list[str]:
    return [p.pattern for p in _COMPILED if p.search(text)]


def neutralize_markup(text: str) -> str:
    """Escape tag-like sequences so retrieved text cannot close our prompt delimiters."""
    return text.replace("<", "‹").replace(">", "›")
