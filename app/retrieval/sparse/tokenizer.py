"""Agriculture-aware tokenizer for BM25.

Generic tokenizers break exactly the terms that matter most here:
* chemical names: "lambda-cyhalothrin", "2,4-D", "copper oxychloride 50% WP"
* variety codes: "PR 126", "HD-3086", "Pusa Basmati 1121"
* formulations / strengths: "20% SC", "5 EC"
We keep compound tokens AND their parts, join letter+number codes ("hd 3086" → "hd3086"),
handle Devanagari words, and drop a small bilingual stop-word list.
"""

from __future__ import annotations

import re
import unicodedata

_STOP_EN = frozenset(
    "a an the and or of in on at to for with by from as is are was were be been being this that "
    "these those it its into than then there their them they he she we you your our can could "
    "should would may might will shall do does did done how what when where which who whom why "
    "about over under also not no yes if any all some such per via".split(" ")
)
_STOP_HI = frozenset(
    "का के की को में से पर और या है हैं था थे थी हो होता होती होते एक यह वह ये वे इस उस इन उन "
    "भी तो ही लिए कि जो कर करें करना किया कैसे क्या कब कहाँ".split(" ")
)
# Romanised Hindi function words common in farmer queries ("gehun me khad kab dalein").
_STOP_ROMAN_HI = frozenset("me mein ka ke ki ko se par aur hai hain kya kaise kab kahan liye".split(" "))

_TOKEN = re.compile(
    r"\d+(?:,\d+)*-[a-z]+\b"          # chemical names like 2,4-d
    r"|\d+(?:[.,]\d+)*%?"              # numbers, decimals, percentages
    r"|[a-z]+(?:[-'][a-z0-9]+)*"       # words incl. hyphenated compounds
    "|[\u0900-\u097F]+"                # Devanagari words (incl. matras)
)
_CODE = re.compile(r"\b([a-z]{1,6})[\s\-]?(\d{2,5})\b")
_FORMULATION = re.compile(r"\b(\d+(?:\.\d+)?)\s*%?\s*(ec|sc|wp|wg|wdg|sl|sg|gr|cs|ew|od|fs|ds|zc)\b")


class AgriTokenizer:
    def __init__(self, extra_stopwords: set[str] | None = None) -> None:
        self.stop = _STOP_EN | _STOP_HI | _STOP_ROMAN_HI | (extra_stopwords or set())

    def tokenize(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text).lower()
        tokens: list[str] = []
        for tok in _TOKEN.findall(text):
            if tok in self.stop:
                continue
            tokens.append(tok)
            if "-" in tok:  # "lambda-cyhalothrin" → also "lambda", "cyhalothrin"
                tokens.extend(p for p in tok.split("-") if p and p not in self.stop)
        for letters, digits in _CODE.findall(text):
            tokens.append(f"{letters}{digits}")
        for strength, form in _FORMULATION.findall(text):
            tokens.append(f"{strength}{form}")
        return tokens
