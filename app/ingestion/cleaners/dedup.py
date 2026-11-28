"""Exact and near-duplicate detection.

* Exact: SHA-256 over raw bytes (same file) and over normalised text (same content, different
  file wrapper, e.g. a PDF re-exported with new metadata).
* Near-duplicate: 64-bit SimHash over word 3-shingles, compared by Hamming distance. Catches
  the same advisory republished with minor edits by different KVKs.
"""

from __future__ import annotations

import hashlib
import re

_WORD = re.compile(r"[0-9A-Za-zऀ-ॿ]+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_fingerprint(text: str) -> str:
    canonical = " ".join(_WORD.findall(text.lower()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def simhash64(text: str, shingle: int = 3) -> int:
    words = _WORD.findall(text.lower())
    if not words:
        return 0
    grams = (
        [" ".join(words[i : i + shingle]) for i in range(len(words) - shingle + 1)]
        if len(words) >= shingle
        else [" ".join(words)]
    )
    vector = [0] * 64
    for gram in grams:
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            vector[bit] += 1 if (h >> bit) & 1 else -1
    value = 0
    for bit in range(64):
        if vector[bit] > 0:
            value |= 1 << bit
    return value


def to_signed64(value: int) -> int:
    """Postgres BIGINT is signed; store the unsigned 64-bit simhash in two's complement."""
    return value - (1 << 64) if value >= (1 << 63) else value


def from_signed64(value: int) -> int:
    return value + (1 << 64) if value < 0 else value


def hamming(a: int, b: int) -> int:
    return (from_signed64(a) ^ from_signed64(b)).bit_count()


def find_near_duplicate(
    simhash: int, candidates: list[tuple[int, int]], max_distance: int
) -> int | None:
    best: tuple[int, int] | None = None
    for doc_id, other in candidates:
        d = hamming(simhash, other)
        if d <= max_distance and (best is None or d < best[1]):
            best = (doc_id, d)
    return best[0] if best else None
