"""Retrieval and answer-quality metrics. Pure functions — trivially unit-testable."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(relevant_flags: Sequence[bool], total_relevant: int, k: int) -> float:
    """Fraction of relevant items (labels) found in the top-k. ``total_relevant`` = #labels."""
    if total_relevant <= 0:
        return 0.0
    return min(sum(relevant_flags[:k]), total_relevant) / total_relevant


def precision_at_k(relevant_flags: Sequence[bool], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(relevant_flags[:k]) / k


def reciprocal_rank(relevant_flags: Sequence[bool]) -> float:
    for i, rel in enumerate(relevant_flags, start=1):
        if rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(gains: Sequence[float], ideal_gains: Sequence[float], k: int) -> float:
    """Graded NDCG with gain (2^g - 1) and log2 discount."""

    def dcg(values: Sequence[float]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values[:k]))

    ideal = dcg(sorted(ideal_gains, reverse=True))
    return dcg(gains) / ideal if ideal > 0 else 0.0


def citation_precision(cited_relevant: Sequence[bool]) -> float | None:
    """Share of citations that point to a labelled-relevant source. None if nothing cited."""
    return sum(cited_relevant) / len(cited_relevant) if cited_relevant else None


def fact_recall(answer_text: str, expected_facts: Sequence[str]) -> float | None:
    """Share of expected key phrases present verbatim (case-insensitive) in the answer."""
    if not expected_facts:
        return None
    low = answer_text.lower()
    return sum(1 for f in expected_facts if f.lower() in low) / len(expected_facts)


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]


def mean(values: Sequence[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None
