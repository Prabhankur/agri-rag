"""Evaluation dataset schema (JSONL, one item per line).

Relevance is labelled against *documents and text spans*, not chunk ids, because chunk ids change
whenever documents are re-ingested or chunking parameters change. A retrieved chunk is relevant
to a label when it belongs to a document whose ``source_uri`` matches and (if given) its text
contains ``must_contain``.

Items must be manually validated by a domain expert (``validated_by``) before results are
reported; the runner refuses unvalidated items unless explicitly told otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class RelevanceLabel(BaseModel):
    source_uri: str
    must_contain: str | None = None
    grade: int = Field(2, ge=1, le=3, description="1 = partially, 2 = relevant, 3 = directly answers")


class EvalItem(BaseModel):
    id: str
    query: str
    language: str | None = None
    relevant: list[RelevanceLabel] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list, description="Key phrases a correct answer contains")
    must_not_contain: list[str] = Field(default_factory=list, description="e.g. a chemical not registered for the crop")
    must_abstain: bool = False
    tags: list[str] = Field(default_factory=list)
    validated_by: str | None = None
    validated_on: str | None = None
    notes: str | None = None


def load_dataset(path: Path, *, allow_unvalidated: bool = False) -> list[EvalItem]:
    items: list[EvalItem] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            item = EvalItem.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{path}:{n}: invalid item: {exc}") from exc
        if not item.validated_by and not allow_unvalidated:
            raise ValueError(
                f"{path}:{n}: item '{item.id}' has no 'validated_by'. Results must be computed on "
                "expert-validated items (use --allow-unvalidated only for smoke tests)."
            )
        items.append(item)
    return items
