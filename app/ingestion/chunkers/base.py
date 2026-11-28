from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.domain.models import ChunkDraft, ParsedDocument


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: ParsedDocument) -> list[ChunkDraft]: ...


def build_index_text(title: str | None, heading_path: Sequence[str], text: str) -> str:
    """Contextual chunk header: what gets embedded and BM25-indexed (not what is displayed).

    Prepending the document title and section path lets a chunk like "Spray 2 ml/l..." be
    retrieved for "stem borer in rice" even when the crop/pest are named only in the heading.
    """
    header_parts = [p for p in [title, *heading_path] if p]
    # Avoid repeating the title when it is also the first heading.
    dedup: list[str] = []
    for p in header_parts:
        if not dedup or dedup[-1].strip().lower() != p.strip().lower():
            dedup.append(p)
    header = " > ".join(dedup)
    return f"{header}\n{text}" if header else text
