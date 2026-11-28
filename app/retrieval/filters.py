"""In-memory chunk metadata used for pre-filtering both retrievers and for diversity limits."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from app.domain.models import ChunkMeta, MetadataFilter


class ChunkMetadataStore:
    def __init__(self, metas: Iterable[ChunkMeta]) -> None:
        self._by_id: dict[int, ChunkMeta] = {m.chunk_id: m for m in metas}
        self._all_ids = np.fromiter(self._by_id.keys(), dtype=np.int64, count=len(self._by_id))

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, chunk_id: int) -> bool:
        return chunk_id in self._by_id

    def get(self, chunk_id: int) -> ChunkMeta | None:
        return self._by_id.get(chunk_id)

    def all(self) -> Iterable[ChunkMeta]:
        return self._by_id.values()

    @property
    def ids(self) -> np.ndarray:
        return self._all_ids

    def allowed_ids(self, flt: MetadataFilter, *, mode: str) -> np.ndarray:
        """Ids satisfying the filter.

        ``strict``: a chunk must carry a matching value for every filtered field.
        ``soft``:   a chunk with *no* value for a field (generic / national guidance) passes;
                    a chunk explicitly tagged with a *different* value is excluded.
        Source and document type filters are always strict.
        """
        strict = mode == "strict"
        out = []
        for m in self._by_id.values():
            if flt.source_types and m.source_type not in flt.source_types:
                continue
            if flt.document_types and m.document_type not in flt.document_types:
                continue
            # Undated chunks pass a date filter only in soft mode.
            if flt.min_publication_year and (
                (m.publication_year is None and strict)
                or (m.publication_year is not None and m.publication_year < flt.min_publication_year)
            ):
                continue
            if not _match(flt.crops, m.crops, strict):
                continue
            if not _match(flt.states, m.states, strict):
                continue
            if not _match(flt.seasons, m.seasons, strict):
                continue
            out.append(m.chunk_id)
        return np.asarray(out, dtype=np.int64)


def _match(wanted: set[str], have: tuple[str, ...], strict: bool) -> bool:
    if not wanted:
        return True
    if not have:
        return not strict
    return bool(wanted.intersection(have))
