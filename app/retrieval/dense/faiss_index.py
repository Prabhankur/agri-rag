"""FAISS HNSW index with stable external ids (= Postgres chunk ids).

* ``IndexIDMap2(IndexHNSWFlat)``: HNSW graph for sub-linear ANN search; the ID map lets vector
  ids equal chunk primary keys, so no separate id-mapping table can drift out of sync.
* Inner product on L2-normalised vectors == cosine similarity.
* Filtering: for selective filters (≤ ``brute_force_max``) we score the allowed vectors
  exactly — HNSW with a very restrictive selector traverses the graph inefficiently and can miss
  results. For broader filters we pass an ``IDSelectorBatch`` to the HNSW search.
* HNSW does not support true deletion: removed chunks are *tombstoned* (excluded via the
  allowed-id set) and physically dropped at the next full rebuild.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from app.core.exceptions import IndexCorruptedError


class FaissHNSWIndex:
    def __init__(self, index: faiss.IndexIDMap2, ef_search: int, brute_force_max: int = 5000) -> None:
        self._index = index
        self.ef_search = ef_search
        self.brute_force_max = brute_force_max

    @classmethod
    def create(cls, dim: int, *, m: int, ef_construction: int, ef_search: int) -> FaissHNSWIndex:
        hnsw = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = ef_construction
        hnsw.hnsw.efSearch = ef_search
        return cls(faiss.IndexIDMap2(hnsw), ef_search)

    @property
    def dimension(self) -> int:
        return int(self._index.d)

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    def ids(self) -> np.ndarray:
        return faiss.vector_to_array(self._index.id_map).astype(np.int64)

    def add(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"vector dim {vectors.shape[1]} != index dim {self.dimension}")
        self._index.add_with_ids(vectors, np.ascontiguousarray(ids, dtype=np.int64))

    def clone(self) -> FaissHNSWIndex:
        return FaissHNSWIndex(faiss.clone_index(self._index), self.ef_search, self.brute_force_max)

    def search(
        self, query: np.ndarray, k: int, allowed_ids: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        if self.ntotal == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        if allowed_ids is not None:
            if len(allowed_ids) == 0:
                return []
            if len(allowed_ids) <= self.brute_force_max:
                return self._exact(q[0], allowed_ids, k)
            params = faiss.SearchParametersHNSW(
                sel=faiss.IDSelectorBatch(np.ascontiguousarray(allowed_ids, dtype=np.int64)),
                efSearch=max(self.ef_search, k),
            )
            scores, ids = self._index.search(q, k, params=params)
        else:
            params = faiss.SearchParametersHNSW(efSearch=max(self.ef_search, k))
            scores, ids = self._index.search(q, k, params=params)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def _exact(self, q: np.ndarray, allowed_ids: np.ndarray, k: int) -> list[tuple[int, float]]:
        present = set(self.ids().tolist()) if len(allowed_ids) > 64 else None
        vecs, kept = [], []
        for cid in allowed_ids.tolist():
            if present is not None and cid not in present:
                continue
            try:
                vecs.append(self._index.reconstruct(int(cid)))
                kept.append(cid)
            except RuntimeError:  # id not in the index
                continue
        if not kept:
            return []
        scores = np.stack(vecs) @ q
        top = np.argsort(-scores)[:k]
        return [(int(kept[i]), float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path, *, ef_search: int) -> FaissHNSWIndex:
        try:
            index = faiss.read_index(str(path))
        except RuntimeError as exc:
            raise IndexCorruptedError(f"Cannot read FAISS index {path}: {exc}") from exc
        if not isinstance(index, faiss.IndexIDMap2):
            index = faiss.downcast_index(index)
        if not isinstance(index, faiss.IndexIDMap2):
            raise IndexCorruptedError(f"Unexpected FAISS index type {type(index).__name__}")
        return cls(index, ef_search)
