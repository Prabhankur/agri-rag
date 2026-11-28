"""BM25 keyword index (bm25s: pure-numpy sparse matrices, fast, serialisable, no JVM).

bm25s cannot append documents to an existing index, so the sparse index is rebuilt from
Postgres on every index version. Tokenising + indexing ~10^5 chunks takes seconds, which is
acceptable for batch ingestion; see ARCHITECTURE.md for the Elasticsearch/OpenSearch path when
the corpus or update frequency outgrows this.
"""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import numpy as np

from app.core.exceptions import IndexCorruptedError
from app.retrieval.sparse.tokenizer import AgriTokenizer


class BM25Index:
    def __init__(self, retriever: bm25s.BM25 | None, chunk_ids: np.ndarray, tokenizer: AgriTokenizer):
        self._retriever = retriever
        self.chunk_ids = chunk_ids.astype(np.int64)
        self._pos = {int(cid): i for i, cid in enumerate(self.chunk_ids.tolist())}
        self.tokenizer = tokenizer
        self._vocab: dict[str, int] = dict(retriever.vocab_dict) if retriever is not None else {}

    @classmethod
    def build(
        cls,
        chunk_ids: list[int],
        texts: list[str],
        tokenizer: AgriTokenizer,
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> BM25Index:
        if not texts:
            return cls(None, np.array([], dtype=np.int64), tokenizer)
        corpus = [tokenizer.tokenize(t) or ["__empty__"] for t in texts]
        retriever = bm25s.BM25(k1=k1, b=b)
        retriever.index(corpus, show_progress=False)
        return cls(retriever, np.asarray(chunk_ids, dtype=np.int64), tokenizer)

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def search(
        self, query: str, k: int, allowed_ids: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        if self._retriever is None or k <= 0:
            return []
        tokens = [t for t in self.tokenizer.tokenize(query) if t in self._vocab]
        if not tokens:
            return []
        scores = self._retriever.get_scores(tokens)
        if allowed_ids is not None:
            mask = np.zeros(len(scores), dtype=bool)
            pos = [self._pos[i] for i in allowed_ids.tolist() if i in self._pos]
            mask[pos] = True
            scores = np.where(mask, scores, 0.0)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.chunk_ids[i]), float(scores[i])) for i in top if scores[i] > 0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "chunk_ids.npy", self.chunk_ids)
        if self._retriever is not None:
            self._retriever.save(str(directory / "bm25"), show_progress=False)
        (directory / "bm25_meta.json").write_text(json.dumps({"empty": self._retriever is None}))

    @classmethod
    def load(cls, directory: Path, tokenizer: AgriTokenizer) -> BM25Index:
        try:
            meta = json.loads((directory / "bm25_meta.json").read_text())
            chunk_ids = np.load(directory / "chunk_ids.npy", allow_pickle=False)
            retriever = None
            if not meta.get("empty"):
                retriever = bm25s.BM25.load(str(directory / "bm25"), show_progress=False)
        except (OSError, ValueError, KeyError) as exc:
            raise IndexCorruptedError(f"Cannot load BM25 index from {directory}: {exc}") from exc
        return cls(retriever, chunk_ids, tokenizer)
