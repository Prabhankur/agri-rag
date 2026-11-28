"""Cross-encoder reranker (default: BAAI/bge-reranker-v2-m3, multilingual incl. Hindi).

A cross-encoder reads query and passage *jointly*, which is far more precise than comparing two
independently computed embeddings, at the cost of one forward pass per pair — affordable for
the 10 candidates we rerank. Raw logits are mapped to [0, 1] with a sigmoid so the score can be
combined with metadata signals and compared to an abstention threshold.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Sequence

from app.core.config import RerankerSettings
from app.core.exceptions import RetrievalError
from app.retrieval.reranking.base import RelevanceScorer


class CrossEncoderScorer(RelevanceScorer):
    name = "cross_encoder"

    def __init__(self, settings: RerankerSettings) -> None:
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import CrossEncoder
                    except ImportError as exc:  # pragma: no cover
                        raise RetrievalError("sentence-transformers not installed; pip install '.[ml]'") from exc
                    self._model = CrossEncoder(
                        self.settings.model_name,
                        max_length=self.settings.max_length,
                        device=self.settings.device,
                    )
        return self._model

    def _predict(self, query: str, passages: Sequence[str]) -> list[float]:
        model = self._load()
        with self._lock:
            logits = model.predict(
                [(query, p) for p in passages],
                batch_size=self.settings.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._predict, query, passages)
