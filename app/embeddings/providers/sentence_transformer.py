"""bge-m3 (or any sentence-transformers model) embedding provider.

BAAI/bge-m3: multilingual (100+ languages incl. Hindi), 1024-dim dense vectors, up to 8192
input tokens. Only its dense head is used here; BM25 provides the lexical signal. The model is
loaded lazily so importing the app (tests, CLI) does not pull torch into memory.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from app.core.config import EmbeddingSettings
from app.core.exceptions import EmbeddingError
from app.embeddings.base import EmbeddingProvider, l2_normalize


class SentenceTransformerEmbedding(EmbeddingProvider):
    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    @property
    def dimension(self) -> int:
        return self.settings.dimension

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:  # pragma: no cover - depends on optional extra
                        raise EmbeddingError(
                            "sentence-transformers is not installed; pip install '.[ml]'"
                        ) from exc
                    model = SentenceTransformer(self.settings.model_name, device=self.settings.device)
                    model.max_seq_length = self.settings.max_seq_length
                    dim = model.get_sentence_embedding_dimension()
                    if dim != self.settings.dimension:
                        raise EmbeddingError(
                            f"Model {self.settings.model_name} has dimension {dim}, "
                            f"config says {self.settings.dimension}"
                        )
                    self._model = model
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        with self._lock:  # torch modules are not guaranteed thread-safe for concurrent encode
            vectors = model.encode(
                texts,
                batch_size=self.settings.batch_size,
                normalize_embeddings=self.settings.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return l2_normalize(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._encode([self.settings.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.settings.query_prefix + text])[0]
