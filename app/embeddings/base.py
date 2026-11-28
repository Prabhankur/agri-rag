from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class EmbeddingProvider(ABC):
    """Dense text encoder. Implementations must return L2-normalised float32 vectors so that
    inner product == cosine similarity in the FAISS index."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return array of shape (len(texts), dimension), dtype float32."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return array of shape (dimension,), dtype float32."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms
