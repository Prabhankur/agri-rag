"""Smoke tests against the real bge-m3 and bge-reranker-v2-m3 models.

Skipped unless AGRI_RAG_RUN_ML_TESTS=1 (needs `pip install '.[ml]'` and ~3 GB of model downloads).
They check wiring and basic multilingual sanity, not retrieval quality — use the evaluation suite
for that.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from app.core.config import EmbeddingSettings, RerankerSettings

pytestmark = [
    pytest.mark.ml,
    pytest.mark.skipif(os.environ.get("AGRI_RAG_RUN_ML_TESTS") != "1", reason="set AGRI_RAG_RUN_ML_TESTS=1"),
]


def test_bge_m3_embeddings_are_normalised_and_cross_lingual():
    from app.embeddings.providers.sentence_transformer import SentenceTransformerEmbedding

    emb = SentenceTransformerEmbedding(EmbeddingSettings())
    docs = emb.embed_documents(["Wheat yellow rust management", "Harvesting and storage of potatoes"])
    assert docs.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    q = emb.embed_query("गेहूं में पीला रतुआ")  # Hindi: yellow rust in wheat
    assert float(docs[0] @ q) > float(docs[1] @ q)


async def test_cross_encoder_ranks_relevant_passage_higher():
    from app.retrieval.reranking.cross_encoder import CrossEncoderScorer

    scorer = CrossEncoderScorer(RerankerSettings())
    s = await scorer.score("how to control stem borer in rice",
                           ["Stem borer in rice can be managed by ...", "Mango flowering season in Konkan"])
    assert min(s) >= 0.0 and max(s) <= 1.0 and s[0] > s[1]
