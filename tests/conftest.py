from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.core.config import Settings
from app.ingestion.enrichment.lexicon import AgriLexicon

TEST_DB_URL = os.environ.get("AGRI_RAG_TEST_DATABASE_URL")


@pytest.fixture(scope="session")
def lexicon() -> AgriLexicon:
    return AgriLexicon.load()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        app={"env": "test", "log_level": "WARNING"},
        database={"url": TEST_DB_URL or "postgresql+asyncpg://invalid:invalid@localhost:1/none"},
        paths={
            "data_dir": tmp_path / "data",
            "index_dir": tmp_path / "indexes",
            "upload_dir": tmp_path / "data" / "uploads",
            "llm_providers_file": tmp_path / "none.yaml",
        },
        embedding={"model_name": "test-hashing-embedder", "dimension": 64},
        index={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 64, "reload_check_seconds": 0},
        reranker={"provider": "none"},
        generation={"min_evidence_score": 0.2, "query_understanding_mode": "rules"},
        security={"api_key_pepper": "test-pepper-0123456789abcdef", "rate_limit_per_minute": 600,
                  "rate_limit_burst": 100},
        budget={"daily_usd_limit": 100.0, "monthly_usd_limit": 1000.0},
    )
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    return s
