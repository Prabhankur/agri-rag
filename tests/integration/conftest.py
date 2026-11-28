"""Integration fixtures: a real PostgreSQL database migrated with Alembic.

Set AGRI_RAG_TEST_DATABASE_URL (e.g. postgresql+asyncpg://agri:pw@localhost:5432/agri_rag_test).
The schema is dropped and re-created by running migrations down/up once per session, and all
tables are truncated before each test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.core.config import Settings
from app.database.session import Database
from app.services.container import Container, build_container
from tests.conftest import TEST_DB_URL
from tests.fakes import HashingEmbedder, OverlapScorer, ScriptedProvider, provider_config
from tests.fixtures.synthetic import ADVISORY_HTML, ADVISORY_MD, REGISTRATION_CSV, make_pdf_bytes

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def pytest_collection_modifyitems(config, items):
    if TEST_DB_URL:
        return
    skip = pytest.mark.skip(reason="AGRI_RAG_TEST_DATABASE_URL not set")
    for item in items:
        if "integration" in str(item.fspath):
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def migrated_database():
    if not TEST_DB_URL:
        yield
        return
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.attributes["database_url"] = TEST_DB_URL
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    yield


_TABLES = "documents, chunks, chunk_embeddings, ingestion_jobs, ingestion_events, index_versions, api_keys, query_logs, llm_usage"


@pytest.fixture
async def db(settings: Settings):
    database = Database(settings.database)
    async with database.engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {_TABLES} RESTART IDENTITY CASCADE"))
    yield database
    await database.dispose()


@pytest.fixture
def llm_provider() -> ScriptedProvider:
    return ScriptedProvider(provider_config("primary", 1, max_retries=0))


@pytest.fixture
async def container(settings: Settings, db: Database, llm_provider: ScriptedProvider) -> Container:
    c = build_container(
        settings, embedder=HashingEmbedder(dim=64), relevance_scorer=OverlapScorer(),
        llm_providers=[llm_provider], db=db,
    )
    await c.startup(recover_index=False)
    yield c
    await c.ingestion_service.shutdown()


@pytest.fixture
def corpus(settings: Settings) -> dict[str, Path]:
    """Write the synthetic fixtures into the data dir, one folder per source."""
    root = settings.paths.data_dir / "raw"
    paths = {
        "icar_md": root / "icar" / "rice_advisory.md",
        "icar_pdf": root / "icar" / "maize_guide.pdf",
        "kvk_html": root / "kvk" / "wheat_punjab.html",
        "cibrc_csv": root / "cibrc" / "registrations.csv",
    }
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    paths["icar_md"].write_text(ADVISORY_MD, encoding="utf-8")
    paths["icar_pdf"].write_bytes(make_pdf_bytes())
    paths["kvk_html"].write_text(ADVISORY_HTML, encoding="utf-8")
    (paths["kvk_html"].parent / "wheat_punjab.html.meta.json").write_text(
        '{"states": ["Punjab"], "seasons": ["rabi"], "publication_date": "2024-11-01"}', encoding="utf-8"
    )
    paths["cibrc_csv"].write_text(REGISTRATION_CSV, encoding="utf-8")
    return paths


async def ingest(container: Container, source: str, rel_path: str) -> dict:
    job_id = await container.ingestion_service.create_job(
        source_code=source, connector="local", params={"paths": [rel_path]}, requested_by=None
    )
    return await container.ingestion_service.run_job(job_id)


async def ingest_all(container: Container) -> None:
    for source in ("icar", "kvk", "cibrc"):
        result = await ingest(container, source, f"raw/{source}")
        assert result["status"] == "succeeded", result
