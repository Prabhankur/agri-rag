from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.domain.enums import Role
from app.main import create_app
from tests.fakes import grounded_answer_from_prompt
from tests.fixtures.synthetic import ADVISORY_MD
from tests.integration.conftest import ingest_all

pytestmark = pytest.mark.integration


@pytest.fixture
async def client(container):
    app = create_app(container.settings, container)
    app.state.container = container  # ASGITransport does not run lifespan
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test/api/v1") as c:
        yield c


@pytest.fixture
async def keys(container) -> dict[str, str]:
    out = {}
    for role in (Role.READER, Role.INGESTOR, Role.ADMIN):
        key, _ = await container.authenticator.create_key(f"{role.value}-key", [role])
        out[role.value] = key
    return out


def h(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


async def test_health_is_public_and_reports_degraded_without_index(client):
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded" and body["checks"]["database"] == "ok"
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Request-ID"]


async def test_authentication_and_authorisation(client, keys):
    r = await client.post("/query", json={"query": "rice blast"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthenticated"
    r = await client.post("/query", json={"query": "rice blast"}, headers=h("agr_wrong"))
    assert r.status_code == 401
    r = await client.post("/ingestion", json={"source": "icar", "connector": "local", "paths": ["raw"]},
                          headers=h(keys["reader"]))
    assert r.status_code == 403
    assert (await client.get("/metrics", headers=h(keys["reader"]))).status_code == 403
    m = await client.get("/metrics", headers=h(keys["admin"]))
    assert m.status_code == 200 and "agri_rag_http_requests_total" in m.text


async def test_query_before_index_is_503(client, keys):
    r = await client.post("/query", json={"query": "rice stem borer"}, headers=h(keys["reader"]))
    assert r.status_code == 503 and r.json()["error"]["code"] == "index_not_ready"


async def test_validation_errors_are_structured(client, keys):
    r = await client.post("/query", json={"query": "x"}, headers=h(keys["reader"]))
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_failed" and err["details"]["errors"]
    r = await client.post("/ingestion", json={"source": "icar", "connector": "local", "paths": ["../etc"]},
                          headers=h(keys["ingestor"]))
    assert r.status_code == 422


async def test_query_endpoint_end_to_end(client, keys, container, corpus, llm_provider):
    await ingest_all(container)
    llm_provider.default = grounded_answer_from_prompt(
        "1.5 ml per litre", "Spray Examplocide 20% SC @ 1.5 ml per litre of water."
    )
    r = await client.post("/query", headers={**h(keys["admin"]), "X-Request-ID": "client-req-0001"},
                          json={"query": "How to control yellow stem borer in rice?", "include_debug": True,
                                "filters": {"crops": ["paddy"]}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == "client-req-0001"
    assert body["status"] == "answered" and body["citations"][0]["document_id"]
    assert body["analysis"]["entities"]["crops"] == ["rice"]
    assert body["debug"]["evidence"] and "relevance" in body["debug"]["evidence"][0]["breakdown"]

    doc_id = body["citations"][0]["document_id"]
    d = await client.get(f"/documents/{doc_id}", headers=h(keys["reader"]))
    assert d.status_code == 200 and d.json()["source"] == "icar"
    chunks = await client.get(f"/documents/{doc_id}/chunks?page=1&page_size=2", headers=h(keys["reader"]))
    assert chunks.status_code == 200 and len(chunks.json()["items"]) <= 2 and chunks.json()["total"] >= 2
    listing = await client.get("/documents?source_type=cibrc", headers=h(keys["reader"]))
    assert listing.json()["total"] == 1
    assert (await client.get("/documents/999999", headers=h(keys["reader"]))).status_code == 404
    summary = await client.get("/metrics/summary", headers=h(keys["admin"]))
    assert summary.status_code == 200 and summary.json()["index"]["version"] >= 1


async def test_upload_ingestion_and_status(client, keys):
    files = [("files", ("rice.md", ADVISORY_MD.encode(), "text/markdown")),
             ("files", ("bad.pdf", b"not-a-pdf", "application/pdf"))]
    r = await client.post("/ingestion/upload", headers=h(keys["ingestor"]), files=files[:1],
                          data={"source": "icar", "hints": json.dumps({"states": ["Odisha"], "seasons": ["kharif"]})})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    for _ in range(100):
        s = await client.get(f"/ingestion/status?job_id={job_id}", headers=h(keys["ingestor"]))
        if s.json()["status"] in ("succeeded", "failed", "partially_failed"):
            break
        await asyncio.sleep(0.05)
    body = s.json()
    assert body["status"] == "succeeded", body
    assert body["events"][0]["outcome"] == "ingested"
    bad = await client.post("/ingestion/upload", headers=h(keys["ingestor"]), files=files[1:], data={"source": "icar"})
    assert bad.status_code == 415
    jobs = await client.get("/ingestion/status", headers=h(keys["ingestor"]))
    assert jobs.json()["total"] == 1


async def test_rate_limiting(client, keys, container):
    container.rate_limiter.capacity = 2
    container.rate_limiter._buckets.clear()
    codes = [(await client.get("/documents", headers=h(keys["reader"]))).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and 429 in codes[2:]
