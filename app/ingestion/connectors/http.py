"""HTTP connector for an operator-supplied list of URLs (PDF/HTML/CSV).

It intentionally does NOT crawl. Each URL must be on the configured domain allow-list.
Protections: scheme check, domain allow-list, private-IP (SSRF) blocking, robots.txt,
streaming size limit, content-type allow-list, polite delay between requests.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator, Iterable
from datetime import UTC, datetime
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from app.core.config import IngestionSettings
from app.core.exceptions import FetchError, UnsafeSourceError
from app.core.logging import get_logger
from app.domain.enums import SourceType
from app.domain.models import RawDocument
from app.ingestion.connectors.base import FetchFailure, SourceConnector, guess_mime

log = get_logger(__name__)

_CONTENT_TYPES = {
    "application/pdf": ".pdf",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/csv": ".csv",
    "text/plain": ".txt",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}


def validate_url(url: str, allowed_domains: Iterable[str]) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise UnsafeSourceError(f"Unsupported URL scheme: {parsed.scheme}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeSourceError("URL has no host")
    if not any(host == d or host.endswith("." + d) for d in allowed_domains):
        raise UnsafeSourceError(f"Domain '{host}' is not on the ingestion allow-list")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise FetchError(f"DNS resolution failed for {host}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise UnsafeSourceError(f"Host {host} resolves to a non-public address")
    return host


class HttpUrlConnector(SourceConnector):
    name = "url_list"

    def __init__(
        self,
        *,
        source_type: SourceType,
        urls: list[str],
        settings: IngestionSettings,
        default_hints: dict | None = None,
        delay_seconds: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.source_type = source_type
        self.urls = urls
        self.settings = settings
        self.default_hints = default_hints or {}
        self.delay_seconds = delay_seconds
        self._client = client
        self._robots: dict[str, RobotFileParser | None] = {}
        self.max_bytes = settings.max_file_mb * 1024 * 1024

    async def _allowed_by_robots(self, client: httpx.AsyncClient, url: str) -> bool:
        if not self.settings.respect_robots_txt:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                resp = await client.get(f"{origin}/robots.txt")
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())  # type: ignore[union-attr]
                else:
                    rp = None  # no robots.txt → allowed
            except httpx.HTTPError:
                rp = None
            self._robots[origin] = rp
        rp = self._robots[origin]
        return True if rp is None else rp.can_fetch(self.settings.user_agent, url)

    async def _download(self, client: httpx.AsyncClient, url: str) -> tuple[bytes, str | None]:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                raise FetchError(f"HTTP {resp.status_code} for {url}")
            ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype and ctype not in _CONTENT_TYPES and ctype != "application/octet-stream":
                raise FetchError(f"Unsupported content-type '{ctype}' for {url}")
            declared = int(resp.headers.get("content-length") or 0)
            if declared > self.max_bytes:
                raise FetchError(f"{url} exceeds size limit ({declared} bytes)")
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > self.max_bytes:
                    raise FetchError(f"{url} exceeds size limit while streaming")
                chunks.append(chunk)
            return b"".join(chunks), ctype or None

    async def fetch(self) -> AsyncIterator[RawDocument | FetchFailure]:
        client = self._client or httpx.AsyncClient(
            timeout=self.settings.http_timeout_seconds,
            headers={"User-Agent": self.settings.user_agent},
            follow_redirects=False,  # redirects could bypass the allow-list
        )
        try:
            for i, url in enumerate(self.urls):
                if i:
                    await asyncio.sleep(self.delay_seconds)
                try:
                    validate_url(url, self.settings.allowed_domains)
                    if not await self._allowed_by_robots(client, url):
                        yield FetchFailure(url, "disallowed by robots.txt")
                        continue
                    content, ctype = await self._download(client, url)
                except (FetchError, UnsafeSourceError) as exc:
                    yield FetchFailure(url, exc.message)
                    continue
                except httpx.HTTPError as exc:
                    yield FetchFailure(url, f"{type(exc).__name__}: {exc}")
                    continue
                path = urlparse(url).path
                filename = path.rsplit("/", 1)[-1] or "index"
                if "." not in filename and ctype in _CONTENT_TYPES:
                    filename += _CONTENT_TYPES[ctype]
                yield RawDocument(
                    source_type=self.source_type,
                    source_uri=url,
                    content=content,
                    filename=filename,
                    mime_type=ctype or guess_mime(filename),
                    fetched_at=datetime.now(UTC),
                    hints=dict(self.default_hints),
                )
        finally:
            if self._client is None:
                await client.aclose()
