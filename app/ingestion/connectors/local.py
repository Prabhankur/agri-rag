"""Filesystem connector: a directory tree or an explicit list of files.

Optional sidecar metadata: ``<file>.meta.json`` next to a document supplies operator-verified
hints (title, publication_date, states, seasons, crops, document_type, publisher, language,
original_url). Sidecars are the recommended way to attach provenance that is not reliably
extractable from the file itself (e.g. which KVK/district issued an advisory).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from datetime import UTC, datetime
from pathlib import Path

from app.core.exceptions import UnsafeSourceError
from app.core.logging import get_logger
from app.domain.enums import SourceType
from app.domain.models import RawDocument
from app.ingestion.connectors.base import FetchFailure, SourceConnector, guess_mime

log = get_logger(__name__)

_ALLOWED_HINTS = {
    "title", "publication_date", "states", "districts", "seasons", "crops", "document_type",
    "publisher", "language", "original_url", "institute", "kvk_name",
}


def load_sidecar(path: Path) -> dict:
    sidecar = path.with_name(path.name + ".meta.json")
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("sidecar_unreadable", path=str(sidecar), error=str(exc))
        return {}
    return {k: v for k, v in data.items() if k in _ALLOWED_HINTS}


class LocalFilesConnector(SourceConnector):
    name = "local"

    def __init__(
        self,
        *,
        source_type: SourceType,
        allowed_root: Path,
        paths: Iterable[Path],
        allowed_extensions: Iterable[str],
        max_bytes: int,
        recursive: bool = True,
        default_hints: dict | None = None,
    ) -> None:
        self.source_type = source_type
        self.allowed_root = allowed_root.resolve()
        self.paths = [Path(p) for p in paths]
        self.allowed_extensions = {e.lower() for e in allowed_extensions}
        self.max_bytes = max_bytes
        self.recursive = recursive
        self.default_hints = default_hints or {}

    def _safe(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.allowed_root):
            raise UnsafeSourceError(
                f"Path '{path}' is outside the permitted data directory", details={"path": str(path)}
            )
        return resolved

    def _iter_files(self) -> Iterable[Path]:
        for p in self.paths:
            p = self._safe(p if p.is_absolute() else self.allowed_root / p)
            if p.is_dir():
                pattern = "**/*" if self.recursive else "*"
                yield from sorted(f for f in p.glob(pattern) if f.is_file())
            elif p.is_file():
                yield p

    async def fetch(self) -> AsyncIterator[RawDocument | FetchFailure]:
        for file in self._iter_files():
            if file.name.endswith(".meta.json") or file.suffix.lower() not in self.allowed_extensions:
                continue
            if file.is_symlink():
                log.warning("skip_symlink", path=str(file))
                continue
            size = file.stat().st_size
            if size > self.max_bytes:
                yield FetchFailure(str(file.name), f"file exceeds size limit ({size} bytes)")
                continue
            hints = {**self.default_hints, **load_sidecar(file)}
            uri = hints.get("original_url") or f"file://{file.relative_to(self.allowed_root).as_posix()}"
            yield RawDocument(
                source_type=self.source_type,
                source_uri=uri,
                content=file.read_bytes(),
                filename=file.name,
                mime_type=guess_mime(file.name),
                fetched_at=datetime.fromtimestamp(file.stat().st_mtime, tz=UTC),
                hints=hints,
            )
