from __future__ import annotations

import mimetypes
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.domain.models import RawDocument


@dataclass(slots=True)
class FetchFailure:
    """Reported (not raised) so one bad URL/file does not abort the whole ingestion job."""

    source_uri: str
    error: str


class SourceConnector(ABC):
    """Discovers and fetches raw documents. Knows *how to get bytes*, not how to parse them."""

    name: str = "base"

    @abstractmethod
    def fetch(self) -> AsyncIterator[RawDocument | FetchFailure]:
        """Yield raw documents. Implementations must be safe to re-run (idempotent)."""


def guess_mime(filename: str) -> str | None:
    mime, _ = mimetypes.guess_type(filename)
    return mime
