from __future__ import annotations

import os
import tempfile
from pathlib import Path


class RawDocumentStore:
    """Content-addressed, write-once store of original files (provenance + reprocessing).

    Path = <root>/<sha[:2]>/<sha><ext>. Writes are atomic (temp file + rename), so a crash never
    leaves a partially written original that a citation could point to.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def put(self, content_hash: str, content: bytes, ext: str) -> Path:
        target = self.root / content_hash[:2] / f"{content_hash}{ext}"
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return target
