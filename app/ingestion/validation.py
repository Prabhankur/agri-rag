"""File validation applied to every document before parsing (uploads, local files, URLs)."""

from __future__ import annotations

from pathlib import PurePosixPath

from app.core.exceptions import UnsupportedDocumentError, ValidationFailedError

_MAGIC = {
    ".pdf": [b"%PDF"],
    ".xlsx": [b"PK\x03\x04"],
}
_FORBIDDEN_MAGIC = [b"MZ", b"\x7fELF", b"#!", b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe"]


def safe_filename(name: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name
    cleaned = "".join(c if c.isalnum() or c in "._- " else "_" for c in base).strip(" .")
    if not cleaned:
        raise ValidationFailedError("Invalid filename")
    return cleaned[:200]


def validate_file(filename: str, content: bytes, *, allowed_extensions: list[str], max_bytes: int) -> str:
    """Return the normalised extension or raise. Checks extension, size and magic bytes."""
    ext = PurePosixPath(filename.lower()).suffix
    if ext not in {e.lower() for e in allowed_extensions}:
        raise UnsupportedDocumentError(f"File type '{ext}' is not allowed")
    if not content:
        raise ValidationFailedError("Empty file")
    if len(content) > max_bytes:
        raise ValidationFailedError(f"File exceeds {max_bytes // (1024 * 1024)} MB limit")
    if any(content.startswith(m) for m in _FORBIDDEN_MAGIC):
        raise UnsupportedDocumentError("Executable content is not allowed")
    expected = _MAGIC.get(ext)
    if expected and not any(content.startswith(m) for m in expected):
        raise UnsupportedDocumentError(f"Content does not match the '{ext}' file signature")
    if ext in (".html", ".htm", ".txt", ".md", ".csv"):
        head = content[:4096]
        if b"\x00" in head:
            raise UnsupportedDocumentError("Binary content in a text file")
    return ext
