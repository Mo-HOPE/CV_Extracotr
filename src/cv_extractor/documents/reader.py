"""Validate local CV files and dispatch to a native reader before model loading."""

from pathlib import Path

from .structure import CVDocument, DocumentError
from .text import read_text

MAX_FILE_BYTES = 20 * 1024 * 1024


def read_document(path: str | Path, *, max_bytes: int = MAX_FILE_BYTES) -> CVDocument:
    """Read a bounded PDF, DOCX or TXT file and retain its native layout and warnings."""
    file = Path(path)
    kind = file.suffix.lower().lstrip(".")
    if kind not in ("pdf", "docx", "txt"):
        raise DocumentError("Unsupported CV format. Use PDF, DOCX or TXT.")
    if not file.is_file():
        raise DocumentError("The CV path must point to a readable file.")
    if max_bytes <= 0:
        raise ValueError("The file size limit must be positive.")
    with file.open("rb") as stream:
        content = stream.read(max_bytes + 1)
    return read_bytes(content, kind, max_bytes=max_bytes)


def read_bytes(content: bytes, kind: str, *, max_bytes: int = MAX_FILE_BYTES) -> CVDocument:
    """Parse a bounded in-memory upload using its format without trusting any file path."""
    if kind not in ("pdf", "docx", "txt"):
        raise DocumentError("Unsupported CV format. Use PDF, DOCX or TXT.")
    if len(content) > max_bytes:
        raise DocumentError(f"The CV exceeds the {max_bytes:,}-byte file limit.")
    if not content:
        raise DocumentError("The CV file is empty.")
    if kind == "pdf":
        from .pdf import read_pdf

        return CVDocument("pdf", len(content), read_pdf(content))
    if kind == "docx":
        from .word import read_docx

        return CVDocument("docx", len(content), read_docx(content))
    return CVDocument("txt", len(content), read_text(content))
