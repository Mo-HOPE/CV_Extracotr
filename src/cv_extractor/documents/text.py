"""Conservative text cleanup shared by native document readers."""

import unicodedata

from .structure import DocumentError, DocumentPage, TextBlock

_ARTIFACTS = str.maketrans("", "", "\ufeff\u00ad\u200b\x00")


def clean_line(text: str) -> str:
    """Normalize Unicode and horizontal spacing without joining words across lines."""
    normalized = unicodedata.normalize("NFC", text).translate(_ARTIFACTS)
    return " ".join(normalized.split())


def clean_text(text: str) -> str:
    """Keep paragraph boundaries and collapse repeated blank lines."""
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = clean_line(line)
        if cleaned or (lines and lines[-1]):
            lines.append(cleaned)
    return "\n".join(lines).strip()


def read_text(content: bytes) -> tuple[DocumentPage, ...]:
    """Decode UTF-8 or BOM-marked UTF-16 and retain explicit page breaks."""
    encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = content.decode(encoding)
    except UnicodeError as exc:
        raise DocumentError("Text input must be UTF-8 or BOM-marked UTF-16.") from exc
    if "\x00" in text or content.startswith((b"%PDF-", b"PK\x03\x04")):
        raise DocumentError("The TXT file contains binary data.")
    pages = []
    for number, segment in enumerate(text.split("\f"), start=1):
        blocks = tuple(TextBlock(line, kind="line") for line in clean_text(segment).splitlines())
        pages.append(DocumentPage(number, blocks))
    return tuple(pages)
