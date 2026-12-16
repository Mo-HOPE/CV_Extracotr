"""Shared document layout and cleaned text for local extraction."""

from dataclasses import dataclass
from typing import Literal

from cv_extractor.schemas import DocumentAnalysis, ExtractionWarning


class DocumentError(ValueError):
    """Report an unsupported or unreadable document without exposing its contents."""


@dataclass(frozen=True)
class TextSpan:
    """Preserve source text, optional font data and PDF bounds in points from the top left."""

    text: str
    font_name: str | None = None
    font_size: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    url: str | None = None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Require a bounding box when ordering positioned PDF words."""
        if self.bbox is None:
            raise DocumentError("Missing word coordinates in PDF layout.")
        return self.bbox


@dataclass(frozen=True)
class TextBlock:
    """Represent an ordered line or paragraph with its spans and structural context."""

    text: str
    spans: tuple[TextSpan, ...] = ()
    kind: str = "paragraph"
    style: str | None = None
    column: int | None = None
    cell: tuple[int, int] | None = None


@dataclass(frozen=True)
class DocumentPage:
    """Hold one physical PDF page or logical text segment in reading order."""

    number: int
    blocks: tuple[TextBlock, ...]
    width: float | None = None
    height: float | None = None
    needs_ocr: bool = False

    @property
    def text(self) -> str:
        """Join blocks with line breaks and separate adjacent columns."""
        lines = []
        previous = None
        for block in self.blocks:
            if previous is not None and block.column != previous:
                lines.append("")
            lines.append(block.text)
            previous = block.column
        return "\n".join(lines).strip()


@dataclass(frozen=True)
class CVDocument:
    """Expose ordered pages, model input, document properties and reading warnings."""

    file_type: Literal["pdf", "docx", "txt"]
    size_bytes: int
    pages: tuple[DocumentPage, ...]

    @property
    def text(self) -> str:
        """Separate readable pages without inserting synthetic text into the CV."""
        return "\n\n".join(text for page in self.pages if (text := page.text))

    @property
    def analysis(self) -> DocumentAnalysis:
        """Return observed file properties without guessing pagination for reflowable text."""
        return DocumentAnalysis(
            file_type=self.file_type,
            file_size_bytes=self.size_bytes,
            page_count=len(self.pages) if self.file_type == "pdf" else None,
            word_count=len(self.text.split()),
            is_scanned=any(page.needs_ocr for page in self.pages) and not self.text,
            ocr_used=False,
        )

    @property
    def warnings(self) -> list[ExtractionWarning]:
        """Report image-only pages and documents with no usable text."""
        warnings = []
        for page in self.pages:
            if page.needs_ocr:
                label = "Page" if self.file_type == "pdf" else "Document segment"
                warnings.append(ExtractionWarning(
                    code="OCR_REQUIRED", field="document_analysis.is_scanned",
                    message=f"{label} {page.number} requires OCR.",
                ))
        if not self.text and not warnings:
            warnings.append(ExtractionWarning(
                code="LOW_TEXT_QUALITY", field="document_analysis.word_count",
                message="The document contains no readable text.",
            ))
        return warnings
