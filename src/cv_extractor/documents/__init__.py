"""Read document text and retain page layout for extraction and future OCR."""

from .reader import read_document
from .structure import CVDocument, DocumentError, DocumentPage, TextBlock, TextSpan

__all__ = ["CVDocument", "DocumentError", "DocumentPage", "TextBlock", "TextSpan", "read_document"]
