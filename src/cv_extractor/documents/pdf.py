"""Read native PDF text and geometry without rasterizing or performing OCR."""

from io import BytesIO

import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfplumber.page import Page
from pdfplumber.utils.exceptions import PdfminerException

from .layout import reading_order
from .structure import DocumentError, DocumentPage, TextSpan
from .text import clean_line


def _read_page(page: Page) -> DocumentPage:
    """Collect positioned words, visible link targets and image-only page signals."""
    words = []
    links = page.hyperlinks
    for word in page.dedupe_chars().extract_words(return_chars=True, x_tolerance_ratio=0.2):
        text = clean_line(word["text"])
        if not text:
            continue
        x0, top, x1, bottom = (float(word[key]) for key in ("x0", "top", "x1", "bottom"))
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        url = next((
            link["uri"] for link in links
            if link["x0"] <= cx <= link["x1"] and link["top"] <= cy <= link["bottom"]
            and link["uri"].lower().startswith(("https://", "http://", "mailto:", "tel:"))
        ), None)
        first = word["chars"][0]
        words.append(TextSpan(text, first["fontname"], float(first["size"]), (x0, top, x1, bottom), url))
    width, height = float(page.width), float(page.height)
    return DocumentPage(
        number=page.page_number, blocks=reading_order(words, width), width=width, height=height,
        needs_ocr=not words and bool(page.images),
    )


def read_pdf(content: bytes) -> tuple[DocumentPage, ...]:
    """Read PDF pages from bytes and translate parser failures into safe file errors."""
    if not content.startswith(b"%PDF-"):
        raise DocumentError("The file does not contain a PDF header.")
    try:
        with pdfplumber.open(BytesIO(content), unicode_norm="NFC") as pdf:
            pages = []
            for page in pdf.pages:
                pages.append(_read_page(page))
                page.close()
    except PdfminerException as exc:
        if exc.args and isinstance(exc.args[0], PDFPasswordIncorrect):
            raise DocumentError("Password-protected PDF. Provide an unlocked copy.") from exc
        raise DocumentError("The PDF is damaged or unreadable.") from exc
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError) as exc:
        raise DocumentError("The PDF is damaged or unreadable.") from exc
    if not pages:
        raise DocumentError("The PDF contains no pages.")
    return tuple(pages)
