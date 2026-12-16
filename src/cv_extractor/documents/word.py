"""Read Word paragraphs, tables and links in document order without opening external URLs."""

from collections.abc import Iterator
from io import BytesIO
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

from docx import Document
from docx.document import Document as WordDocument
from docx.oxml.ns import qn
from docx.section import _Footer, _Header
from docx.table import Table, _Cell
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from lxml.etree import XMLSyntaxError

from .structure import DocumentError, DocumentPage, TextBlock, TextSpan
from .text import clean_text

MAX_EXPANDED_BYTES = 100 * 1024 * 1024
_OLE_HEADER = bytes.fromhex("d0cf11e0a1b11ae1")
_IMAGE = "\ufffc"


def _check_package(content: bytes) -> None:
    """Reject encrypted, incomplete or oversized Office packages before XML parsing."""
    if content.startswith(_OLE_HEADER):
        raise DocumentError("Encrypted or legacy Word document. Provide an unlocked DOCX file.")
    with ZipFile(BytesIO(content)) as archive:
        if not {"[Content_Types].xml", "word/document.xml"}.issubset(archive.namelist()):
            raise DocumentError("The file is missing required DOCX parts.")
        if any(part.flag_bits & 1 for part in archive.infolist()):
            raise DocumentError("Password-protected DOCX. Provide an unlocked copy.")
        if sum(part.file_size for part in archive.infolist()) > MAX_EXPANDED_BYTES:
            raise DocumentError("Expanded DOCX content exceeds 100 MiB.")


def _run_text(run: Run) -> str:
    """Retain explicit page breaks and image positions omitted by Run.text."""
    parts = []
    for node in run._r:
        if node.tag == qn("w:br") and node.get(qn("w:type")) == "page":
            parts.append("\f")
        elif node.tag in (qn("w:drawing"), qn("w:pict")):
            if any(child.tag in (qn("a:blip"), "{urn:schemas-microsoft-com:vml}imagedata")
                   for child in node.iter()):
                parts.append(_IMAGE)
        elif node.tag in (qn("w:t"), qn("w:br"), qn("w:cr"), qn("w:tab"), qn("w:noBreakHyphen")):
            parts.append(str(node))
    return "".join(parts)


def _spans(paragraph: Paragraph) -> Iterator[TextSpan]:
    """Read styled runs and hyperlink labels, preserving explicit page breaks."""
    for item in paragraph.iter_inner_content():
        if isinstance(item, Hyperlink):
            url = item.url
            if not url.lower().startswith(("https://", "http://", "mailto:", "tel:")):
                url = None
            yield TextSpan(item.text, url=url)
            continue
        text = _run_text(item)
        if text:
            font = item.font
            yield TextSpan(text, font.name, font.size.pt if font.size else None)


def _paragraph_blocks(
    paragraph: Paragraph, kind: str, cell: tuple[int, int] | None
) -> Iterator[TextBlock | None]:
    """Emit paragraph blocks and use None to delimit explicit page breaks."""
    style = paragraph.style.name if paragraph.style else None
    if kind == "paragraph" and style and style.startswith(("Heading", "Title")):
        kind = "heading"
    if paragraph.paragraph_format.page_break_before:
        yield None
    spans: list[TextSpan] = []
    for span in _spans(paragraph):
        for index, part in enumerate(span.text.split("\f")):
            if index:
                if block := _block(spans, kind, style, cell):
                    yield block
                yield None
                spans = []
            if part or span.url:
                spans.append(TextSpan(part, span.font_name, span.font_size, url=span.url))
    if block := _block(spans, kind, style, cell):
        yield block


def _block(
    spans: list[TextSpan], kind: str, style: str | None, cell: tuple[int, int] | None
) -> TextBlock | None:
    """Join runs without inserting spaces inside words and expose hidden link targets."""
    text = "".join(
        span.text + (f" ({span.url})" if span.url and span.url not in span.text else "")
        for span in spans
    )
    cleaned = clean_text(text.replace(_IMAGE, " "))
    if cleaned:
        return TextBlock(cleaned, tuple(spans), kind, style, cell=cell)
    return TextBlock("", kind="image") if _IMAGE in text else None


def _blocks(
    container: WordDocument | _Cell | _Header | _Footer,
    kind: str = "paragraph",
    cell: tuple[int, int] | None = None,
) -> Iterator[TextBlock | None]:
    """Read nested tables in row order, visiting each merged cell once."""
    for item in container.iter_inner_content():
        if isinstance(item, Table):
            visited = set()
            for row_index, row in enumerate(item.rows):
                for column, entry in enumerate(row.cells, start=row.grid_cols_before):
                    if entry._tc not in visited:
                        visited.add(entry._tc)
                        yield from _blocks(entry, "cell", (row_index, column))
        else:
            yield from _paragraph_blocks(item, kind, cell)


def _stories(document: WordDocument) -> Iterator[TextBlock | None]:
    """Read each defined header and footer once around the document body."""
    for kind in ("header", "body", "footer"):
        if kind == "body":
            yield from _blocks(document)
            continue
        for section in document.sections:
            for prefix in ("", "first_page_", "even_page_"):
                story = getattr(section, prefix + kind)
                if not story.is_linked_to_previous:
                    yield from _blocks(story, kind)


def read_docx(content: bytes) -> tuple[DocumentPage, ...]:
    """Read DOCX logical segments without guessing physical page numbers or coordinates."""
    try:
        _check_package(content)
        document = Document(BytesIO(content))
        pages: list[DocumentPage] = []
        blocks: list[TextBlock] = []
        has_image = False
        for block in _stories(document):
            if block is not None and block.kind == "image":
                has_image = True
            elif block is not None:
                blocks.append(block)
            elif blocks or has_image:
                pages.append(DocumentPage(len(pages) + 1, tuple(blocks), needs_ocr=not blocks))
                blocks = []
                has_image = False
        if blocks or has_image or not pages:
            pages.append(DocumentPage(len(pages) + 1, tuple(blocks), needs_ocr=has_image and not blocks))
        return tuple(pages)
    except DocumentError:
        raise
    except (
        BadZipFile, CompressionError, XMLSyntaxError, ValueError, KeyError, IndexError,
        TypeError, AttributeError, OSError, RuntimeError,
    ) as exc:
        raise DocumentError("The DOCX is damaged or unreadable.") from exc
