"""Exercise local file validation, text cleanup and structural metadata."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document

from cv_extractor.documents import DocumentError, TextSpan, read_document
from cv_extractor.documents.layout import reading_order
from tests.documents import image_page, make_docx, make_pdf


class ReaderTests(unittest.TestCase):
    """Generate small synthetic documents for the native reader boundary."""

    def setUp(self) -> None:
        """Allocate an isolated directory for each reader test."""
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_unicode_and_whitespace(self) -> None:
        """Keep combining marks, RTL text, bullets and paragraph breaks across encodings."""
        path = self.directory / "CV.TXT"
        for encoding in ("utf-8", "utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding):
                text = "  Jose\u0301\u00a0 Sample\r\n\r\n\r\n•  Py\u00adthon\t SQL\fنور مثال "
                path.write_bytes(text.encode(encoding))
                doc = read_document(str(path))
                self.assertEqual(doc.text, "José Sample\n\n• Python SQL\n\nنور مثال")
                self.assertEqual(len(doc.pages), 2)
                self.assertEqual(doc.analysis.file_size_bytes, path.stat().st_size)
                self.assertIsNone(doc.analysis.page_count)
                self.assertEqual(doc.warnings, [])

    def test_file_limits_and_wrong_formats(self) -> None:
        """Reject missing, oversize, empty, mislabeled and invalid files before inference."""
        path = self.directory / "input.txt"
        with self.assertRaises(DocumentError):
            read_document(path)
        path.write_bytes(b"1234")
        self.assertEqual(read_document(path, max_bytes=4).text, "1234")
        with self.assertRaisesRegex(DocumentError, "exceeds"):
            read_document(path, max_bytes=3)
        for filename, content in (
            ("file.exe", b"MZ"), ("empty.txt", b""), ("file.txt", b"\xff\x00\xff"),
            ("binary.txt", b"\x00abc"), ("bad.pdf", b"not pdf"), ("bad.docx", b"not docx"),
            ("broken.pdf", b"%PDF-1.4\ntruncated"), ("broken.docx", b"PK\x03\x04truncated"),
            ("locked.docx", bytes.fromhex("d0cf11e0a1b11ae1")),
        ):
            with self.subTest(filename=filename):
                path = self.directory / filename
                path.write_bytes(content)
                with self.assertRaises(DocumentError):
                    read_document(path)

    def test_pdf_layout_and_links(self) -> None:
        """Keep a centered title first and each sidebar together with its own lines."""
        path = self.directory / "sample.PDF"
        make_pdf(path, pages=("columns", "plain"))
        doc = read_document(path)
        first, second = doc.pages
        self.assertEqual(doc.analysis.page_count, 2)
        self.assertEqual((first.width, first.height, second.number), (600, 760, 2))
        self.assertTrue(first.text.startswith("Robin Sample\nContact"))
        self.assertLess(first.text.index("Python, SQL"), first.text.index("Experience"))
        self.assertIn("Portfolio (https://example.org/robin)", first.text)
        self.assertIn("2019\n\nRobin Sample", doc.text)
        self.assertEqual(first.blocks[1].column, 1)
        self.assertEqual(first.blocks[-1].column, 2)
        name = first.blocks[0].spans[0]
        self.assertEqual(name.font_name, "Helvetica-Bold")
        self.assertEqual(name.font_size, 21)
        self.assertLess(name.bbox[0], name.bbox[2])
        self.assertFalse(doc.analysis.is_scanned)
        self.assertFalse(doc.analysis.ocr_used)

    def test_job_dates_stay_inline(self) -> None:
        """Keep right-aligned years attached to their job rows."""
        words = [
            TextSpan("Analyst", bbox=(30, 40, 95, 50)),
            TextSpan("2023 - Present", bbox=(460, 40, 550, 50)),
            TextSpan("Intern", bbox=(30, 70, 80, 80)),
            TextSpan("2021 - 2022", bbox=(460, 70, 550, 80)),
        ]
        blocks = reading_order(words, 600)
        self.assertEqual([b.text for b in blocks], ["Analyst 2023 - Present", "Intern 2021 - 2022"])
        self.assertTrue(all(b.column is None for b in blocks))

    def test_staggered_columns(self) -> None:
        """Read unequal columns independently even when their baselines differ."""
        words = [
            TextSpan("Skills", bbox=(30, 40, 80, 50)),
            TextSpan("Python", bbox=(30, 60, 90, 70)),
            TextSpan("Experience", bbox=(220, 45, 290, 55)),
            TextSpan("Engineer", bbox=(220, 65, 275, 75)),
        ]
        blocks = reading_order(words, 600)
        self.assertEqual([b.text for b in blocks], ["Skills", "Python", "Experience", "Engineer"])

    def test_password_protected_pdf(self) -> None:
        """Provide a distinct, actionable error for a PDF that needs a password."""
        path = self.directory / "locked.pdf"
        make_pdf(path, pages=("plain",), password="fixture")
        with self.assertRaisesRegex(DocumentError, "Password-protected"):
            read_document(path)

    def test_pdf_ocr_detection(self) -> None:
        """Distinguish blank pages, image-only documents and partial scans."""
        path = self.directory / "sample.pdf"
        make_pdf(path, pages=("plain", "scan", "blank"))
        mixed = read_document(path)
        self.assertEqual([p.needs_ocr for p in mixed.pages], [False, True, False])
        self.assertFalse(mixed.analysis.is_scanned)
        self.assertEqual(mixed.text, "Robin Sample\nSkills: Python, SQL")
        self.assertEqual(mixed.warnings[0].message, "Page 2 requires OCR.")
        make_pdf(path, pages=("scan",))
        scanned = read_document(path)
        self.assertTrue(scanned.analysis.is_scanned)
        self.assertEqual(scanned.warnings[0].code, "OCR_REQUIRED")
        make_pdf(path, pages=("blank",))
        blank = read_document(path)
        self.assertFalse(blank.analysis.is_scanned)
        self.assertEqual(blank.warnings[0].code, "LOW_TEXT_QUALITY")

    def test_docx_native_order(self) -> None:
        """Read headers, hyperlinks, merged table cells and paragraphs in source order."""
        path = self.directory / "sample.docx"
        make_docx(path)
        doc = read_document(path)
        self.assertEqual(doc.text.splitlines(), [
            "robin@example.org", "Robin Sample", "Data Engineer", "GitHub (https://github.com/sample)",
            "Experience", "Example Labs", "Data Engineer", "2023 - Present",
            "Built reporting tools.", "", "Skills", "Python, SQL", "Portfolio available upon request",
        ])
        self.assertEqual(len(doc.pages), 2)
        self.assertIsNone(doc.analysis.page_count)
        blocks = doc.pages[0].blocks
        self.assertEqual(blocks[0].kind, "header")
        self.assertEqual(blocks[1].kind, "heading")
        self.assertEqual(blocks[2].spans[0].font_size, 12)
        self.assertEqual(blocks[2].spans[0].font_name, "Calibri")
        self.assertEqual(blocks[5].cell, (0, 0))
        self.assertEqual(blocks[7].cell, (1, 1))
        self.assertEqual(doc.pages[-1].blocks[-1].kind, "footer")

    def test_docx_image_only(self) -> None:
        """Flag a Word document containing only an embedded picture for OCR."""
        path = self.directory / "scan.docx"
        document = Document()
        document.add_picture(image_page())
        document.save(path)
        doc = read_document(path)
        self.assertTrue(doc.analysis.is_scanned)
        self.assertEqual(doc.warnings[0].code, "OCR_REQUIRED")

    def test_docx_mixed_sections(self) -> None:
        """Flag only picture-only sections separated by explicit Word page breaks."""
        path = self.directory / "mixed.docx"
        document = Document()
        document.add_picture(image_page())
        document.add_paragraph("Robin Sample")
        document.add_page_break()
        document.add_picture(image_page())
        document.add_paragraph("Education").paragraph_format.page_break_before = True
        document.save(path)
        doc = read_document(path)
        self.assertEqual(doc.text, "Robin Sample\n\nEducation")
        self.assertEqual([page.needs_ocr for page in doc.pages], [False, True, False])
        self.assertEqual(doc.warnings[0].message, "Document segment 2 requires OCR.")
        self.assertFalse(doc.analysis.is_scanned)

    def test_docx_expansion_limit(self) -> None:
        """Check expanded archive size before loading the Word document."""
        path = self.directory / "archive.docx"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "")
            archive.writestr("word/document.xml", "x" * 101)
        with patch("cv_extractor.documents.word.MAX_EXPANDED_BYTES", 100):
            with self.assertRaisesRegex(DocumentError, "Expanded"):
                read_document(path)
