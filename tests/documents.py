"""Generate synthetic CV files in temporary directories for offline tests."""

from io import BytesIO
from pathlib import Path

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from PIL import Image, ImageDraw
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas


def image_page() -> BytesIO:
    """Return an in-memory image containing raster text without a text layer."""
    image = Image.new("RGB", (320, 400), "white")
    ImageDraw.Draw(image).text((30, 50), "Sample CV", fill="black")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def make_pdf(path: Path, *, pages: tuple[str, ...] = ("columns",), password: str | None = None) -> None:
    """Write a PDF with selected two-column, plain, blank or scanned pages."""
    canvas = Canvas(str(path), pagesize=(600, 760), encrypt=password)
    for kind in pages:
        if kind == "columns":
            canvas.setFont("Helvetica-Bold", 21)
            canvas.drawCentredString(300, 700, "Robin Sample")
            canvas.setFont("Helvetica-Bold", 14)
            canvas.drawString(40, 640, "Contact")
            canvas.drawString(245, 640, "Experience")
            canvas.setFont("Helvetica", 11)
            canvas.drawString(40, 616, "robin@example.org")
            canvas.drawString(245, 616, "Data Engineer | Example Labs | 2023 - Present")
            canvas.drawString(40, 595, "Portfolio")
            canvas.linkURL("https://example.org/robin", (39, 591, 90, 606))
            canvas.drawString(245, 595, "Analyst | Example Works | 2020 - 2022")
            canvas.setFont("Helvetica-Bold", 14)
            canvas.drawString(40, 550, "Skills")
            canvas.drawString(245, 550, "Education")
            canvas.setFont("Helvetica", 11)
            canvas.drawString(40, 526, "Python, SQL")
            canvas.drawString(245, 526, "BSc in Computing | Example University | 2019")
        elif kind == "plain":
            canvas.drawString(40, 700, "Robin Sample")
            canvas.drawString(40, 675, "Skills: Python, SQL")
        elif kind == "scan":
            canvas.drawImage(ImageReader(image_page()), 0, 0, 600, 760)
        elif kind != "blank":
            raise ValueError("Unexpected synthetic PDF page type.")
        canvas.showPage()
    canvas.save()


def make_docx(path: Path) -> None:
    """Write a Word CV with header, styled runs, a hyperlink, merged cells and a page break."""
    document = Document()
    section = document.sections[0]
    section.header.paragraphs[0].text = "robin@example.org"
    document.add_heading("Robin Sample", level=0)
    paragraph = document.add_paragraph()
    run = paragraph.add_run("Data Eng")
    run.font.name = "Calibri"
    run.font.size = Pt(12)
    paragraph.add_run("ineer")
    paragraph = document.add_paragraph()
    link = OxmlElement("w:hyperlink")
    relationship = paragraph.part.relate_to("https://github.com/sample", RT.HYPERLINK, is_external=True)
    link.set(qn("r:id"), relationship)
    link.append(paragraph.add_run("GitHub")._r)
    paragraph._p.append(link)
    document.add_heading("Experience", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Example Labs"
    table.cell(1, 0).text = "Data Engineer"
    table.cell(1, 1).text = "2023 - Present"
    document.add_paragraph("Built reporting tools.")
    document.add_page_break()
    document.add_heading("Skills", level=1)
    document.add_paragraph("Python, SQL")
    section.footer.paragraphs[0].text = "Portfolio available upon request"
    document.save(path)
