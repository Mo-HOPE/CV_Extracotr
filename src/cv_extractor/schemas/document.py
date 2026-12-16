"""Document properties independent of the candidate's information."""

from pydantic import Field, NonNegativeInt, PositiveInt

from .common import OptionalText, Schema, Text


class DocumentAnalysis(Schema):
    """Record known file properties and reserve formatting for future analysis."""

    file_type: OptionalText = None
    file_size_bytes: NonNegativeInt | None = None
    page_count: PositiveInt | None = None
    word_count: NonNegativeInt | None = None
    detected_languages: list[Text] = Field(default_factory=list)
    is_scanned: bool | None = None
    ocr_used: bool | None = None
    formatting: None = None
