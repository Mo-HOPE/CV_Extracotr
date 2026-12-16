"""Public processing status, diagnostics and optional field evidence."""

from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from .common import OptionalText, Schema, Text

Status = Literal["success", "partial", "failed"]
WarningCode = Literal[
    "INVALID_EMAIL", "INVALID_PHONE", "INVALID_DATE", "UNVERIFIED_FIELD",
    "CONFLICTING_VALUES", "LOW_TEXT_QUALITY", "OCR_REQUIRED",
    "MODEL_OUTPUT_TRUNCATED", "INVALID_MODEL_OUTPUT", "INVALID_FIELD", "UNKNOWN_FIELD",
]


class ExtractionWarning(Schema):
    """Identify a processing issue by stable code and optional field path."""

    code: WarningCode
    field: OptionalText = None
    message: Text


class ExtractionMetadata(Schema):
    """Describe the runtime and outcome of one extraction."""

    status: Status
    model: OptionalText = None
    quantization: OptionalText = None
    device: Literal["cpu", "gpu"] | None = None
    processing_time_ms: NonNegativeInt | None = None
    warnings: list[ExtractionWarning] = Field(default_factory=list)


class FieldEvidence(Schema):
    """Associate a public field with its source and any available verification."""

    source: Literal["model", "regex", "document", "ocr", "calculated"]
    page: PositiveInt | None = None
    original_text: OptionalText = None
    verified: bool | None = None
