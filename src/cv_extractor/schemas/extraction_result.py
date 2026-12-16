"""Versioned public response and its machine-readable JSON Schema."""

from typing import Any, Literal

from pydantic import Field

from .calculated_data import CalculatedData
from .common import Schema, Text
from .cv_data import CVData
from .document import DocumentAnalysis
from .metadata import ExtractionMetadata, FieldEvidence


class ExtractionResult(Schema):
    """Return candidate data, calculated metrics, document details and extraction status."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    extracted_data: CVData = Field(default_factory=CVData)
    calculated_data: CalculatedData = Field(default_factory=CalculatedData)
    document_analysis: DocumentAnalysis = Field(default_factory=DocumentAnalysis)
    metadata: ExtractionMetadata
    evidence: dict[Text, FieldEvidence] | None = Field(default=None, exclude_if=lambda v: v is None)


def export_schema() -> dict[str, Any]:
    """Generate the Draft 2020-12 contract for serialized extraction results."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **ExtractionResult.model_json_schema(mode="serialization"),
    }
