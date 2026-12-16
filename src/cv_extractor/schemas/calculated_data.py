"""Derived metrics kept separate from source information."""

from pydantic import Field, NonNegativeInt

from .common import Schema, Text


class CalculatedData(Schema):
    """Store calculated totals, using null for measurements not yet computed."""

    total_experience_months: NonNegativeInt | None = None
    current_positions: list[Text] = Field(default_factory=list)
    total_companies: NonNegativeInt | None = None
    total_projects: NonNegativeInt | None = None
    total_certifications: NonNegativeInt | None = None
