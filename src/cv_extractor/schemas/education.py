"""Academic history and grading information."""

from typing import Self

from pydantic import Field, model_validator

from .common import OngoingPeriod, OptionalText, Schema, Text


class GPA(Schema):
    """Represent a numerical grade and the scale when explicitly supplied."""

    value: float = Field(ge=0)
    scale: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_scale(self) -> Self:
        """Reject a grade higher than its stated maximum."""
        if self.scale is not None and self.value > self.scale:
            raise ValueError("Grade exceeds its scale.")
        return self


class Education(OngoingPeriod):
    """Describe an academic programme with numerical or written grades."""

    institution: OptionalText = None
    degree: OptionalText = None
    field_of_study: OptionalText = None
    location: OptionalText = None
    gpa: GPA | None = None
    grade: OptionalText = None
    honors: list[Text] = Field(default_factory=list)
    description: OptionalText = None
