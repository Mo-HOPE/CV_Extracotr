"""Private schema for the JSON fields in the Qwen resume GGUF template."""

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from cv_extractor.schemas.common import OptionalText, Text
from cv_extractor.schemas.metadata import ExtractionWarning


class QwenRecord(BaseModel):
    """Validate model types and normalize null or empty collections."""

    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True
    )

    @field_validator("*", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any, info: ValidationInfo) -> Any:
        """Treat null lists as missing without shifting validation error indices."""
        if info.field_name and cls.model_fields[info.field_name].default_factory is list:
            if value is None:
                return []
        return value


class QwenLocation(QwenRecord):
    """Represent the three location fields emitted by Qwen."""

    city: OptionalText = None
    state: OptionalText = None
    country: OptionalText = None


class QwenExperience(QwenRecord):
    """Retain the model's original role names, highlights and free-form dates."""

    company: OptionalText = None
    title: OptionalText = None
    location: OptionalText = None
    start_date: OptionalText = None
    end_date: OptionalText = None
    is_current: bool | None = None
    description: OptionalText = None
    highlights: list[Text] = Field(default_factory=list)


class QwenEducation(QwenRecord):
    """Keep a programme and the original grade string for conversion."""

    institution: OptionalText = None
    degree: OptionalText = None
    field_of_study: OptionalText = None
    start_date: OptionalText = None
    end_date: OptionalText = None
    gpa: OptionalText = None


class QwenCertification(QwenRecord):
    """Capture the single date and issuer returned for a credential."""

    name: OptionalText = None
    issuer: OptionalText = None
    date: OptionalText = None


class QwenAward(QwenCertification):
    """Capture an achievement with its optional description."""

    description: OptionalText = None


class QwenProject(QwenRecord):
    """Store project details and the model's single project URL."""

    name: OptionalText = None
    description: OptionalText = None
    technologies: list[Text] = Field(default_factory=list)
    url: OptionalText = None


class QwenOutput(QwenRecord):
    """Mirror the selected fine-tune's output before mapping to public fields."""

    full_name: OptionalText = None
    email: OptionalText = None
    phone: OptionalText = None
    location: QwenLocation | None = None
    links: list[Text] = Field(default_factory=list)
    summary: OptionalText = None
    skills: list[Text] = Field(default_factory=list)
    experience: list[QwenExperience] = Field(default_factory=list)
    education: list[QwenEducation] = Field(default_factory=list)
    certifications: list[QwenCertification] = Field(default_factory=list)
    awards_achievements: list[QwenAward] = Field(default_factory=list)
    projects: list[QwenProject] = Field(default_factory=list)
    spoken_languages: list[Text] = Field(default_factory=list)


def read_qwen_output(raw: dict[str, Any], warnings: list[ExtractionWarning]) -> QwenOutput:
    """Keep valid sibling fields while reporting discarded Qwen values without their contents."""
    try:
        return QwenOutput.model_validate(raw)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
    if any(not error["loc"] for error in errors):
        # An invalid root cannot be recovered by dropping individual fields.
        return QwenOutput()

    cleaned = deepcopy(raw)
    # Visit later array elements first so removing one cannot shift a pending index.
    for error in reversed(errors):
        *parents, key = error["loc"]
        container = cleaned
        for part in parents:
            container = container[part]
        del container[key]
        unknown = error["type"] == "extra_forbidden"
        message = (
            "An unsupported model field was ignored."
            if unknown else "A model field with an invalid type or value was excluded."
        )
        warnings.append(ExtractionWarning(
            code="UNKNOWN_FIELD" if unknown else "INVALID_FIELD", message=message,
        ))
    return QwenOutput.model_validate(cleaned)
