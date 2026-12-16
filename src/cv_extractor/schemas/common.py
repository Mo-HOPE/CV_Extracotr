"""Shared types for the versioned public CV contract."""

from datetime import date
from typing import Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator


class Schema(BaseModel):
    """Validate public fields without implicit type conversions or unknown keys."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
        json_schema_serialization_defaults_required=True,
    )


def blank_to_none(value: Any) -> Any:
    """Convert a blank scalar string to null and leave other inputs for validation."""
    return None if isinstance(value, str) and not value.strip() else value


def check_calendar_date(value: str) -> str:
    """Check calendar validity while preserving the supplied year, month or day precision."""
    year, month, day = (value.split("-") + ["1", "1"])[:3]
    date(int(year), int(month), int(day))
    return value


def reversed_range(start: str | None, end: str | None) -> bool:
    """Compare normalized dates at the precision common to both endpoints."""
    if start is None or end is None:
        return False
    length = min(len(start), len(end))
    return start[:length] > end[:length]


Text = Annotated[str, Field(min_length=1)]
OptionalText = Annotated[Text | None, BeforeValidator(blank_to_none)]
PartialDate = Annotated[
    str,
    Field(pattern=r"^[0-9]{4}(-(?:0[1-9]|1[0-2])(-(?:0[1-9]|[12][0-9]|3[01]))?)?$"),
    AfterValidator(check_calendar_date),
]
OptionalDate = Annotated[PartialDate | None, BeforeValidator(blank_to_none)]


class Link(Schema):
    """Store a URL and an optional label from a CV or project."""

    label: OptionalText = None
    url: Text


class DateRange(Schema):
    """Describe a period using only the date precision available in the CV."""

    start_date: OptionalDate = None
    end_date: OptionalDate = None

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        """Reject reversed periods when the dates can be compared at shared precision."""
        if reversed_range(self.start_date, self.end_date):
            raise ValueError("End date precedes start date.")
        return self


class OngoingPeriod(DateRange):
    """Represent a period with explicit, unknown or completed current status."""

    is_current: bool | None = None

    @model_validator(mode="after")
    def validate_current(self) -> Self:
        """Reject a completed end date on an explicitly ongoing record."""
        if self.is_current and self.end_date:
            raise ValueError("Current records cannot have an end date.")
        return self
