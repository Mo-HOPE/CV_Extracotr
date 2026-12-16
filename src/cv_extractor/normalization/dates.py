"""Normalize dates and periods without assuming missing components."""

from datetime import datetime
from typing import TypedDict

from pydantic import TypeAdapter, ValidationError

from cv_extractor.schemas import ExtractionWarning
from cv_extractor.schemas.common import PartialDate, reversed_range

_DATE = TypeAdapter(PartialDate)
_CURRENT = {"present", "current", "ongoing", "now", "حتى الآن", "الآن", "اليوم"}


class NormalizedPeriod(TypedDict):
    """Represent normalized dates and the explicitly known status of a period."""

    start_date: str | None
    end_date: str | None
    is_current: bool | None


def normalize_date(value: str | None, field: str, warnings: list[ExtractionWarning]) -> str | None:
    """Return a year, month or day without adding missing date components."""
    if value is None:
        return None
    try:
        return _DATE.validate_python(value)
    except ValidationError:
        for fmt in ("%b %Y", "%B %Y", "%m/%Y"):
            try:
                parsed = datetime.strptime(value, fmt)
                return f"{parsed.year:04d}-{parsed.month:02d}"
            except ValueError:
                continue
    warnings.append(ExtractionWarning(
        code="INVALID_DATE", field=field, message="The date could not be interpreted."
    ))
    return None


def normalize_period(
    start_date: str | None,
    end_date: str | None,
    *,
    is_current: bool | None = None,
    path: str,
    warnings: list[ExtractionWarning],
) -> NormalizedPeriod:
    """Normalize a date range and append conflicts or invalid dates to the field warnings."""
    start = normalize_date(start_date, f"{path}.start_date", warnings)
    current = is_current
    if end_date and end_date.casefold() in _CURRENT:
        end = None
        conflict = current is False
        current = True
    else:
        end = normalize_date(end_date, f"{path}.end_date", warnings)
        conflict = current is True and end is not None
    if conflict:
        current = None
        warnings.append(ExtractionWarning(
            code="CONFLICTING_VALUES", field=f"{path}.is_current",
            message="The end date conflicts with the reported current status.",
        ))
    if reversed_range(start, end):
        warnings.append(ExtractionWarning(
            code="INVALID_DATE", field=path, message="The date range is reversed.",
        ))
        start = end = None
    return {"start_date": start, "end_date": end, "is_current": current}
