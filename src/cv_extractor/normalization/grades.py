"""Convert academic grades while retaining unrecognized descriptions."""

from cv_extractor.schemas import GPA


def normalize_grade(value: str | None) -> tuple[GPA | None, str | None]:
    """Split a numeric GPA and scale, preserving unparsed grade descriptions verbatim."""
    if not value:
        return None, None
    number, separator, scale = value.partition("/")
    if value.endswith("%"):
        number, separator, scale = value[:-1], "/", "100"
    try:
        return GPA(value=float(number), scale=float(scale) if separator else None), None
    except ValueError:
        return None, value
