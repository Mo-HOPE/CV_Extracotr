"""Check copied job text and record the origin of populated CV fields."""

from typing import Any

from cv_extractor.schemas import Experience, ExtractionWarning, FieldEvidence


def normalize_source_text(text: str) -> str:
    """Ignore casing and whitespace differences when checking copied job text."""
    return " ".join(text.split()).casefold()


def check_job_text(
    role: Experience, source: str, path: str, warnings: list[ExtractionWarning]
) -> None:
    """Remove unsupported role text in place and append warnings using a normalized source."""
    if role.description and normalize_source_text(role.description) not in source:
        role.description = None
        warnings.append(ExtractionWarning(
            code="UNVERIFIED_FIELD", field=f"{path}.description",
            message="The job description could not be located in the CV and was excluded.",
        ))
    supported = [item for item in role.responsibilities if normalize_source_text(item) in source]
    if len(supported) != len(role.responsibilities):
        role.responsibilities = supported
        warnings.append(ExtractionWarning(
            code="UNVERIFIED_FIELD", field=f"{path}.responsibilities",
            message="Responsibilities missing from the CV text were excluded.",
        ))


def model_evidence(value: Any, path: str = "extracted_data") -> dict[str, FieldEvidence]:
    """Mark populated model fields without claiming source verification or page numbers."""
    evidence: dict[str, FieldEvidence] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            evidence.update(model_evidence(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            evidence.update(model_evidence(item, f"{path}[{index}]"))
    elif value is not None:
        evidence[path] = FieldEvidence(source="model")
    return evidence
