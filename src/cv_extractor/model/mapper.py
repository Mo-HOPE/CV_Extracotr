"""Map validated Qwen sections into the public extraction contract."""

from typing import Any

from cv_extractor.normalization.dates import normalize_date, normalize_period
from cv_extractor.normalization.grades import normalize_grade
from cv_extractor.normalization.links import classify_links
from cv_extractor.schemas import (
    Address, Award, Certification, CVData, DocumentAnalysis, Education, Experience,
    ExtractionMetadata, ExtractionResult, ExtractionWarning, Language, Link,
    PersonalInfo, Project, Skill,
)
from cv_extractor.schemas.metadata import Status
from cv_extractor.validation.evidence import check_job_text, model_evidence, normalize_source_text

from .checkpoints import MODEL_NAME
from .output import (
    QwenAward, QwenCertification, QwenEducation, QwenExperience, QwenOutput,
    QwenProject, read_qwen_output,
)


def _map_personal_info(data: QwenOutput, warnings: list[ExtractionWarning]) -> PersonalInfo:
    """Map contact fields and warn when the reported name repeats a contact value."""
    location = data.location
    address = None
    if location and any((location.city, location.state, location.country)):
        address = Address(city=location.city, region=location.state, country=location.country)
    name = data.full_name
    if name and name in (data.email, data.phone):
        name = None
        warnings.append(ExtractionWarning(
            code="CONFLICTING_VALUES", field="extracted_data.personal_info.full_name",
            message="The reported name duplicates a contact value.",
        ))
    return PersonalInfo(
        full_name=name,
        emails=[data.email] if data.email else [],
        phones=[data.phone] if data.phone else [],
        address=address,
    )


def _map_experience(
    jobs: list[QwenExperience], warnings: list[ExtractionWarning], source_text: str | None
) -> list[Experience]:
    """Map nonempty roles and check job prose when the original CV text is available."""
    roles: list[Experience] = []
    source = normalize_source_text(source_text) if source_text is not None else None
    for job in jobs:
        path = f"extracted_data.experience[{len(roles)}]"
        role = Experience(
            company=job.company,
            position=job.title,
            location=job.location,
            description=job.description,
            responsibilities=list(dict.fromkeys(job.highlights)),
            **normalize_period(
                job.start_date, job.end_date, is_current=job.is_current, path=path, warnings=warnings
            ),
        )
        if source is not None:
            check_job_text(role, source, path, warnings)
        if any(role.model_dump(exclude={"is_current"}).values()):
            roles.append(role)
    return roles


def _map_education(
    studies: list[QwenEducation], warnings: list[ExtractionWarning]
) -> list[Education]:
    """Map academic records with normalized dates and numeric or written grades."""
    records: list[Education] = []
    for study in studies:
        path = f"extracted_data.education[{len(records)}]"
        gpa, grade = normalize_grade(study.gpa)
        education = Education(
            institution=study.institution,
            degree=study.degree,
            field_of_study=study.field_of_study,
            gpa=gpa,
            grade=grade,
            **normalize_period(study.start_date, study.end_date, path=path, warnings=warnings),
        )
        if any(education.model_dump(exclude={"is_current"}).values()):
            records.append(education)
    return records


def _map_certifications(
    certificates: list[QwenCertification], warnings: list[ExtractionWarning]
) -> list[Certification]:
    """Map each nonempty credential and use its reported date as the issue date."""
    records: list[Certification] = []
    for cert in certificates:
        path = f"extracted_data.certifications[{len(records)}].issue_date"
        credential = Certification(
            name=cert.name, issuer=cert.issuer, issue_date=normalize_date(cert.date, path, warnings)
        )
        if any(credential.model_dump().values()):
            records.append(credential)
    return records


def _map_awards(awards: list[QwenAward], warnings: list[ExtractionWarning]) -> list[Award]:
    """Map achievements to awards, retaining their descriptions and date precision."""
    records: list[Award] = []
    for award in awards:
        path = f"extracted_data.awards[{len(records)}].date"
        achievement = Award(
            name=award.name,
            issuer=award.issuer,
            description=award.description,
            date=normalize_date(award.date, path, warnings),
        )
        if any(achievement.model_dump().values()):
            records.append(achievement)
    return records


def _map_projects(projects: list[QwenProject]) -> list[Project]:
    """Convert nonempty projects with a single optional URL into public project records."""
    return [
        Project(
            name=project.name,
            description=project.description,
            technologies=list(dict.fromkeys(project.technologies)),
            links=[Link(url=project.url)] if project.url else [],
        )
        for project in projects
        if any(project.model_dump().values())
    ]


def map_qwen_output(
    raw: dict[str, Any],
    *,
    include_evidence: bool = False,
    document: DocumentAnalysis | None = None,
    source_text: str | None = None,
) -> ExtractionResult:
    """Map Qwen JSON to v1, checking job prose when the original text is available."""
    warnings: list[ExtractionWarning] = []
    data = read_qwen_output(raw, warnings)
    cv = CVData(
        personal_info=_map_personal_info(data, warnings),
        social_links=classify_links(data.links),
        professional_summary=data.summary,
        skills=[Skill(name=name) for name in dict.fromkeys(data.skills)],
        languages=[Language(name=name) for name in dict.fromkeys(data.spoken_languages)],
        experience=_map_experience(data.experience, warnings, source_text),
        education=_map_education(data.education, warnings),
        certifications=_map_certifications(data.certifications, warnings),
        awards=_map_awards(data.awards_achievements, warnings),
        projects=_map_projects(data.projects),
    )
    status: Status = "partial" if warnings else "success"
    if cv == CVData():
        status = "failed"
        warnings.append(ExtractionWarning(
            code="INVALID_MODEL_OUTPUT", message="No usable CV fields were returned."
        ))
    return ExtractionResult(
        extracted_data=cv,
        document_analysis=document or DocumentAnalysis(),
        metadata=ExtractionMetadata(status=status, model=MODEL_NAME, warnings=warnings),
        evidence=model_evidence(cv.model_dump()) if include_evidence else None,
    )
