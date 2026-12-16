"""Small synthetic checks for comparing quantizations and local hardware."""

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

from cv_extractor.model.runtime import InvalidOutput, parse_resume

if TYPE_CHECKING:
    from llama_cpp import Llama


@dataclass(frozen=True)
class Case:
    """Pair a synthetic CV with expected identity, skills and employer-title pairs."""

    language: str
    name: str
    email: str
    skill: str
    jobs: tuple[tuple[str, str], ...]
    text: str


CASES = (
    Case(
        "en", "Robin Sample", "robin@example.org", "Python",
        (("Example Labs", "Data Engineer"), ("Example Works", "Analyst")),
        "Robin Sample\nrobin@example.org\nSkills: Python, SQL\nExperience\n"
        "Data Engineer | Example Labs | 2023 - Present\nAnalyst | Example Works | 2020 - 2022",
    ),
    Case(
        "ar", "سارة مثال", "sara@example.org", "بايثون",
        (("شركة المثال", "مهندسة بيانات"),),
        "سارة مثال\nsara@example.org\nالمهارات: بايثون\nالخبرة العملية\n"
        "مهندسة بيانات | شركة المثال | 2022 - حتى الآن",
    ),
    Case(
        "mixed", "نور مثال", "nour@example.org", "Flutter",
        (("Example Apps", "Mobile Developer"),),
        "نور مثال\nnour@example.org\nالمهارات: Flutter, Dart\nالخبرة العملية\n"
        "Mobile Developer | Example Apps | 2021 - Present",
    ),
)


def check_fields(case: Case, record: dict[str, Any]) -> dict[str, bool]:
    """Compare raw output to exact expected values, keeping each role with its employer."""
    skills = record.get("skills")
    jobs = record.get("experience")
    return {
        "full_name": record.get("full_name") == case.name,
        "email": record.get("email") == case.email,
        "skill_present": isinstance(skills, list) and case.skill in skills,
        "job_pairs": isinstance(jobs, list) and len(jobs) == len(case.jobs) and all(
            any(
                isinstance(job, dict) and job.get("company") == company and job.get("title") == title
                for job in jobs
            )
            for company, title in case.jobs
        ),
    }


def evaluate(model: "Llama") -> list[dict[str, Any]]:
    """Report field checks, elapsed time and process RSS after each synthetic run."""
    from psutil import Process

    process = Process()
    results = []
    for case in CASES:
        started = perf_counter()
        try:
            record = parse_resume(model, case.text)
            valid = True
        except InvalidOutput:
            record = {}
            valid = False
        results.append({
            "language": case.language,
            "seconds": round(perf_counter() - started, 3),
            "rss_mib": round(process.memory_info().rss / (1024 ** 2), 1),
            "complete_json_object": valid,
            "checks": check_fields(case, record),
        })
    return results
