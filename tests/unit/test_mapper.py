"""Check conversion from the embedded Qwen template to the public contract."""

import unittest
from copy import deepcopy

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from cv_extractor.model.mapper import map_qwen_output
from cv_extractor.model.output import QwenOutput
from cv_extractor.schemas import export_schema


class MapperTests(unittest.TestCase):
    """Use synthetic model responses to test mapping without inference."""

    def test_all_qwen_sections(self) -> None:
        """Map every supported section and keep unrelated links and employers separate."""
        raw = {
            "full_name": " Robin Sample ", "email": "robin@example.org", "phone": "0123456",
            "location": {"city": "London", "state": "Greater London", "country": "UK"},
            "links": [
                "https://www.linkedin.com/in/sample", "github.com/sample",
                "https://github.com.example.org/profile", "github.com/sample",
            ],
            "summary": "Developer.",
            "skills": ["Python", "SQL", "Python"],
            "experience": [
                {"company": "A", "title": "Engineer", "highlights": ["Testing"],
                 "start_date": "Jan 2023", "end_date": "Present", "is_current": True},
                {"company": "B", "title": "Analyst", "start_date": "2020",
                 "end_date": "2022-05-01", "is_current": False},
            ],
            "education": [{"institution": "Example", "gpa": "3.7 / 4", "end_date": "2019"}],
            "certifications": [{"name": "Certificate", "issuer": "Academy", "date": "2024-04"}],
            "awards_achievements": [{"name": "Best Demo", "issuer": "Example", "date": "2024"}],
            "projects": [{"name": "Demo", "technologies": ["SQL"], "url": "https://example.org"}],
            "spoken_languages": ["English", "Arabic"],
        }
        result = map_qwen_output(raw, include_evidence=True)
        cv = result.extracted_data
        self.assertEqual(result.metadata.status, "success")
        self.assertEqual(cv.personal_info.full_name, "Robin Sample")
        self.assertEqual(cv.personal_info.phones, ["0123456"])
        self.assertEqual(cv.personal_info.address.region, "Greater London")
        self.assertEqual(cv.social_links.github, "github.com/sample")
        self.assertEqual(cv.social_links.linkedin, raw["links"][0])
        self.assertEqual([link.url for link in cv.social_links.other], [raw["links"][2]])
        self.assertIsNone(cv.social_links.portfolio)
        self.assertEqual(cv.professional_summary, "Developer.")
        self.assertEqual([s.name for s in cv.skills], ["Python", "SQL"])
        self.assertIsNone(cv.skills[0].category)
        first, second = cv.experience
        self.assertEqual(first.responsibilities, ["Testing"])
        self.assertEqual((first.company, first.position, first.start_date), ("A", "Engineer", "2023-01"))
        self.assertTrue(first.is_current)
        self.assertIsNone(first.end_date)
        self.assertEqual((second.company, second.position, second.end_date), ("B", "Analyst", "2022-05-01"))
        self.assertEqual(cv.education[0].gpa.model_dump(), {"value": 3.7, "scale": 4.0})
        self.assertEqual(cv.certifications[0].issue_date, "2024-04")
        self.assertEqual(cv.awards[0].name, "Best Demo")
        self.assertEqual(cv.projects[0].links[0].url, "https://example.org")
        self.assertEqual(cv.languages[1].name, "Arabic")
        self.assertEqual(cv.courses, [])
        self.assertIsNone(result.calculated_data.total_experience_months)
        evidence = result.evidence["extracted_data.experience[1].is_current"]
        self.assertEqual(evidence.source, "model")
        self.assertIsNone(evidence.verified)
        self.assertIsNone(evidence.original_text)
        self.assertNotIn("extracted_data.personal_info.professional_title", result.evidence)
        Draft202012Validator(export_schema()).validate(result.model_dump(mode="json"))

    def test_incomplete_record_and_empty_placeholders(self) -> None:
        """Ignore empty model rows and preserve the unknown status of a missing date."""
        result = map_qwen_output({
            "full_name": "نور مثال", "phone": " ", "location": {"state": None}, "skills": None,
            "experience": [{"is_current": False, "highlights": []}, {"title": "Engineer"}],
            "certifications": [{}], "projects": [{}], "education": [{}],
        })
        cv = result.extracted_data
        self.assertEqual(result.metadata.status, "success")
        self.assertEqual(cv.personal_info.full_name, "نور مثال")
        self.assertEqual(cv.personal_info.phones, [])
        self.assertIsNone(cv.personal_info.address)
        self.assertEqual(len(cv.experience), 1)
        self.assertIsNone(cv.experience[0].is_current)
        self.assertEqual(cv.projects + cv.skills + cv.education + cv.certifications, [])

    def test_malformed_fields_and_extras(self) -> None:
        """Discard unexpected values without mutating input or leaking their contents."""
        raw = {
            "full_name": "Example", "email": {"bad": "private"}, "private": "private",
            "skills": [1, "SQL", False], "projects": [None, {"name": "Demo", "url": 3}],
            "experience": [{"company": "A", "highlights": [True, "Testing", None]}],
        }
        original = deepcopy(raw)
        with self.assertRaises(ValidationError):
            QwenOutput.model_validate(raw)
        result = map_qwen_output(raw)
        self.assertEqual(raw, original)
        self.assertEqual(result.metadata.status, "partial")
        self.assertIn("UNKNOWN_FIELD", [warning.code for warning in result.metadata.warnings])
        self.assertEqual(result.extracted_data.skills[0].name, "SQL")
        self.assertEqual(result.extracted_data.experience[0].responsibilities, ["Testing"])
        self.assertEqual(result.extracted_data.projects[0].name, "Demo")
        self.assertNotIn("private", result.model_dump_json())

    def test_invalid_dates_and_name_conflict(self) -> None:
        """Report contradictory contact or date fields and keep usable job details."""
        result = map_qwen_output({
            "full_name": "nour@example.org", "email": "nour@example.org",
            "experience": [
                {"company": "A", "start_date": "2024-02-30", "end_date": "unknown"},
                {"company": "B", "start_date": "2024-04", "end_date": "2023"},
                {"company": "C", "is_current": True, "end_date": "2020"},
            ],
        })
        self.assertEqual(result.metadata.status, "partial")
        self.assertIsNone(result.extracted_data.personal_info.full_name)
        self.assertEqual(result.extracted_data.personal_info.emails, ["nour@example.org"])
        self.assertIsNone(result.extracted_data.experience[0].start_date)
        self.assertIsNone(result.extracted_data.experience[1].end_date)
        self.assertIsNone(result.extracted_data.experience[2].is_current)
        self.assertEqual(
            {w.code for w in result.metadata.warnings}, {"CONFLICTING_VALUES", "INVALID_DATE"}
        )

    def test_unsupported_job_text(self) -> None:
        """Remove invented prose without losing copied lines, the role or the employer."""
        raw = {"experience": [{
            "title": "Developer", "company": "Example", "description": "Led five teams",
            "highlights": ["Built tests", "Released a new platform"],
        }]}
        result = map_qwen_output(
            raw, source_text="Developer | Example\nBuilt\n  tests", include_evidence=True
        )
        role = result.extracted_data.experience[0]
        self.assertEqual(role.responsibilities, ["Built tests"])
        self.assertIsNone(role.description)
        self.assertEqual(result.metadata.status, "partial")
        self.assertEqual([w.code for w in result.metadata.warnings], ["UNVERIFIED_FIELD"] * 2)
        self.assertNotIn("Led five teams", result.model_dump_json())
        self.assertNotIn("Released a new platform", result.model_dump_json())

    def test_grading_systems(self) -> None:
        """Preserve standalone values, percentages and grades without assuming a scale."""
        result = map_qwen_output({"education": [{"gpa": g} for g in ("3.5", "90%", "Excellent")]})
        numeric, percentage, written = result.extracted_data.education
        self.assertIsNone(numeric.gpa.scale)
        self.assertEqual(percentage.gpa.scale, 100)
        self.assertEqual(written.grade, "Excellent")

    def test_no_usable_fields(self) -> None:
        """Never report a successful extraction for an empty or unsupported record."""
        for raw in ([], {}, {"unsupported": "value"}, {"full_name": " ", "experience": [{}]}):
            result = map_qwen_output(raw)
            self.assertEqual(result.metadata.status, "failed")
            self.assertEqual(result.metadata.warnings[-1].code, "INVALID_MODEL_OUTPUT")
