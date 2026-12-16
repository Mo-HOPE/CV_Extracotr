"""Validate the complete public contract independently of the model runtime."""

import json
import unittest

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from cv_extractor.schemas import (
    GPA, CVData, Experience, ExtractionResult, Language, PersonalInfo, export_schema,
)


class SchemaTests(unittest.TestCase):
    """Exercise public serialization, constraints and missing data conventions."""

    def test_complete_result_round_trip(self) -> None:
        """Retain every section, including future fields, across JSON serialization."""
        result = ExtractionResult.model_validate({
            "schema_version": "1.0.0",
            "extracted_data": {
                "personal_info": {
                    "full_name": "نور مثال", "professional_title": "Developer",
                    "emails": ["nour@example.org", "work@example.org"],
                    "phones": ["+12025550101", "+12025550102"],
                    "address": {"raw": "Cairo, Egypt", "city": "Cairo", "postal_code": "00123"},
                },
                "social_links": {"other": [{"label": "Blog", "url": "https://example.org"}]},
                "professional_summary": "Mobile developer.",
                "experience": [{
                    "company": "Sample", "position": "Developer", "start_date": "2024-02-29",
                    "is_current": True, "responsibilities": ["Testing"], "technologies": ["Dart"],
                }],
                "education": [{"degree": "BSc", "gpa": {"value": 3.7, "scale": 4.0}}],
                "skills": [{"name": "Flutter", "category": "Frameworks"}],
                "languages": [{"name": "English", "cefr_level": "B2"}],
                "projects": [{"name": "Demo", "links": [{"url": "https://example.org/demo"}]}],
                "certifications": [{"name": "Developer", "issue_date": "2024-03"}],
                "courses": [{"name": "Testing", "provider": "Example Academy"}],
                "awards": [{"name": "Best Demo", "date": "2024"}],
                "volunteering": [{"role": "Mentor", "start_date": "2023"}],
                "publications": [{"title": "Testing", "publisher": "Example"}],
                "interests": ["Photography"],
                "additional_sections": [{"heading": "Memberships", "content": "Example club"}],
            },
            "calculated_data": {"total_companies": 1, "total_experience_months": 12},
            "document_analysis": {"file_type": "pdf", "page_count": 2, "is_scanned": False},
            "metadata": {"status": "success", "processing_time_ms": 123, "device": "cpu"},
            "evidence": {
                "extracted_data.personal_info.full_name": {
                    "source": "model", "page": 1, "verified": True, "original_text": "نور مثال",
                }
            },
        })
        serialized = result.model_dump_json()
        self.assertEqual(ExtractionResult.model_validate_json(serialized), result)
        schema = export_schema()
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(json.loads(serialized))
        self.assertEqual(result.extracted_data.personal_info.address.postal_code, "00123")

    def test_missing_values(self) -> None:
        """Preserve unknown measurements and optional scalars without sharing collections."""
        result = ExtractionResult.model_validate({"metadata": {"status": "failed"}})
        obj = result.model_dump(mode="json")
        self.assertEqual(set(obj), {
            "schema_version", "extracted_data", "document_analysis", "calculated_data", "metadata",
        })
        self.assertEqual(obj["schema_version"], "1.0.0")
        self.assertIsNone(obj["calculated_data"]["total_companies"])
        self.assertIsNone(obj["document_analysis"]["formatting"])
        self.assertEqual(obj["extracted_data"]["personal_info"]["phones"], [])
        self.assertIsNone(PersonalInfo(full_name=" ").full_name)
        self.assertIsNone(Experience().is_current)
        result.extracted_data.interests.append("Reading")
        self.assertEqual(CVData().interests, [])
        validator = Draft202012Validator(export_schema())
        validator.validate(obj)
        del obj["extracted_data"]["courses"]
        self.assertFalse(validator.is_valid(obj))

    def test_date_precision_and_order(self) -> None:
        """Allow partial dates but reject calendar errors and conflicting ranges."""
        for date in ("2023", "2023-02", "2024-02-29"):
            self.assertEqual(Experience(start_date=date).start_date, date)
        self.assertEqual(Experience(start_date="2020-07", end_date="2020").end_date, "2020")
        for values in (
            {"start_date": "2023-02-29"}, {"end_date": "2024-13"}, {"end_date": "0000"},
            {"start_date": "2021-06", "end_date": "2021-05"},
            {"end_date": "2020", "is_current": True}, {"is_current": "false"},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                Experience.model_validate(values)

    def test_strict_types_and_known_fields(self) -> None:
        """Reject scalar coercion, unsupported versions, invalid codes and unknown keys."""
        for model, fields in (
            (ExtractionResult, {"schema_version": "2.0.0", "metadata": {"status": "success"}}),
            (ExtractionResult, {"metadata": {"status": "invalid"}}),
            (ExtractionResult, {"metadata": {"status": "success", "processing_time_ms": -1}}),
            (PersonalInfo, {"full_name": 123}),
            (PersonalInfo, {"emails": "nour@example.org"}),
            (PersonalInfo, {"unexpected": "value"}),
            (Language, {"name": "English", "cefr_level": "D4"}),
            (GPA, {"value": 5, "scale": 4}),
        ):
            with self.subTest(model=model, fields=fields), self.assertRaises(ValidationError):
                model.model_validate(fields)
