"""Check shared value normalization independently of any model response."""

import unittest

from cv_extractor.normalization.dates import normalize_date, normalize_period
from cv_extractor.normalization.grades import normalize_grade
from cv_extractor.normalization.links import classify_links


class NormalizationTests(unittest.TestCase):
    """Check date precision, status conflicts, grade formats and profile selection."""

    def test_partial_dates(self) -> None:
        """Retain date precision and attach a warning to the specified invalid field."""
        warnings = []
        for raw, expected in (("2020", "2020"), ("02/2020", "2020-02"), ("2020-02-29", "2020-02-29")):
            self.assertEqual(normalize_date(raw, "date", warnings), expected)
        self.assertFalse(warnings)
        self.assertIsNone(normalize_date("2021-02-29", "issue_date", warnings))
        self.assertEqual(warnings[0].field, "issue_date")

    def test_period_current_status(self) -> None:
        """Distinguish an unknown end date, an ongoing period and a conflict."""
        warnings = []
        unknown = normalize_period("2021", None, path="role", warnings=warnings)
        ongoing = normalize_period("2021", "حتى الآن", path="role", warnings=warnings)
        self.assertIsNone(unknown["is_current"])
        self.assertTrue(ongoing["is_current"])
        self.assertIsNone(ongoing["end_date"])
        self.assertFalse(warnings)
        conflict = normalize_period("2021", "Present", is_current=False, path="role", warnings=warnings)
        self.assertIsNone(conflict["is_current"])
        self.assertEqual(warnings[0].field, "role.is_current")

    def test_grade_fallback(self) -> None:
        """Preserve unrecognized grades and avoid inventing a missing scale."""
        self.assertEqual(normalize_grade("Pass"), (None, "Pass"))
        self.assertEqual(normalize_grade(None), (None, None))
        grade, description = normalize_grade("3.75")
        self.assertEqual(grade.value, 3.75)
        self.assertIsNone(grade.scale)
        self.assertIsNone(description)

    def test_additional_links(self) -> None:
        """Retain secondary profile URLs and remove only exact duplicates."""
        profiles = classify_links(["github.com/a", "github.com/a", "github.com/b", "example.org"])
        self.assertEqual(profiles.github, "github.com/a")
        self.assertEqual([link.url for link in profiles.other], ["github.com/b", "example.org"])
