"""Exercise field evidence and source checks without model inference."""

import unittest

from cv_extractor.schemas import Experience
from cv_extractor.validation.evidence import check_job_text, model_evidence, normalize_source_text


class EvidenceTests(unittest.TestCase):
    """Check the public paths used for evidence and warnings."""

    def test_normalized_job_text(self) -> None:
        """Keep copied text across whitespace and casing changes and warn on missing duties."""
        role = Experience(description="BUILT tests", responsibilities=["Built tests", "Led a team"])
        warnings = []
        check_job_text(role, normalize_source_text("Built\n  tests"), "job", warnings)
        self.assertEqual(role.description, "BUILT tests")
        self.assertEqual(role.responsibilities, ["Built tests"])
        self.assertEqual([warning.field for warning in warnings], ["job.responsibilities"])

    def test_populated_leaf_paths(self) -> None:
        """Include explicit false and zero values while omitting unknown and empty fields."""
        evidence = model_evidence({"jobs": [{"current": False, "end": None}], "score": 0, "links": []})
        self.assertEqual(set(evidence), {"extracted_data.jobs[0].current", "extracted_data.score"})
        self.assertTrue(all(item.source == "model" and item.verified is None for item in evidence.values()))
