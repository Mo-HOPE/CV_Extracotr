"""Verify that the package can start without optional inference dependencies."""

import subprocess
import sys
import unittest


class PackageTests(unittest.TestCase):
    """Check package availability in the installed Python environment."""

    def test_offline_imports(self) -> None:
        """Import all components in a fresh interpreter without loading a model."""
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "from cv_extractor import documents, gpu, model, normalization, schemas, services, validation",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
