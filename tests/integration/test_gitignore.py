"""Check repository privacy rules using synthetic paths without writing files."""

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "Requires a Git checkout")
class GitIgnoreTests(unittest.TestCase):
    """Verify exclusions for private data and exceptions for project files."""

    def test_repository_exclusions(self) -> None:
        """Check which sample paths Git ignores, including already tracked paths."""
        private = {
            "AGENTS.md",
            "docs/model.md",
            ".env",
            ".env.production",
            "secrets/api-token",
            "credentials.json",
            "config/private.key",
            "candidate.pdf",
            "candidate.docx",
            "scan.png",
            "data/input/candidate.txt",
            "data/output/candidate.json",
            "data/tmp/page.txt",
            "logs/request.json",
            "models/checkpoint/config.json",
            "checkpoint.gguf",
            "cache/download.gguf.part",
            "sample.cv.txt",
            "sample.cv.json",
            "q8.eval.json",
            "benchmarks/results/report.json",
        }
        public = {
            ".env.example",
            "README.md",
            "models/.gitkeep",
            "src/cv_extractor/model/__init__.py",
            "tests/fixtures/synthetic.json",
        }
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", *sorted(private | public)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertSetEqual(set(result.stdout.splitlines()), private)
