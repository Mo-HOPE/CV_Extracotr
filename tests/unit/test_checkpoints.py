"""Verify local checkpoint handling with small in-memory responses."""

import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cv_extractor.model.checkpoints import REVISION, Checkpoint, download


class CheckpointTests(unittest.TestCase):
    """Exercise integrity verification and cleanup without model files or network access."""

    def setUp(self) -> None:
        """Create a temporary destination and synthetic reference digest for each test."""
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "cache"
        self.data = b"synthetic checkpoint"
        self.checkpoint = Checkpoint("test.gguf", len(self.data), hashlib.sha256(self.data).hexdigest())
        self.fetch = self.enterContext(patch("cv_extractor.model.checkpoints.urlopen"))

    def test_verified_file_is_reused(self) -> None:
        """Ensure that two requests for a valid file cause a single pinned fetch."""
        self.fetch.return_value = io.BytesIO(self.data)
        target = download(self.checkpoint, self.directory)
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(download(self.checkpoint, self.directory), target)
        self.fetch.assert_called_once()
        self.assertIn(f"/resolve/{REVISION}/test.gguf", self.fetch.call_args.args[0])

    def test_corrupt_download_never_replaces_existing_file(self) -> None:
        """Reject partial, oversized and incorrect same-size responses before replacement."""
        self.directory.mkdir()
        target = self.directory / self.checkpoint.filename
        target.write_bytes(b"previous")
        for block in (b"short", self.data + b"extra", b"x" * len(self.data)):
            with self.subTest(size=len(block)):
                self.fetch.return_value = io.BytesIO(block)
                with self.assertRaises(ValueError):
                    download(self.checkpoint, self.directory)
                self.assertEqual(target.read_bytes(), b"previous")
                self.assertEqual(list(self.directory.iterdir()), [target])

    def test_failed_connection_cleans_up(self) -> None:
        """Leave no partial files when the connection times out."""
        self.fetch.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            download(self.checkpoint, self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])
