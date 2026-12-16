"""Exercise the local website and extraction service without real model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from flask import Response

from cv_extractor.cli import main
from cv_extractor.model.checkpoints import CHECKPOINTS
from cv_extractor.schemas import ExtractionResult
from cv_extractor.web import create_app, serve
from tests.documents import make_docx, make_pdf


class WebsiteTests(unittest.TestCase):
    """Send in-memory uploads to a Flask client with synthetic model responses."""

    def setUp(self) -> None:
        """Create an isolated model directory and simulate a GPU-enabled runtime."""
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.gpu = self.enterContext(patch("cv_extractor.web.gpu_available", return_value=True))
        self.load = self.enterContext(patch("cv_extractor.model.session.load_model"))
        self.prepare = self.enterContext(patch("cv_extractor.model.session.PromptPrefix.prepare"))
        self.prefix = self.prepare.return_value
        self.prefix.tokens = (1, 2, 3)
        self.clear = self.enterContext(patch("cv_extractor.model.session.clear_context"))
        self.infer = self.enterContext(patch("cv_extractor.model.session.parse_resume"))
        self.infer.return_value = {"full_name": "Robin Sample", "email": "robin@example.org"}
        self.app = create_app(CHECKPOINTS["q8"], self.directory)
        self.client = self.app.test_client()
        self.addCleanup(self.app.extensions["model_session"].unload)

    def preload(self, device: str = "gpu") -> Response:
        """Prepare a runtime without including any CV bytes."""
        return self.client.post("/api/model", headers={"X-CV-Device": device})

    def upload(self, content: bytes, kind: str = "txt", device: str = "cpu") -> Response:
        """Submit raw CV bytes with the browser's format and device headers."""
        return self.client.post(
            "/api/extract", data=content, content_type="application/octet-stream",
            headers={"X-CV-Format": kind, "X-CV-Device": device},
        )

    def test_cli_launch(self) -> None:
        """Keep configuration explicit when starting the local web server."""
        with patch("cv_extractor.web.serve") as serve:
            self.assertEqual(main(["web", "--device", "gpu", "--port", "8040"]), 0)
            serve.assert_called_once_with(CHECKPOINTS["q8"], Path("models"), "gpu", 8040)

    def test_server_shutdown(self) -> None:
        """Release a preloaded runtime if the web server exits unexpectedly."""
        self.preload()
        with (
            patch("cv_extractor.web.create_app", return_value=self.app),
            patch("cv_extractor.web.create_server") as listener,
            patch("cv_extractor.web.run_server", side_effect=KeyboardInterrupt),
            patch("builtins.print"),
            self.assertRaises(KeyboardInterrupt),
        ):
            serve(CHECKPOINTS["q8"], self.directory, "gpu", 8040)
        listener.assert_called_once_with(("127.0.0.1", 8040))
        self.load.return_value.__exit__.assert_called_once()

    def test_workspace(self) -> None:
        """Serve bundled resources and report missing weights without loading a model."""
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Model weights are missing", page.data)
        self.assertIn(b"Q8_0", page.data)
        self.assertIn("frame-ancestors 'none'", page.headers["Content-Security-Policy"])
        for asset in ("workspace.css", "workspace.js", "mark.svg", "upload.svg", "result.svg"):
            with self.client.get("/static/" + asset) as response:
                self.assertEqual(response.status_code, 200)
        self.infer.assert_not_called()
        self.load.assert_not_called()

    def test_preload_and_reuse(self) -> None:
        """Keep one runtime through a refresh, duplicate preload and two different CVs."""
        self.assertIsNone(self.client.get("/api/model").get_json()["device"])
        self.assertEqual(self.preload().get_json(), {"device": "gpu", "cached_tokens": 3})
        self.assertIn(b'value="gpu" checked', self.client.get("/").data)
        self.assertEqual(self.preload().status_code, 200)
        self.infer.assert_not_called()
        for content in (b"First CV", b"Second CV"):
            self.assertEqual(self.upload(content, device="gpu").status_code, 200)
            self.infer.assert_called_with(self.load.return_value.__enter__.return_value, content.decode())
        self.load.assert_called_once_with(CHECKPOINTS["q8"], self.directory, "gpu")
        self.prepare.assert_called_once_with(self.load.return_value.__enter__.return_value)
        self.assertEqual(self.prefix.restore.call_count, 2)
        self.assertEqual(self.clear.call_count, 2)
        self.load.return_value.__exit__.assert_not_called()
        self.client.delete("/api/model", headers={"X-CV-Device": "gpu"})
        self.load.return_value.__exit__.assert_called_once()
        self.assertEqual(self.client.get("/api/model").get_json(), {"device": None, "cached_tokens": 0})

    def test_cache_failure_fallback(self) -> None:
        """Disable an incomplete snapshot and preserve successful results on later calls."""
        self.prefix.restore.side_effect = RuntimeError("incomplete restore")
        self.assertEqual(self.upload(b"First CV").status_code, 200)
        self.assertEqual(self.clear.call_count, 2)
        self.assertEqual(self.client.get("/api/model").get_json()["cached_tokens"], 0)
        self.assertEqual(self.upload(b"Second CV").status_code, 200)
        self.prefix.restore.assert_called_once()
        self.assertEqual(self.clear.call_count, 3)
        self.prepare.assert_called_once()

    def test_unavailable_cache(self) -> None:
        """Retain verified inference if the runtime cannot capture sequence state."""
        self.prepare.side_effect = ImportError("missing cache API")
        self.assertEqual(self.preload().get_json(), {"device": "gpu", "cached_tokens": 0})
        self.clear.assert_called_once()
        self.assertEqual(self.upload(b"Sample CV", device="gpu").status_code, 200)
        self.prefix.restore.assert_not_called()
        self.assertEqual(self.clear.call_count, 2)

    def test_switch_and_failed_reload(self) -> None:
        """Release the previous device first and leave failed switches recoverable."""
        first, second = MagicMock(), MagicMock()
        self.load.side_effect = [first, FileNotFoundError("private path"), second]
        self.assertEqual(self.preload("cpu").status_code, 200)
        failure = self.preload()
        self.assertEqual(failure.status_code, 503)
        self.assertNotIn(b"private path", failure.data)
        first.__exit__.assert_called_once()
        self.assertIsNone(self.client.get("/api/model").get_json()["device"])
        self.assertEqual(self.preload().get_json()["device"], "gpu")
        self.assertEqual(self.prepare.call_count, 2)
        stale = self.client.delete("/api/model", headers={"X-CV-Device": "cpu"})
        self.assertEqual(stale.get_json()["device"], "gpu")
        second.__exit__.assert_not_called()

    def test_automatic_loading_and_context_failure(self) -> None:
        """Load lazily on readable input and discard a runtime after failed cleanup."""
        self.assertEqual(self.upload(b"First CV").status_code, 200)
        self.assertEqual(self.client.get("/api/model").get_json()["device"], "cpu")
        self.clear.side_effect = RuntimeError("private details")
        self.assertEqual(self.upload(b"Second CV").status_code, 500)
        self.load.assert_called_once()
        self.load.return_value.__exit__.assert_called_once()
        self.assertIsNone(self.client.get("/api/model").get_json()["device"])

    def test_extraction(self) -> None:
        """Return the public schema for each input type without storing uploaded files."""
        pdf, word = self.directory / "cv.pdf", self.directory / "cv.docx"
        make_pdf(pdf)
        make_docx(word)
        for kind, content in (
            ("pdf", pdf.read_bytes()), ("docx", word.read_bytes()), ("txt", b"Robin Sample"),
        ):
            with self.subTest(kind=kind):
                response = self.upload(content, kind, "gpu")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                record = ExtractionResult.model_validate_json(response.data)
                self.assertEqual(next(iter(response.get_json()["extracted_data"])), "personal_info")
                self.assertEqual(record.document_analysis.file_type, kind)
                self.assertEqual(record.extracted_data.personal_info.full_name, "Robin Sample")
                self.assertEqual(record.metadata.device, "gpu")
                self.assertIn("Robin Sample", self.infer.call_args.args[1])
                self.load.assert_called_once_with(CHECKPOINTS["q8"], self.directory, "gpu")
        self.assertEqual(set(self.directory.iterdir()), {pdf, word})

    def test_scans(self) -> None:
        """Skip image-only inference and report omitted pages with mixed content."""
        pdf = self.directory / "sample.pdf"
        make_pdf(pdf, pages=("scan",))
        result = self.upload(pdf.read_bytes(), "pdf").get_json()
        self.assertEqual(result["metadata"]["warnings"][0]["code"], "OCR_REQUIRED")
        self.assertEqual(result["metadata"]["status"], "failed")
        self.infer.assert_not_called()
        self.load.assert_not_called()
        make_pdf(pdf, pages=("scan", "plain"))
        result = self.upload(pdf.read_bytes(), "pdf").get_json()
        self.assertEqual(result["metadata"]["status"], "partial")
        self.infer.assert_called_once()

    def test_validation(self) -> None:
        """Reject invalid, oversized, untrusted and browser form requests before inference."""
        self.assertEqual(self.client.get("/", headers={"Host": "untrusted.example"}).status_code, 400)
        self.assertEqual(self.client.post("/api/extract", data={"file": "test"}).status_code, 415)
        self.assertEqual(self.client.post("/api/model").status_code, 415)
        self.assertEqual(self.preload("other").status_code, 400)
        self.assertEqual(self.upload(b"text", "../txt").status_code, 415)
        self.assertEqual(self.upload(b"text", device="other").status_code, 400)
        self.assertEqual(self.upload(b"").status_code, 422)
        self.assertEqual(self.upload(b"broken", "pdf").status_code, 422)
        self.app.config["MAX_CONTENT_LENGTH"] = 4
        self.assertEqual(self.upload(b"oversized").status_code, 413)
        self.infer.assert_not_called()

    def test_unavailable_device(self) -> None:
        """Reject unsupported GPU offload while retaining a usable CPU option."""
        self.gpu.return_value = False
        self.client = create_app(CHECKPOINTS["q8"], self.directory, "gpu").test_client()
        page = self.client.get("/").data
        self.assertIn(b"GPU offload is unavailable", page)
        self.assertIn(b'value="cpu" checked', page)
        self.assertNotIn(b'value="gpu" checked', page)
        self.assertEqual(self.upload(b"Robin Sample", device="gpu").status_code, 400)
        self.assertEqual(self.preload().status_code, 400)
        self.infer.assert_not_called()
        self.assertEqual(self.upload(b"Robin Sample").status_code, 200)

    def test_private_failure(self) -> None:
        """Sanitize native errors and release the lock for the next request."""
        self.infer.side_effect = RuntimeError("private CV contents")
        response = self.upload(b"Robin Sample")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private CV contents", response.data)
        self.clear.assert_called_once()
        self.prefix.restore.assert_called_once()
        self.infer.side_effect = None
        self.assertEqual(self.upload(b"Robin Sample").status_code, 200)

    def test_busy_single_model(self) -> None:
        """Refuse a concurrent model load when extraction is already running."""
        def overlap(*args: object) -> dict[str, str]:
            """Send a second request before resolving the active inference call."""
            self.assertEqual(self.upload(b"Another CV").status_code, 409)
            self.assertEqual(self.preload().status_code, 409)
            self.assertEqual(self.client.delete("/api/model", headers={"X-CV-Device": "cpu"}).status_code, 409)
            return {"full_name": "Robin Sample"}

        self.infer.side_effect = overlap
        self.assertEqual(self.upload(b"Robin Sample").status_code, 200)
        self.infer.assert_called_once()
