"""Check CLI behavior with synthetic CV files and simulated inference."""

import io
import json
import sys
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from cv_extractor.cli import main
from cv_extractor.model.checkpoints import CHECKPOINTS
from cv_extractor.model.evaluation import CASES, check_fields
from cv_extractor.model.runtime import TruncatedOutput
from cv_extractor.schemas import ExtractionResult, export_schema
from tests.documents import make_docx, make_pdf


class CommandTests(unittest.TestCase):
    """Exercise the console interface without network access or model weights."""

    def setUp(self) -> None:
        """Capture command streams and prevent network requests in each check."""
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.fetch = self.enterContext(patch("cv_extractor.model.checkpoints.urlopen"))
        self.directory = self.enterContext(TemporaryDirectory())

    def test_download_defaults_to_q8(self) -> None:
        """Select the primary Q8 checkpoint when no quantization is specified."""
        with patch("cv_extractor.cli.download") as download:
            self.assertEqual(main(["download", "--model-dir", self.directory]), 0)
            download.assert_called_once_with(CHECKPOINTS["q8"], Path(self.directory))

    def test_download_allows_q4(self) -> None:
        """Keep the smaller Q4 checkpoint available by explicit selection."""
        with patch("cv_extractor.cli.download") as download:
            self.assertEqual(main(["download", "--model-dir", self.directory, "--quant", "q4"]), 0)
            download.assert_called_once_with(CHECKPOINTS["q4"], Path(self.directory))

    def test_missing_weights_stay_offline(self) -> None:
        """Show a corrective message instead of initiating a download."""
        self.assertEqual(main(["evaluate", "--model-dir", self.directory]), 1)
        self.assertIn("download", self.err.getvalue())
        self.fetch.assert_not_called()

    def test_parse_utf8_file(self) -> None:
        """Read UTF-8 input and keep the raw CV out of diagnostic output."""
        path = Path(self.directory) / "input.cv.txt"
        path.write_text("نور مثال", encoding="utf-8-sig")
        with (
            patch("cv_extractor.services.extraction.load_model", return_value=nullcontext("runtime")) as load,
            patch("cv_extractor.services.extraction.parse_resume", return_value={"full_name": "نور مثال"}) as parse,
        ):
            self.assertEqual(main(["run", str(path), "--device", "gpu"]), 0)
            load.assert_called_once_with(CHECKPOINTS["q8"], Path("models"), "gpu")
            parse.assert_called_once_with("runtime", "نور مثال")
        result = ExtractionResult.model_validate_json(self.out.getvalue())
        self.assertEqual(result.extracted_data.personal_info.full_name, "نور مثال")
        self.assertEqual(result.document_analysis.file_size_bytes, path.stat().st_size)
        self.assertEqual(result.document_analysis.word_count, 2)
        self.assertEqual(result.metadata.device, "gpu")
        self.assertEqual(result.metadata.quantization, "Q8_0")
        self.assertIsNotNone(result.metadata.processing_time_ms)
        self.assertNotIn("evidence", json.loads(self.out.getvalue()))
        self.assertEqual(self.err.getvalue(), "")
        self.fetch.assert_not_called()

    def test_mixed_pdf(self) -> None:
        """Parse readable pages and flag the missing page in a partial response."""
        path = Path(self.directory) / "mixed.pdf"
        make_pdf(path, pages=("scan", "plain"))
        with (
            patch("cv_extractor.services.extraction.load_model", return_value=nullcontext("runtime")) as load,
            patch("cv_extractor.services.extraction.parse_resume", return_value={"full_name": "Robin Sample"}) as parse,
        ):
            self.assertEqual(main(["run", str(path), "--device", "gpu"]), 0)
            load.assert_called_once_with(CHECKPOINTS["q8"], Path("models"), "gpu")
            parse.assert_called_once_with("runtime", "Robin Sample\nSkills: Python, SQL")
        result = ExtractionResult.model_validate_json(self.out.getvalue())
        self.assertEqual(result.metadata.status, "partial")
        self.assertEqual(result.metadata.warnings[0].message, "Page 1 requires OCR.")
        self.assertEqual(result.document_analysis.page_count, 2)
        self.assertFalse(result.document_analysis.is_scanned)
        self.assertFalse(result.document_analysis.ocr_used)

    def test_image_only_pdf(self) -> None:
        """Return a structured OCR warning and skip model loading for scanned CVs."""
        path = Path(self.directory) / "scan.pdf"
        make_pdf(path, pages=("scan",))
        with patch("cv_extractor.services.extraction.load_model") as load:
            self.assertEqual(main(["run", str(path)]), 1)
            load.assert_not_called()
        result = ExtractionResult.model_validate_json(self.out.getvalue())
        self.assertEqual(result.metadata.status, "failed")
        self.assertEqual(result.metadata.warnings[0].code, "OCR_REQUIRED")
        self.assertTrue(result.document_analysis.is_scanned)
        self.assertIsNone(result.metadata.device)

    def test_raw_scan_warning(self) -> None:
        """Keep reader diagnostics separate from raw JSON output."""
        path = Path(self.directory) / "scan.pdf"
        make_pdf(path, pages=("scan",))
        with patch("cv_extractor.services.extraction.load_model") as load:
            self.assertEqual(main(["run", str(path), "--raw"]), 1)
            load.assert_not_called()
        self.assertIn("OCR_REQUIRED", self.err.getvalue())
        self.assertEqual(self.out.getvalue(), "")

    def test_invalid_input(self) -> None:
        """Reject a damaged file before inference without echoing any contents."""
        path = Path(self.directory) / "broken.docx"
        path.write_bytes(b"Private details")
        with patch("cv_extractor.services.extraction.load_model") as load:
            self.assertEqual(main(["run", str(path)]), 1)
            load.assert_not_called()
        self.assertIn("DOCX", self.err.getvalue())
        self.assertNotIn("Private details", self.err.getvalue())

    def test_word_input(self) -> None:
        """Send native Word text and link targets to the model with DOCX metadata."""
        path = Path(self.directory) / "sample.docx"
        make_docx(path)
        with (
            patch("cv_extractor.services.extraction.load_model", return_value=nullcontext("runtime")),
            patch("cv_extractor.services.extraction.parse_resume", return_value={"full_name": "Robin Sample"}) as parse,
        ):
            self.assertEqual(main(["run", str(path), "--include-evidence"]), 0)
        result = ExtractionResult.model_validate_json(self.out.getvalue())
        self.assertEqual(result.document_analysis.file_type, "docx")
        self.assertIsNone(result.document_analysis.page_count)
        self.assertIn("GitHub (https://github.com/sample)", parse.call_args.args[1])
        self.assertIn("Example Labs\nData Engineer", parse.call_args.args[1])
        self.assertIsNotNone(result.evidence)

    def test_raw_mode(self) -> None:
        """Preserve access to the raw model object for debugging and evaluation."""
        path = Path(self.directory) / "sample.cv.txt"
        path.write_text("Robin Sample", encoding="utf-8")
        raw = {"full_name": "Robin Sample"}
        with (
            patch("cv_extractor.services.extraction.load_model", return_value=nullcontext("model")),
            patch("cv_extractor.services.extraction.parse_resume", return_value=raw),
        ):
            self.assertEqual(main(["run", str(path), "--raw"]), 0)
        self.assertEqual(json.loads(self.out.getvalue()), raw)

    def test_incomplete_result(self) -> None:
        """Report truncation as a failed response and a failing process exit code."""
        path = Path(self.directory) / "sample.cv.txt"
        path.write_text("Robin Sample", encoding="utf-8")
        with (
            patch("cv_extractor.services.extraction.load_model", return_value=nullcontext("model")),
            patch("cv_extractor.services.extraction.parse_resume", side_effect=TruncatedOutput("Length limit.")),
        ):
            self.assertEqual(main(["run", str(path)]), 1)
        result = ExtractionResult.model_validate_json(self.out.getvalue())
        self.assertEqual(result.metadata.status, "failed")
        self.assertEqual(result.metadata.warnings[0].code, "MODEL_OUTPUT_TRUNCATED")
        self.assertNotIn("Robin Sample", self.out.getvalue() + self.err.getvalue())

    def test_schema_export(self) -> None:
        """Export identical machine-readable schemas to stdout or a file without inference."""
        path = Path(self.directory) / "result.schema.json"
        with patch("cv_extractor.cli.load_model") as load:
            self.assertEqual(main(["schema", "--output", str(path)]), 0)
            self.assertEqual(main(["schema"]), 0)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), export_schema())
        self.assertEqual(json.loads(self.out.getvalue()), export_schema())
        load.assert_not_called()
        self.fetch.assert_not_called()

    def test_evaluation_includes_failures(self) -> None:
        """Count invalid model output without discarding later language cases."""
        backend = Mock()
        backend.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "length", "message": {"content": ""}}]
        }
        monitor = Mock()
        monitor.Process.return_value.memory_info.return_value.rss = 128 * 1024 ** 2
        with (
            patch.dict(sys.modules, {"psutil": monitor}),
            patch("cv_extractor.cli.load_model", return_value=nullcontext(backend)),
        ):
            self.assertEqual(main(["evaluate"]), 0)
        report = json.loads(self.out.getvalue())
        self.assertEqual(report["checkpoint"], CHECKPOINTS["q8"].filename)
        self.assertEqual(report["device_requested"], "cpu")
        self.assertEqual([case["language"] for case in report["cases"]], ["en", "ar", "mixed"])
        for case in report["cases"]:
            self.assertFalse(case["complete_json_object"])
            self.assertFalse(any(case["checks"].values()))
            self.assertEqual(case["rss_mib"], 128)

    def test_swapped_employers_fail(self) -> None:
        """Accept reordered jobs but detect incorrect title associations."""
        case = CASES[0]
        jobs = [{"company": company, "title": title} for company, title in reversed(case.jobs)]
        self.assertTrue(check_fields(case, {"experience": jobs})["job_pairs"])
        jobs[0]["title"], jobs[1]["title"] = jobs[1]["title"], jobs[0]["title"]
        self.assertFalse(check_fields(case, {"experience": jobs})["job_pairs"])
