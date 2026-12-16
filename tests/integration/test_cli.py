"""Check CLI behavior with temporary text inputs and simulated inference."""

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


class CommandTests(unittest.TestCase):
    """Exercise the console interface with no network or native dependencies."""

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
            patch("cv_extractor.cli.load_model", return_value=nullcontext("runtime")) as load,
            patch("cv_extractor.cli.parse_resume", return_value={"full_name": "نور مثال"}) as parse,
        ):
            self.assertEqual(main(["run", str(path), "--device", "gpu"]), 0)
            load.assert_called_once_with(CHECKPOINTS["q8"], Path("models"), "gpu")
            parse.assert_called_once_with("runtime", "نور مثال")
        self.assertEqual(json.loads(self.out.getvalue()), {"full_name": "نور مثال"})
        self.assertEqual(self.err.getvalue(), "")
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
