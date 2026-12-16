"""Exercise inference settings and JSON handling through an offline runtime double."""

import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from cv_extractor.model.checkpoints import Checkpoint
from cv_extractor.model.runtime import InvalidOutput, load_model, parse_resume


class RuntimeTests(unittest.TestCase):
    """Check device selection, cleanup and output handling without native libraries."""

    def setUp(self) -> None:
        """Provide a tiny verified file and a substitute for the llama.cpp module."""
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.checkpoint = Checkpoint("test.gguf", 4, hashlib.sha256(b"test").hexdigest())
        (self.directory / self.checkpoint.filename).write_bytes(b"test")
        self.backend = Mock()
        self.enterContext(patch.dict(sys.modules, {"llama_cpp": self.backend}))
        self.model = self.backend.Llama.return_value
        self.model.metadata = {"tokenizer.chat_template": "synthetic"}

    def test_cpu_is_explicit(self) -> None:
        """Disable all offload options on CPU without requesting GPU discovery."""
        with load_model(self.checkpoint, self.directory, "cpu"):
            settings = self.backend.Llama.call_args.kwargs
            self.assertEqual(settings["n_gpu_layers"], 0)
            self.assertFalse(settings["offload_kqv"])
            self.assertFalse(settings["op_offload"])
            self.assertEqual(settings["chat_format"], "chat_template.default")
        self.backend.llama_supports_gpu_offload.assert_not_called()
        self.model.close.assert_called_once()

    def test_gpu_requests_all_layers(self) -> None:
        """Enable layer and operation offload when the backend exposes a GPU."""
        self.backend.llama_supports_gpu_offload.return_value = True
        with load_model(self.checkpoint, self.directory, "gpu"):
            settings = self.backend.Llama.call_args.kwargs
            self.assertEqual(settings["n_gpu_layers"], -1)
            self.assertTrue(settings["op_offload"])
            self.assertTrue(settings["offload_kqv"])

    def test_unavailable_gpu_does_not_run_on_cpu(self) -> None:
        """Reject GPU mode on a CPU-only installation before model construction."""
        self.backend.llama_supports_gpu_offload.return_value = False
        with self.assertRaisesRegex(RuntimeError, "GPU offload unavailable"):
            with load_model(self.checkpoint, self.directory, "gpu"):
                self.fail("Unexpected CPU fallback")
        self.backend.Llama.assert_not_called()

    def test_missing_template_closes_model(self) -> None:
        """Release native resources if the embedded template is absent."""
        self.model.metadata = {}
        with self.assertRaisesRegex(RuntimeError, "chat template"):
            with load_model(self.checkpoint, self.directory, "cpu"):
                self.fail("Missing template was accepted")
        self.model.close.assert_called_once()

    def test_corrupt_file_is_not_loaded(self) -> None:
        """Refuse altered bytes before passing a local model to the native library."""
        (self.directory / self.checkpoint.filename).write_bytes(b"fake")
        with self.assertRaisesRegex(ValueError, "Integrity"):
            with load_model(self.checkpoint, self.directory, "cpu"):
                self.fail("Corrupt file was accepted")
        self.backend.Llama.assert_not_called()

    def test_user_message_and_json_output(self) -> None:
        """Send only the CV as user text and return the resulting JSON object."""
        self.model.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"full_name":"نور"}'}}]
        }
        self.assertEqual(parse_resume(self.model, "نور"), {"full_name": "نور"})
        options = self.model.create_chat_completion.call_args.kwargs
        self.assertEqual(options["messages"], [{"role": "user", "content": "نور"}])
        self.assertEqual(options["response_format"], {"type": "json_object"})

    def test_invalid_or_incomplete_output(self) -> None:
        """Reject truncated responses and values other than JSON objects."""
        for reason, content in (("length", "{}"), ("stop", "invalid"), ("stop", "[]")):
            with self.subTest(content=content):
                self.model.create_chat_completion.return_value = {
                    "choices": [{"finish_reason": reason, "message": {"content": content}}]
                }
                with self.assertRaises(InvalidOutput):
                    parse_resume(self.model, "Sample")
