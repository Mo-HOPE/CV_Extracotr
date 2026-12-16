"""Check fixed-prefix preparation and restoration without installing an inference backend."""

import sys
import unittest
from unittest.mock import Mock, patch

from cv_extractor.model.prefix import PromptPrefix


class PromptPrefixTests(unittest.TestCase):
    """Exercise token boundaries and native sequence state through a small runtime double."""

    def setUp(self) -> None:
        """Set up a chat template with fixed prefix, placeholder and generation suffix."""
        self.native = Mock()
        self.native.llama_state_seq_get_size.return_value = 4
        self.native.llama_state_seq_get_data.return_value = 4
        self.native.llama_state_seq_set_data.return_value = 4
        self.chat = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "llama_cpp": self.native, "llama_cpp.llama_chat_format": self.chat,
        }))
        self.formatter = self.chat.Jinja2ChatFormatter.return_value
        self.formatter.return_value = Mock(
            prompt="instructions\nCV_EXTRACTOR_CONTENT_BOUNDARY\nassistant", added_special=True
        )
        self.model = Mock(n_tokens=0, metadata={"tokenizer.chat_template": "test"})
        self.model.token_bos.return_value = -1
        self.model.token_eos.return_value = 2
        self.model.detokenize.return_value = b"EOS"
        self.model.n_ctx.return_value = 32
        self.model.tokenize.return_value = [4, 8, 12]
        self.model.input_ids = [0] * 32

    def test_static_snapshot(self) -> None:
        """Capture only instructions and restore both native and Python token state."""
        snapshot = PromptPrefix.prepare(self.model)
        self.model.tokenize.assert_called_once_with(b"instructions\n", add_bos=False, special=True)
        self.model.eval.assert_called_once_with((4, 8, 12))
        self.native.llama_state_seq_get_data.assert_called_once_with(
            self.model.ctx, snapshot.state, 4, 0
        )
        snapshot.restore(self.model)
        self.native.llama_state_seq_set_data.assert_called_once_with(
            self.model.ctx, snapshot.state, 4, 0
        )
        self.assertEqual(self.model.n_tokens, 3)
        self.assertEqual(self.model.input_ids, [4, 8, 12] + [0] * 29)

    def test_no_snapshot_of_existing_context(self) -> None:
        """Prevent a previously evaluated CV from entering the shared snapshot."""
        self.model.n_tokens = 17
        with self.assertRaises(ValueError):
            PromptPrefix.prepare(self.model)
        self.model.eval.assert_not_called()
        self.native.llama_state_seq_get_data.assert_not_called()

    def test_ambiguous_boundary(self) -> None:
        """Skip templates that omit or duplicate the user content insertion point."""
        for count in (0, 2):
            self.formatter.return_value.prompt = "CV_EXTRACTOR_CONTENT_BOUNDARY" * count
            with self.assertRaises(ValueError):
                PromptPrefix.prepare(self.model)
        self.model.eval.assert_not_called()

    def test_partial_state(self) -> None:
        """Reject truncated native state and keep incomplete restores out of token history."""
        self.native.llama_state_seq_get_data.return_value = 2
        with self.assertRaises(RuntimeError):
            PromptPrefix.prepare(self.model)
        self.native.llama_state_seq_get_data.return_value = 4
        snapshot = PromptPrefix.prepare(self.model)
        self.native.llama_state_seq_set_data.return_value = 0
        with self.assertRaises(RuntimeError):
            snapshot.restore(self.model)
        self.assertEqual(self.model.n_tokens, 0)
        self.assertFalse(any(self.model.input_ids))
