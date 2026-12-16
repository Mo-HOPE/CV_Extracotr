"""Retain one verified runtime across serialized local website requests."""

from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from cv_extractor.gpu.backend import Device

from .checkpoints import Checkpoint
from .prefix import PromptPrefix
from .runtime import clear_context, load_model, parse_resume

if TYPE_CHECKING:
    from llama_cpp import Llama

_CACHE_ERRORS = (ImportError, ValueError, RuntimeError, MemoryError)


class ModelSession:
    """Own a single model and a lock for serializing loading, extraction and release."""

    def __init__(self, checkpoint: Checkpoint, directory: Path) -> None:
        """Remember the checkpoint location without opening the model."""
        self.checkpoint = checkpoint
        self.directory = directory
        self.lock = Lock()
        self.device: Device | None = None
        self._model: Llama | None = None
        self._prefix: PromptPrefix | None = None
        self._stack = ExitStack()

    def unload(self) -> None:
        """Release the current runtime under the caller's lock, including during shutdown."""
        self.device = None
        self._prefix = None
        self._model = None
        self._stack.close()

    @property
    def cached_tokens(self) -> int:
        """Report the size of the prepared instruction prefix for the current device."""
        return len(self._prefix.tokens) if self._prefix is not None else 0

    def load(self, device: Device) -> "Llama":
        """Reuse a ready model or release it before allocating on a different device."""
        if self._model is None or self.device != device:
            self.unload()
            with ExitStack() as pending:
                model = pending.enter_context(load_model(self.checkpoint, self.directory, device))
                try:
                    self._prefix = PromptPrefix.prepare(model)
                except _CACHE_ERRORS:
                    # Incompatible templates or runtimes can still use uncached inference.
                    clear_context(model)
                self._stack = pending.pop_all()
            self._model = model
            self.device = device
        return self._model

    def _reset_context(self, model: "Llama") -> None:
        """Erase all candidate state, falling back to an empty context on cache failure."""
        clear_context(model)
        if self._prefix is not None:
            try:
                self._prefix.restore(model)
            except _CACHE_ERRORS:
                self._prefix = None
                clear_context(model)

    def predict(self, text: str, device: Device) -> dict[str, Any]:
        """Parse one CV and discard its context even when generation fails."""
        model = self.load(device)
        try:
            return parse_resume(model, text)
        finally:
            try:
                self._reset_context(model)
            except Exception:
                self.unload()
                raise
