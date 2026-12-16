"""Retain one verified runtime across serialized local website requests."""

from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from cv_extractor.gpu.backend import Device

from .checkpoints import Checkpoint
from .runtime import clear_context, load_model, parse_resume

if TYPE_CHECKING:
    from llama_cpp import Llama


class ModelSession:
    """Own a single model and a lock for serializing loading, extraction and release."""

    def __init__(self, checkpoint: Checkpoint, directory: Path) -> None:
        """Remember the checkpoint location without opening the model."""
        self.checkpoint = checkpoint
        self.directory = directory
        self.lock = Lock()
        self.device: Device | None = None
        self._model: Llama | None = None
        self._stack = ExitStack()

    def unload(self) -> None:
        """Release the current runtime under the caller's lock, including during shutdown."""
        self.device = None
        self._model = None
        self._stack.close()

    def load(self, device: Device) -> "Llama":
        """Reuse a ready model or release it before allocating on a different device."""
        if self._model is None or self.device != device:
            self.unload()
            self._model = self._stack.enter_context(load_model(self.checkpoint, self.directory, device))
            self.device = device
        return self._model

    def predict(self, text: str, device: Device) -> dict[str, Any]:
        """Parse one CV and discard its context even when generation fails."""
        model = self.load(device)
        try:
            return parse_resume(model, text)
        finally:
            try:
                clear_context(model)
            except Exception:
                self.unload()
                raise
