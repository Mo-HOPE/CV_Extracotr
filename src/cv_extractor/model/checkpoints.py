"""Download and verify pinned GGUF files without importing the inference runtime."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REPOSITORY = "thrinath25/qwen2.5-0.5b-resume-parser"
MODEL_NAME = REPOSITORY.rsplit("/", 1)[-1]
REVISION = "636904639e46ebe861248e6320278be700932615"


@dataclass(frozen=True)
class Checkpoint:
    """Describe one GGUF file by its exact filename, byte count and SHA-256 digest."""

    filename: str
    size: int
    sha256: str

    @property
    def quantization(self) -> str:
        """Return the GGUF quantization identifier from the pinned filename."""
        return self.filename.rsplit(".", 2)[-2]

    def verify(self, path: Path) -> None:
        """Raise ValueError if the local file differs from the published weights."""
        if path.stat().st_size == self.size:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == self.sha256:
                    return
        raise ValueError(f"Integrity check failed for {self.filename}.")


CHECKPOINTS = {
    "q4": Checkpoint(
        "Qwen2.5-0.5B-Instruct.Q4_K_M.gguf",
        397_811_808,
        "5508addf7aaa51bd98b0555e2980622cb25e56278168050998cedf7e28e41817",
    ),
    "q8": Checkpoint(
        "Qwen2.5-0.5B-Instruct.Q8_0.gguf",
        531_072_096,
        "a4bcf36b515e5f2accd847bb77e4d237febc159b5c5447a2e64fc5b5e499d2b2",
    ),
}


def download(checkpoint: Checkpoint, directory: Path) -> Path:
    """Return a verified local file, replacing corrupt copies only after a full download."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / checkpoint.filename
    if target.exists():
        try:
            checkpoint.verify(target)
        except ValueError:
            pass
        else:
            return target

    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{checkpoint.filename}"
    with NamedTemporaryFile(dir=directory, suffix=".gguf.part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                if output.tell() + len(block) > checkpoint.size:
                    raise ValueError("Download exceeds the published file size.")
                output.write(block)
        checkpoint.verify(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
