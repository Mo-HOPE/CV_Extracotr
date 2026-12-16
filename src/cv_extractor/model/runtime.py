"""Run the resume fine-tune locally with its embedded GGUF chat template."""

import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cv_extractor.gpu.backend import Device, offload_settings
from cv_extractor.model.checkpoints import Checkpoint

if TYPE_CHECKING:
    from llama_cpp import Llama


class InvalidOutput(ValueError):
    """Indicate incomplete or invalid model JSON without exposing the CV text."""


class TruncatedOutput(InvalidOutput):
    """Indicate that the generation limit interrupted the response."""


@contextmanager
def load_model(checkpoint: Checkpoint, directory: Path, device: Device) -> Iterator["Llama"]:
    """Open verified weights on the requested device and release them on exit."""
    path = directory / checkpoint.filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the download command with the same --quant and --model-dir."
        )
    checkpoint.verify(path)
    from llama_cpp import Llama

    settings = offload_settings(device)
    runtime = Llama(
        model_path=str(path),
        n_ctx=8192,
        chat_format="chat_template.default",
        verbose=False,
        **settings,
    )
    with closing(runtime) as model:
        if not model.metadata.get("tokenizer.chat_template"):
            raise RuntimeError("The resume parser requires its embedded chat template.")
        yield model


def clear_context(model: "Llama") -> None:
    """Discard prior input tokens and native attention memory while retaining weights."""
    from llama_cpp import llama_get_memory, llama_memory_clear

    model.reset()
    model.input_ids.fill(0)
    # The high-level reset only resets token counters for this transformer.
    memory = llama_get_memory(model.ctx)
    if memory is not None:
        llama_memory_clear(memory, True)


def parse_resume(model: "Llama", text: str) -> dict[str, Any]:
    """Convert nonempty CV text to the model's raw JSON object without logging it."""
    if not text.strip():
        raise ValueError("CV text is empty.")
    response = model.create_chat_completion(
        messages=[{"role": "user", "content": text}],
        temperature=0.0,
        repeat_penalty=1.0,
        max_tokens=3072,
        response_format={"type": "json_object"},
    )
    choice = response["choices"][0]
    if choice["finish_reason"] == "length":
        raise TruncatedOutput("The model reached its response length limit.")
    if choice["finish_reason"] != "stop":
        raise InvalidOutput("Incomplete model response. Check the input and context length.")
    try:
        record = json.loads(choice["message"]["content"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise InvalidOutput("The model returned invalid JSON.") from exc
    if not isinstance(record, dict):
        raise InvalidOutput("Expected a JSON object from the model.")
    return record
