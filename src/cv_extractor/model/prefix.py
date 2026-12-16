"""Prepare a reusable, in-memory KV snapshot of the checkpoint's static chat prefix."""

from ctypes import Array, c_uint8
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llama_cpp import Llama


def _special_token(model: "Llama", token: int) -> str:
    """Resolve a special token as text for the GGUF template renderer."""
    return model.detokenize([token], special=True).decode("utf-8") if token >= 0 else ""


def prefix_tokens(model: "Llama") -> tuple[int, ...]:
    """Render the embedded prompt with a synthetic marker and stop before user content."""
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter

    formatter = Jinja2ChatFormatter(
        template=model.metadata["tokenizer.chat_template"],
        bos_token=_special_token(model, model.token_bos()),
        eos_token=_special_token(model, model.token_eos()),
        stop_token_ids=[model.token_eos()],
    )
    marker = "CV_EXTRACTOR_CONTENT_BOUNDARY"
    rendered = formatter(messages=[{"role": "user", "content": marker}])
    if rendered.prompt.count(marker) != 1:
        raise ValueError("The chat template has no unique CV boundary.")
    prefix = rendered.prompt.partition(marker)[0]
    tokens = model.tokenize(prefix.encode("utf-8"), add_bos=not rendered.added_special, special=True)
    if not tokens or len(tokens) >= model.n_ctx():
        raise ValueError("The chat prefix does not fit the model context.")
    return tuple(tokens)


@dataclass(frozen=True)
class PromptPrefix:
    """Store only static token IDs and the native sequence state from a fresh runtime."""

    tokens: tuple[int, ...]
    state: Array[c_uint8]

    @classmethod
    def prepare(cls, model: "Llama") -> "PromptPrefix":
        """Evaluate the template once before any CV and capture sequence zero in RAM."""
        from llama_cpp import llama_state_seq_get_data, llama_state_seq_get_size

        if model.n_tokens:
            raise ValueError("Prefix preparation requires an empty context.")
        tokens = prefix_tokens(model)
        model.eval(tokens)
        size = llama_state_seq_get_size(model.ctx, 0)
        if size <= 0:
            raise RuntimeError("No sequence state is available.")
        state = (c_uint8 * size)()
        if llama_state_seq_get_data(model.ctx, state, size, 0) != size:
            raise RuntimeError("Incomplete prefix snapshot.")
        return cls(tokens, state)

    def restore(self, model: "Llama") -> None:
        """Restore the static sequence and matching token history after full context cleanup."""
        from llama_cpp import llama_state_seq_set_data

        if model.n_tokens:
            raise ValueError("Clear the candidate context before restoring the prefix.")
        size = len(self.state)
        if llama_state_seq_set_data(model.ctx, self.state, size, 0) != size:
            raise RuntimeError("Incomplete prefix restoration.")
        model.input_ids[:len(self.tokens)] = self.tokens
        model.n_tokens = len(self.tokens)
