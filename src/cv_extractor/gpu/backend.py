"""Map explicit CPU and GPU requests to llama.cpp offload settings."""

from typing import Literal

Device = Literal["cpu", "gpu"]


def gpu_available() -> bool:
    """Return whether the installed llama.cpp runtime supports GPU offload."""
    from llama_cpp import llama_supports_gpu_offload

    return llama_supports_gpu_offload()


def offload_settings(device: Device) -> dict[str, int | bool]:
    """Return layer and operation settings, rejecting unavailable GPU requests."""
    if device not in ("cpu", "gpu"):
        raise ValueError("Device must be cpu or gpu.")
    enabled = device == "gpu"
    if enabled and not gpu_available():
        raise RuntimeError(
            "GPU offload unavailable. Check the driver and GPU build of "
            "llama-cpp-python or use --device cpu."
        )
    return {"n_gpu_layers": -1 if enabled else 0, "offload_kqv": enabled, "op_offload": enabled}
