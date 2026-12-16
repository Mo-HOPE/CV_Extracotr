"""Run a parsed document through local inference and the public result mapper."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from cv_extractor.documents import CVDocument
from cv_extractor.gpu.backend import Device
from cv_extractor.model.checkpoints import MODEL_NAME, Checkpoint
from cv_extractor.model.mapper import map_qwen_output
from cv_extractor.model.runtime import InvalidOutput, TruncatedOutput, load_model, parse_resume
from cv_extractor.schemas import ExtractionMetadata, ExtractionResult, ExtractionWarning


def infer(text: str, checkpoint: Checkpoint, model_dir: Path, device: Device) -> dict[str, Any]:
    """Run the verified checkpoint on one CV and release its context after inference."""
    with load_model(checkpoint, model_dir, device) as model:
        return parse_resume(model, text)


def extract(
    document: CVDocument, checkpoint: Checkpoint, device: Device,
    *, predict: Callable[[str], dict[str, Any]], started: float, include_evidence: bool = False,
) -> ExtractionResult:
    """Return mapped fields and reader warnings, measuring elapsed time from input reading."""
    text = document.text
    warnings = document.warnings
    if not text:
        return ExtractionResult(
            document_analysis=document.analysis,
            metadata=ExtractionMetadata(
                status="failed", warnings=warnings,
                processing_time_ms=round((perf_counter() - started) * 1000),
            ),
        )
    try:
        raw = predict(text)
    except InvalidOutput as exc:
        result = ExtractionResult(
            document_analysis=document.analysis,
            metadata=ExtractionMetadata(
                status="failed", model=MODEL_NAME,
                warnings=[ExtractionWarning(
                    code="MODEL_OUTPUT_TRUNCATED" if isinstance(exc, TruncatedOutput)
                    else "INVALID_MODEL_OUTPUT",
                    message=str(exc),
                )],
            ),
        )
    else:
        result = map_qwen_output(
            raw, include_evidence=include_evidence, document=document.analysis, source_text=text
        )
    if warnings:
        result.metadata.warnings[:0] = warnings
        if result.metadata.status == "success":
            result.metadata.status = "partial"
    result.metadata.quantization = checkpoint.quantization
    result.metadata.device = device
    result.metadata.processing_time_ms = round((perf_counter() - started) * 1000)
    return result
