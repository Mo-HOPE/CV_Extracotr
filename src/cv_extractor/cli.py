"""Command-line access to explicit downloads, local inference and evaluation."""

import argparse
import json
import sys
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from cv_extractor.gpu.backend import gpu_available
from cv_extractor.model.checkpoints import CHECKPOINTS, MODEL_NAME, download
from cv_extractor.model.evaluation import evaluate
from cv_extractor.model.mapper import map_qwen_output
from cv_extractor.model.runtime import InvalidOutput, TruncatedOutput, load_model, parse_resume
from cv_extractor.schemas import (
    DocumentAnalysis, ExtractionMetadata, ExtractionResult, ExtractionWarning, export_schema,
)


def _print_json(value: object) -> None:
    """Preserve Unicode data even when output is redirected to a legacy Windows encoding."""
    escape = sys.stdout.encoding not in (None, "utf-8", "utf8")
    print(json.dumps(value, indent=2, ensure_ascii=escape))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI with shared checkpoint options and explicit device selection."""
    parser = argparse.ArgumentParser(prog="cv-extractor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="Check installed GPU offload support without weights.")
    schema = commands.add_parser("schema", help="Export the public result JSON Schema.")
    schema.add_argument("--output", type=Path, help="Write UTF-8 JSON to this file instead of stdout.")
    for command, help_text in (
        ("download", "Fetch and verify a checkpoint from Hugging Face."),
        ("run", "Parse a UTF-8 text file and print a versioned extraction result."),
        ("evaluate", "Measure synthetic English, Arabic and mixed-language cases."),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--quant", choices=CHECKPOINTS, default="q8", help="Default: %(default)s")
        sub.add_argument("--model-dir", type=Path, default=Path("models"), help="Default: ./models")
        if command != "download":
            sub.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="Default: cpu")
        if command == "run":
            sub.add_argument("file", type=Path, help="Local UTF-8 plain text CV")
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument("--raw", action="store_true", help="Print the original Qwen JSON.")
            mode.add_argument(
                "--include-evidence", action="store_true", help="Include per-field source metadata."
            )
    return parser


def run_file(args: argparse.Namespace) -> int:
    """Parse a local text file, returning a nonzero status if extraction fails."""
    started = perf_counter()
    checkpoint = CHECKPOINTS[args.quant]
    text = args.file.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError("CV text is empty.")
    document = DocumentAnalysis(
        file_type="txt", file_size_bytes=args.file.stat().st_size, word_count=len(text.split()),
        is_scanned=False, ocr_used=False,
    )
    try:
        with load_model(checkpoint, args.model_dir, args.device) as model:
            raw = parse_resume(model, text)
    except InvalidOutput as exc:
        if args.raw:
            raise
        result = ExtractionResult(
            document_analysis=document,
            metadata=ExtractionMetadata(
                status="failed",
                model=MODEL_NAME,
                warnings=[ExtractionWarning(
                    code="MODEL_OUTPUT_TRUNCATED" if isinstance(exc, TruncatedOutput)
                    else "INVALID_MODEL_OUTPUT",
                    message=str(exc),
                )],
            ),
        )
    else:
        if args.raw:
            _print_json(raw)
            return 0
        result = map_qwen_output(
            raw, include_evidence=args.include_evidence, document=document, source_text=text
        )
    result.metadata.quantization = checkpoint.quantization
    result.metadata.device = args.device
    result.metadata.processing_time_ms = round((perf_counter() - started) * 1000)
    _print_json(result.model_dump(mode="json"))
    return int(result.metadata.status == "failed")


def execute(args: argparse.Namespace) -> int:
    """Execute a parsed request and return its shell exit status."""
    if args.command == "schema":
        schema = json.dumps(export_schema(), indent=2)
        if args.output:
            args.output.write_text(schema + "\n", encoding="utf-8")
        else:
            print(schema)
        return 0
    if args.command == "devices":
        print(json.dumps({"cpu": True, "gpu_offload": gpu_available()}))
        return 0
    if args.command == "run":
        return run_file(args)
    checkpoint = CHECKPOINTS[args.quant]
    if args.command == "download":
        print(f"Checking {checkpoint.filename} ({checkpoint.size / 1e6:.1f} MB)...", file=sys.stderr)
        print(f"Verified {download(checkpoint, args.model_dir)}")
        return 0

    started = perf_counter()
    with load_model(checkpoint, args.model_dir, args.device) as model:
        result = {
            "checkpoint": checkpoint.filename,
            "device_requested": args.device,
            "startup_seconds": round(perf_counter() - started, 3),
            "cases": evaluate(model),
        }
    _print_json(result)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the supplied arguments or process arguments and return a shell exit status."""
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except ImportError:
        print(
            'Install the inference dependencies with python -m pip install -e ".[inference]" '
            'from the repository root.',
            file=sys.stderr,
        )
        return 1
    except (OSError, HTTPException, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
