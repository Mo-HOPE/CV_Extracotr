"""Command-line access to explicit downloads, local inference and evaluation."""

import argparse
import json
import sys
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from cv_extractor.documents import read_document
from cv_extractor.gpu.backend import gpu_available
from cv_extractor.model.checkpoints import CHECKPOINTS, download
from cv_extractor.model.evaluation import evaluate
from cv_extractor.model.runtime import load_model
from cv_extractor.schemas import export_schema
from cv_extractor.services.extraction import extract, infer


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
        ("web", "Start the local CV extraction website."),
        ("run", "Parse a PDF, DOCX or TXT CV and print a versioned extraction result."),
        ("evaluate", "Measure synthetic English, Arabic and mixed-language cases."),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--quant", choices=CHECKPOINTS, default="q8", help="Default: %(default)s")
        sub.add_argument("--model-dir", type=Path, default=Path("models"), help="Default: ./models")
        if command != "download":
            sub.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="Default: cpu")
        if command == "web":
            sub.add_argument("--port", type=int, default=8000, help="Local HTTP port (default 8000)")
        if command == "run":
            sub.add_argument("file", type=Path, help="Local PDF, DOCX or TXT CV")
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument("--raw", action="store_true", help="Print the original Qwen JSON.")
            mode.add_argument(
                "--include-evidence", action="store_true", help="Include per-field source metadata."
            )
    return parser


def run_file(args: argparse.Namespace) -> int:
    """Read a local CV and run inference only when native text is available."""
    started = perf_counter()
    checkpoint = CHECKPOINTS[args.quant]
    document = read_document(args.file)
    if args.raw:
        for warning in document.warnings:
            print(f"{warning.code}: {warning.message}", file=sys.stderr)
        if not document.text:
            return 1
        _print_json(infer(document.text, checkpoint, args.model_dir, args.device))
        return 0
    result = extract(
        document, checkpoint, args.device,
        predict=lambda text: infer(text, checkpoint, args.model_dir, args.device),
        started=started, include_evidence=args.include_evidence,
    )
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
    if args.command == "web":
        try:
            from cv_extractor.web import serve
        except ImportError as exc:
            raise RuntimeError('Install the website with python -m pip install -e ".[web]"') from exc
        serve(checkpoint, args.model_dir, args.device, args.port)
        return 0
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
