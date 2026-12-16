"""Command-line access to explicit downloads, local inference and evaluation."""

import argparse
import json
import sys
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from cv_extractor.gpu.backend import gpu_available
from cv_extractor.model.checkpoints import CHECKPOINTS, download
from cv_extractor.model.evaluation import evaluate
from cv_extractor.model.runtime import load_model, parse_resume


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI with shared checkpoint options and explicit device selection."""
    parser = argparse.ArgumentParser(prog="cv-extractor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="Check installed GPU offload support without weights.")
    for command, help_text in (
        ("download", "Fetch and verify a checkpoint from Hugging Face."),
        ("run", "Parse a UTF-8 text file and print raw model JSON."),
        ("evaluate", "Measure synthetic English, Arabic and mixed-language cases."),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--quant", choices=CHECKPOINTS, default="q8", help="Default: %(default)s")
        sub.add_argument("--model-dir", type=Path, default=Path("models"), help="Default: ./models")
        if command != "download":
            sub.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="Default: cpu")
        if command == "run":
            sub.add_argument("file", type=Path, help="Local UTF-8 plain text CV")
    return parser


def execute(args: argparse.Namespace) -> None:
    """Execute a parsed request and write the result to standard output."""
    if args.command == "devices":
        print(json.dumps({"cpu": True, "gpu_offload": gpu_available()}))
        return
    checkpoint = CHECKPOINTS[args.quant]
    if args.command == "download":
        print(f"Checking {checkpoint.filename} ({checkpoint.size / 1e6:.1f} MB)...", file=sys.stderr)
        print(f"Verified {download(checkpoint, args.model_dir)}")
        return

    started = perf_counter()
    with load_model(checkpoint, args.model_dir, args.device) as model:
        if args.command == "run":
            result = parse_resume(model, args.file.read_text(encoding="utf-8-sig"))
        else:
            result = {
                "checkpoint": checkpoint.filename,
                "device_requested": args.device,
                "startup_seconds": round(perf_counter() - started, 3),
                "cases": evaluate(model),
            }
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    """Run the supplied arguments or process arguments and return a shell exit status."""
    args = build_parser().parse_args(argv)
    try:
        execute(args)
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
    return 0
