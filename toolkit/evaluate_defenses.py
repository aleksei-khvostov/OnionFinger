#!/usr/bin/env python3
"""CPU-only entry point for the evaluation-only OnionFinger candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from onionfinger import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a trusted Transformer on user-owned numeric arrays on CPU. "
                    "Not the historical OnionFinger replay or a privacy guarantee."
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", required=True, type=Path, help="Evaluation YAML; relative paths use its directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory; existing paths are never overwritten")
    parser.add_argument("--data-path", type=Path, help="Assert the checkpoint-bound dataset path; not a replacement")
    parser.add_argument("--format", choices=["numpy"], default="numpy", help="Only numeric dedicated .npy test files")
    args = parser.parse_args(argv)
    try:
        from onionfinger.engine import InputError, evaluate_run
    except ImportError as exc:
        parser.exit(2, f"Dependency error: {exc}. Install requirements-cpu.txt in your environment.\n")
    try:
        result = evaluate_run(args.config, args.output_dir, args.data_path, args.format)
    except (InputError, OSError) as exc:
        print(f"Input/output error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Evaluation failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    if result["demonstration_only"]:
        print("DEMONSTRATION ONLY: synthetic inputs and untrained weights are not performance evidence.")
    print(f"CPU evaluation complete: {result['num_test_traces']} rows; schema {result['schema_version']}")
    print(args.output_dir / "defense_results.json")
    print(args.output_dir / "defense_results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
