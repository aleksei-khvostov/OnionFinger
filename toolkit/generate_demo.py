#!/usr/bin/env python3
"""Generate new deterministic numeric fixtures and an UNTRAINED existing model.

No dataset download, training, historical artifact or external model is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys


def generate_demo(output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Demo directory already exists: {output_dir}")
    import numpy as np
    import torch
    import yaml
    from onionfinger.model import TransformerFingerprintingModel

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(42)
    model_cfg = {"name": "transformer", "num_classes": 2, "seq_len": 16,
                 "d_model": 8, "nhead": 2, "num_layers": 1,
                 "transformer_dropout": 0.0, "subsample_seq_len": 8}
    dataset_cfg = {"format": "numpy", "data_dir": "numeric", "seq_len": 16, "batch_size": 2}
    config = {"checkpoint": "checkpoint.pt", "model": model_cfg, "dataset": dataset_cfg,
              "defense_eval": {"defenses": [{"name": "front_padding",
                                            "params": {"pad_length": 2, "pad_value": 0}}]}}
    model = TransformerFingerprintingModel(num_classes=2, seq_len=16, d_model=8,
                                           nhead=2, num_layers=1, dropout=0.0)
    checkpoint = {"model_state_dict": model.state_dict(),
                  "config": {"model": model_cfg, "dataset": dataset_cfg},
                  "demonstration_only": True}
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    checkpoint_bytes = buffer.getvalue()
    rng = np.random.default_rng(42)
    X = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(8, 16))
    y = (np.arange(8) % 2).astype(np.int64)
    arrays = {}
    for name, array in [("X_test.npy", X), ("y_test.npy", y)]:
        data = io.BytesIO()
        np.save(data, array, allow_pickle=False)
        arrays[name] = data.getvalue()
    files = {"checkpoint.pt": checkpoint_bytes,
             "config.yaml": yaml.safe_dump(config, sort_keys=True).encode("utf-8"),
             **{"numeric/" + name: data for name, data in arrays.items()}}
    manifest = {"fixture_schema_version": "1.0", "seed": 42,
                "demonstration_only": True, "training_performed": False,
                "description": "New synthetic direction arrays and random untrained Transformer; no scientific performance evidence.",
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}}
    # No files are created until construction succeeds; exclusive writes preserve prior work.
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "numeric").mkdir()
    for name, data in files.items():
        with (output_dir / name).open("xb") as stream:
            stream.write(data)
    with (output_dir / "fixture_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a deterministic DEMONSTRATION ONLY fixture; no training or downloads.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New fixture directory (existing paths refused)")
    args = parser.parse_args(argv)
    try:
        generate_demo(args.output_dir)
    except (ImportError, OSError, ValueError) as exc:
        print(f"Demo generation failed: {exc}", file=sys.stderr)
        return 2
    print("DEMONSTRATION ONLY: generated 8 synthetic rows and random UNTRAINED weights (seed 42).")
    print(f"Configuration: {args.output_dir / 'config.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
