"""CPU-only evaluation of trusted Transformer checkpoints and numeric test arrays.

Evaluation and front-padding arithmetic are extracted from the existing
OnionFinger workflow. Training and legacy dataset loaders are intentionally not
imported by this module.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from . import RESULT_SCHEMA_VERSION, __version__
from .model import TransformerFingerprintingModel


class InputError(ValueError):
    """An unsupported or inconsistent evaluation input or output destination."""


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML without ambiguous duplicate configuration keys."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise InputError("Configuration mapping keys must be strings.")
            if key in result:
                raise InputError(f"Duplicate YAML configuration key: {key}.")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


_MODEL_FIELDS = {
    "name", "num_classes", "seq_len", "d_model", "nhead", "num_layers",
    "transformer_dropout", "subsample_seq_len",
}


def _mapping(value: Any, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise InputError(f"{label} must be a mapping.")
    return value


def _integer(value: Any, label: str, minimum: int = 1, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise InputError(f"{label} must be an integer {bounds}; booleans are not integers.")
    return value


def _required(mapping: Mapping, fields: set[str], label: str) -> None:
    missing = fields - mapping.keys()
    if missing:
        raise InputError(f"{label} is missing required fields: {', '.join(sorted(missing))}.")


def _model_config(value: Any, label: str) -> dict:
    model = _mapping(value, label)
    _required(model, _MODEL_FIELDS, label)
    unknown = set(model) - _MODEL_FIELDS - {"max_seq_len"}
    if unknown:
        raise InputError(f"{label} has unknown model settings: {', '.join(sorted(map(str, unknown)))}.")
    if model["name"] != "transformer":
        raise InputError(f"{label}.name must be exactly 'transformer'; CNNs are unsupported.")
    normalized = {"name": "transformer"}
    for key in ("num_classes", "seq_len", "d_model", "nhead", "num_layers", "subsample_seq_len"):
        normalized[key] = _integer(model[key], f"{label}.{key}")
    if normalized["seq_len"] > 5000:
        raise InputError(f"{label}.seq_len exceeds the existing 5000-position architecture.")
    if normalized["d_model"] % 2:
        raise InputError(f"{label}.d_model must be even for the existing positional encoding.")
    if normalized["d_model"] % normalized["nhead"]:
        raise InputError(f"{label}.d_model must be divisible by nhead.")
    if normalized["subsample_seq_len"] > normalized["seq_len"]:
        raise InputError(f"{label}.subsample_seq_len must not exceed seq_len.")
    dropout = model["transformer_dropout"]
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout <= 1:
        raise InputError(f"{label}.transformer_dropout must be finite and between 0 and 1.")
    normalized["transformer_dropout"] = float(dropout)
    if "max_seq_len" in model and (
        type(model["max_seq_len"]) is not int or model["max_seq_len"] != 5000
    ):
        raise InputError(f"{label}.max_seq_len, if supplied, must be the existing default 5000.")
    return normalized


def _path(value: Any, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} must be a nonempty path string.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _dataset_config(value: Any, base: Path, model: dict, label: str, *, strict_keys: bool = False) -> tuple[Mapping, Path]:
    dataset = _mapping(value, label)
    _required(dataset, {"format", "data_dir", "seq_len"}, label)
    if strict_keys and set(dataset) - {"format", "data_dir", "seq_len", "batch_size", "label_encoder_path"}:
        raise InputError(f"{label} has unknown dataset settings.")
    if dataset["format"] != "numpy":
        raise InputError(f"{label}.format must be exactly 'numpy'; legacy formats are unsupported.")
    if dataset.get("label_encoder_path") is not None:
        raise InputError(f"{label}.label_encoder_path is unsupported; labels must be integer class indices.")
    width = _integer(dataset["seq_len"], f"{label}.seq_len", maximum=5000)
    if width != model["seq_len"]:
        raise InputError(f"{label}.seq_len must match model.seq_len.")
    return dataset, _path(dataset["data_dir"], base, f"{label}.data_dir")


def _transforms(value: Any, seq_len: int) -> list[dict]:
    section = _mapping(value, "defense_eval")
    if set(section) != {"defenses"} or not isinstance(section["defenses"], list):
        raise InputError("defense_eval must contain only a defenses list.")
    result = []
    for item in section["defenses"]:
        item = _mapping(item, "transform")
        if set(item) != {"name", "params"} or item["name"] != "front_padding":
            raise InputError("Only front_padding with explicit params is supported; unknown transforms are rejected.")
        params = _mapping(item["params"], "front_padding.params")
        if set(params) != {"pad_length", "pad_value"}:
            raise InputError("front_padding.params requires only pad_length and pad_value.")
        length = _integer(params["pad_length"], "front_padding.pad_length", 0, seq_len)
        pad = params["pad_value"]
        if type(pad) is not int or pad not in {-1, 0, 1}:
            raise InputError("front_padding.pad_value must be an integer in {-1, 0, 1}.")
        result.append({"name": "front_padding", "params": {"pad_length": length, "pad_value": pad}})
    return result


def _read(path: Path, label: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputError(f"Cannot read {label}: {path}") from exc


def _identity(path: Path, raw: bytes) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def _array(raw: bytes, label: str) -> np.ndarray:
    try:
        array = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise InputError(f"{label} must be a valid plain NumPy .npy array; object/pickle arrays are unsupported.") from exc
    if not isinstance(array, np.ndarray):
        if hasattr(array, "close"):
            array.close()
        raise InputError(f"{label} must be a plain NumPy .npy array, not a container.")
    return array


def _validate_arrays(X: np.ndarray, y: np.ndarray, model: dict) -> None:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != model["seq_len"]:
        raise InputError(f"X_test.npy must be nonempty with shape (N, {model['seq_len']}).")
    if X.dtype.kind not in "iuf" or not np.isfinite(X).all():
        raise InputError("X_test.npy must contain finite real numeric direction values.")
    if not np.isin(X, [-1, 0, 1]).all():
        raise InputError("X_test.npy direction values must be exactly in {-1, 0, 1}.")
    if y.ndim != 1 or y.shape[0] == 0 or len(y) != len(X):
        raise InputError("y_test.npy must be nonempty with shape (N,) matching X_test.npy.")
    if y.dtype.kind not in "iu":
        raise InputError("y_test.npy must contain integer class indices, not booleans or fractional labels.")
    if np.any(y < 0) or np.any(y >= model["num_classes"]):
        raise InputError("y_test.npy labels must be in 0..model.num_classes-1.")


def _load_model(raw: bytes, expected_model: dict, dataset_path: Path, checkpoint_path: Path) -> tuple[torch.nn.Module, bool]:
    try:
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise InputError("Checkpoint is not a supported trusted weights-only CPU checkpoint; no unsafe fallback is available.") from exc
    checkpoint = _mapping(checkpoint, "checkpoint")
    _required(checkpoint, {"model_state_dict", "config"}, "checkpoint")
    marker = checkpoint.get("demonstration_only", False)
    if type(marker) is not bool:
        raise InputError("checkpoint.demonstration_only must be a boolean when present.")
    stored = _mapping(checkpoint["config"], "checkpoint.config")
    _required(stored, {"model", "dataset"}, "checkpoint.config")
    actual_model = _model_config(stored["model"], "checkpoint.config.model")
    if actual_model != expected_model:
        raise InputError("Checkpoint model settings differ from the evaluation model configuration.")
    _, actual_path = _dataset_config(stored["dataset"], checkpoint_path.parent, actual_model, "checkpoint.config.dataset")
    if actual_path != dataset_path:
        raise InputError("Evaluation dataset path differs from the checkpoint dataset path.")
    state = _mapping(checkpoint["model_state_dict"], "checkpoint.model_state_dict")
    positions = state.get("pos_encoder.pe")
    if not isinstance(positions, torch.Tensor) or tuple(positions.shape) != (1, 5000, actual_model["d_model"]):
        raise InputError("Checkpoint positional encoding must match the existing (1, 5000, d_model) bank.")
    device = torch.device("cpu")
    with device:
        model = TransformerFingerprintingModel(
            num_classes=actual_model["num_classes"], seq_len=actual_model["seq_len"],
            d_model=actual_model["d_model"], nhead=actual_model["nhead"],
            num_layers=actual_model["num_layers"], dropout=actual_model["transformer_dropout"],
        )
    model.to(device=device, dtype=torch.float32)
    expected_state = model.state_dict()
    if set(state) != set(expected_state):
        raise InputError("Checkpoint state_dict keys do not match the existing Transformer architecture.")
    for key, value in state.items():
        expected = expected_state[key]
        if (
            not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.dtype != expected.dtype or value.shape != expected.shape
            or value.device.type != "cpu" or not torch.isfinite(value).all().item()
        ):
            raise InputError(f"Checkpoint tensor {key!r} has an incompatible shape, dtype, device, or nonfinite value.")
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise InputError("Checkpoint state_dict is incompatible with the existing Transformer architecture.") from exc
    model.eval()
    return model, marker


def _front_padding(sequence: np.ndarray, pad_length: int, pad_value: int) -> np.ndarray:
    """Existing front-padding transform followed by existing fixed-width crop."""
    pad = np.full(pad_length, pad_value, dtype=sequence.dtype)
    transformed = np.concatenate([pad, sequence])
    return transformed[:len(sequence)].copy()


@torch.no_grad()
def _evaluate(model: torch.nn.Module, X: np.ndarray, y: np.ndarray, batch_size: int, stride: int) -> dict:
    """Extracted existing sample-weighted cross-entropy/argmax evaluation loop."""
    dataset = TensorDataset(
        torch.from_numpy(np.array(X, dtype=np.float32, copy=True)).unsqueeze(1),
        torch.from_numpy(np.array(y, dtype=np.int64, copy=True)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch_X, batch_y in loader:
        batch_X, batch_y = batch_X.to("cpu"), batch_y.to("cpu")
        if stride > 1:
            batch_X = batch_X[:, :, ::stride]
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        if not torch.isfinite(logits).all().item() or not math.isfinite(loss.item()):
            raise InputError("Model inference produced nonfinite logits or loss.")
        total_loss += loss.item() * batch_X.size(0)
        correct += (logits.argmax(dim=1) == batch_y).sum().item()
        total += batch_X.size(0)
    return {"correct": correct, "total": total, "accuracy": correct / total, "loss": total_loss / total}


def _code_identity() -> dict:
    package = Path(__file__).resolve().parent
    root = package.parent
    paths = list(package.glob("*.py"))
    paths.extend(root / name for name in ("evaluate_defenses.py", "generate_demo.py") if (root / name).is_file())
    files = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": hashlib.sha256(canonical).hexdigest(), "files": files}


def _markdown(result: dict) -> str:
    lines = [
        "# OnionFinger CPU numeric evaluation", "",
        f"Result schema: {result['schema_version']}; device: cpu.",
        f"Traces: {result['num_test_traces']}; original width: {result['seq_len']}; "
        f"stride: {result['subsample_step']}; effective width: {result['effective_seq_len']}.", "",
    ]
    if result["demonstration_only"]:
        lines.extend(["**DEMONSTRATION ONLY: synthetic/random-weight results are not scientific performance evidence.**", ""])
    lines.extend([
        "Accuracy is a fraction; loss is mean cross-entropy over the supplied traces.",
        "Added positions are array positions before fixed-width cropping, not network or bandwidth measurements.",
        "Fixed-model sensitivity does not establish privacy, anonymity, or defense effectiveness.", "",
        "| Transform | Params | Correct / total | Accuracy | Mean loss | Drop (pp) | Added positions before crop |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in result["results"]:
        lines.append(
            f"| {row['transform']} | {json.dumps(row['params'], sort_keys=True)} | "
            f"{row['correct']} / {row['total']} | {row['accuracy']:.6f} | {row['loss']:.6f} | "
            f"{row['accuracy_drop_pp']:+.6f} | {row['mean_added_positions_before_crop']:.1f} |"
        )
    lines.extend([
        "", f"Code source SHA-256: `{result['provenance']['code']['sha256']}`.",
        "The paired defense_results.json contains the full code, configuration, dataset, and checkpoint identities.",
    ])
    return "\n".join(lines) + "\n"


def evaluate_run(config_path: Path, output_dir: Path, data_path: Path | None = None, data_format: str = "numpy") -> dict:
    """Evaluate the existing Transformer on explicit user-owned numeric inputs.

    Relative YAML paths resolve beside that YAML. A relative dataset path inside
    the checkpoint resolves beside the checkpoint; the CLI data path is only an
    assertion and resolves relative to the caller's current working directory.
    """
    raw_output = Path(output_dir).expanduser()
    if raw_output.exists() or raw_output.is_symlink():
        raise InputError(f"Output already exists: {raw_output}; choose a fresh directory.")
    output = raw_output.resolve()
    if data_format != "numpy":
        raise InputError("Only data_format='numpy' is supported; no automatic format fallback.")
    config_path = Path(config_path).expanduser().resolve()
    config_raw = _read(config_path, "configuration")
    try:
        config = yaml.load(config_raw, Loader=_UniqueSafeLoader)
    except (yaml.YAMLError, UnicodeError, RecursionError) as exc:
        raise InputError("Configuration must be valid safe YAML.") from exc
    config = _mapping(config, "configuration")
    if set(config) != {"checkpoint", "model", "dataset", "defense_eval"}:
        raise InputError("Configuration requires only checkpoint, model, dataset, and defense_eval sections.")
    model_cfg = _model_config(config["model"], "model")
    dataset_cfg, dataset_dir = _dataset_config(config["dataset"], config_path.parent, model_cfg, "dataset", strict_keys=True)
    _required(dataset_cfg, {"batch_size"}, "dataset")
    batch_size = _integer(dataset_cfg["batch_size"], "dataset.batch_size")
    transforms = _transforms(config["defense_eval"], model_cfg["seq_len"])
    if data_path is not None and Path(data_path).expanduser().resolve() != dataset_dir:
        raise InputError("--data-path differs from the configured/checkpoint dataset path; it is an assertion only.")
    checkpoint_path = _path(config["checkpoint"], config_path.parent, "checkpoint")
    checkpoint_raw = _read(checkpoint_path, "checkpoint")
    model, demonstration_only = _load_model(checkpoint_raw, model_cfg, dataset_dir, checkpoint_path)
    X_path, y_path = dataset_dir / "X_test.npy", dataset_dir / "y_test.npy"
    X_raw, y_raw = _read(X_path, "X_test.npy"), _read(y_path, "y_test.npy")
    X, y = _array(X_raw, "X_test.npy"), _array(y_raw, "y_test.npy")
    _validate_arrays(X, y, model_cfg)
    stride = model_cfg["seq_len"] // model_cfg["subsample_seq_len"]
    effective_len = (model_cfg["seq_len"] + stride - 1) // stride
    baseline = _evaluate(model, X, y, batch_size, stride)
    rows = [{
        "transform": "baseline", "params": {}, **baseline,
        "accuracy_drop_pp": 0.0, "mean_added_positions_before_crop": 0.0,
    }]
    for transform in transforms:
        params = transform["params"]
        transformed = np.stack([_front_padding(seq, **params) for seq in X])
        metrics = _evaluate(model, transformed, y, batch_size, stride)
        rows.append({
            "transform": "front_padding", "params": params, **metrics,
            "accuracy_drop_pp": 100.0 * (baseline["accuracy"] - metrics["accuracy"]),
            "mean_added_positions_before_crop": float(params["pad_length"]),
        })
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "tool": {"name": "onionfinger-eval", "version": __version__},
        "device": "cpu", "demonstration_only": demonstration_only,
        "num_test_traces": len(X), "seq_len": model_cfg["seq_len"], "model_name": "transformer",
        "subsample_step": stride, "effective_seq_len": effective_len, "results": rows,
        "provenance": {
            "code": _code_identity(), "configuration": _identity(config_path, config_raw),
            "checkpoint": _identity(checkpoint_path, checkpoint_raw),
            "dataset": {"X_test": _identity(X_path, X_raw), "y_test": _identity(y_path, y_raw)},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "pyyaml": yaml.__version__},
        },
    }
    json_text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown = _markdown(result)
    try:
        output.mkdir(parents=True, exist_ok=False)
        with (output / "defense_results.json").open("x", encoding="utf-8") as handle:
            handle.write(json_text)
        with (output / "defense_results.md").open("x", encoding="utf-8") as handle:
            handle.write(markdown)
    except OSError as exc:
        raise InputError(f"Cannot create fresh evaluation output: {output}; existing files are never overwritten.") from exc
    return result
