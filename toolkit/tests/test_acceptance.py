"""Exercise the release's real CLI and user-input boundaries, not research results.

Every data/checkpoint file used here is generated locally during this test run.
No historical inputs, provider credentials, downloads or training are required.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_environment(directory: Path) -> dict[str, str]:
    temp = directory / "tmp"
    temp.mkdir(exist_ok=True)
    environment = {
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
        "TMPDIR": str(temp),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    # Preserve only the explicitly supplied assessment network guard, not keys.
    if os.environ.get("ERVA_E04_GUARD_LOG") and os.environ.get("PYTHONPATH"):
        environment["PYTHONPATH"] = os.environ["PYTHONPATH"]
        environment["ERVA_E04_GUARD_LOG"] = os.environ["ERVA_E04_GUARD_LOG"]
    return environment


def run_script(directory: Path, script: str, *args: object, no_site: bool = False,
               cwd: Path | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, "-B"]
    if no_site:
        command.append("-S")
    command += [str(ROOT / script), *(str(arg) for arg in args)]
    return subprocess.run(command, cwd=cwd or ROOT, env=clean_environment(directory),
                          text=True, capture_output=True, timeout=90, check=False)


class EntryPointTests(unittest.TestCase):
    def test_help_requires_only_standard_library(self):
        with tempfile.TemporaryDirectory(prefix="onionfinger-help-") as temporary:
            directory = Path(temporary)
            for script in ("evaluate_defenses.py", "generate_demo.py"):
                with self.subTest(script=script):
                    result = run_script(directory, script, "--help", no_site=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--output-dir", result.stdout)


class EvaluationAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="onionfinger-acceptance-")
        cls.base = Path(cls.temporary.name)
        cls.master = cls.base / "generated"
        generation = run_script(cls.base, "generate_demo.py", "--output-dir", cls.master)
        if generation.returncode:
            raise RuntimeError("Demo generation failed:\n" + generation.stderr)
        cls.np = importlib.import_module("numpy")
        cls.torch = importlib.import_module("torch")
        cls.yaml = importlib.import_module("yaml")
        cls.engine = importlib.import_module("onionfinger.engine")
        cls.model_module = importlib.import_module("onionfinger.model")
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(prefix="case-", dir=self.base))
        self.fixture = self.case / "fixture"
        shutil.copytree(self.master, self.fixture)
        self.config_path = self.fixture / "config.yaml"
        self.config = self.yaml.safe_load(self.config_path.read_text())

    def write_config(self, config=None):
        self.config_path.write_text(self.yaml.safe_dump(self.config if config is None else config))

    def checkpoint_path(self) -> Path:
        return self.fixture / self.config["checkpoint"]

    def rewrite_checkpoint(self, change):
        path = self.checkpoint_path()
        checkpoint = self.torch.load(path, map_location="cpu", weights_only=True)
        change(checkpoint)
        self.torch.save(checkpoint, path)

    def evaluate(self, output="result", **kwargs):
        return self.engine.evaluate_run(self.config_path, self.case / output, **kwargs)

    def assert_rejected(self, output="rejected", **kwargs):
        destination = self.case / output
        with self.assertRaises(ValueError):
            self.engine.evaluate_run(self.config_path, destination, **kwargs)
        self.assertFalse(destination.exists(), "Invalid input must not create a result directory")

    def test_complete_cli_and_relative_path_workflow(self):
        destination = self.case / "cli-output"
        result = run_script(self.case, "evaluate_defenses.py", "--config", "config.yaml",
                            "--data-path", "numeric", "--format", "numpy",
                            "--output-dir", destination, cwd=self.fixture)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DEMONSTRATION", result.stdout.upper())
        report = json.loads((destination / "defense_results.json").read_text())
        self.assertEqual(report["device"], "cpu")
        self.assertTrue(report["demonstration_only"])
        self.assertEqual(report["num_test_traces"], 8)
        self.assertEqual(report["seq_len"], 16)
        self.assertEqual(report["subsample_step"], 2)
        self.assertEqual(report["effective_seq_len"], 8)
        self.assertEqual([row["transform"] for row in report["results"]], ["baseline", "front_padding"])
        baseline = report["results"][0]
        for row in report["results"]:
            self.assertEqual(row["total"], 8)
            self.assertGreaterEqual(row["correct"], 0)
            self.assertLessEqual(row["correct"], 8)
            self.assertAlmostEqual(row["accuracy"], row["correct"] / row["total"], places=9)
            self.assertTrue(math.isfinite(row["loss"]))
            self.assertGreaterEqual(row["loss"], 0)
            self.assertAlmostEqual(row["accuracy_drop_pp"], 100 * (baseline["accuracy"] - row["accuracy"]), places=8)
        self.assertEqual(baseline["mean_added_positions_before_crop"], 0)
        self.assertEqual(report["results"][1]["mean_added_positions_before_crop"], 2)
        markdown = (destination / "defense_results.md").read_text()
        self.assertIn("DEMONSTRATION", markdown.upper())
        self.assertIn("cpu", markdown.lower())
        json.dumps(report, allow_nan=False)

    def test_schema_and_provenance_match_actual_inputs_and_code(self):
        jsonschema = importlib.import_module("jsonschema")
        result = self.evaluate()
        schema = json.loads((ROOT / "schemas" / "result-v1.schema.json").read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(result)
        provenance = result["provenance"]
        expected = {
            "configuration": self.config_path,
            "checkpoint": self.checkpoint_path(),
        }
        for key, path in expected.items():
            self.assertEqual(Path(provenance[key]["path"]).resolve(), path.resolve())
            self.assertEqual(provenance[key]["sha256"], digest(path))
        for key in ("X_test", "y_test"):
            path = self.fixture / "numeric" / (key + ".npy")
            self.assertEqual(Path(provenance["dataset"][key]["path"]).resolve(), path.resolve())
            self.assertEqual(provenance["dataset"][key]["sha256"], digest(path))
        files = provenance["code"]["files"]
        self.assertIn("onionfinger/engine.py", files)
        self.assertIn("onionfinger/model.py", files)
        self.assertIn("evaluate_defenses.py", files)
        self.assertIn("generate_demo.py", files)
        for relative, actual_digest in files.items():
            path = (ROOT / relative).resolve()
            self.assertTrue(path.is_relative_to(ROOT))
            self.assertEqual(actual_digest, digest(path))
        encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(provenance["code"]["sha256"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(provenance["environment"]["numpy"], self.np.__version__)
        self.assertEqual(provenance["environment"]["torch"], str(self.torch.__version__))
        self.assertEqual(provenance["environment"]["pyyaml"], self.yaml.__version__)
        changed = copy.deepcopy(result)
        changed["device"] = "cuda"
        self.assertFalse(jsonschema.Draft202012Validator(schema).is_valid(changed))

    def test_cpu_enforced_even_if_cuda_is_advertised_and_safe_checkpoint_load(self):
        seen = []
        model_class = self.model_module.TransformerFingerprintingModel
        original_forward = model_class.forward
        def record_device(model, inputs):
            seen.append(inputs.device.type)
            return original_forward(model, inputs)
        real_load = self.torch.load
        with mock.patch.object(self.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(model_class, "forward", record_device), \
             mock.patch.object(self.torch, "load", wraps=real_load) as loading:
            result = self.evaluate()
        self.assertEqual(result["device"], "cpu")
        self.assertTrue(seen)
        self.assertEqual(set(seen), {"cpu"})
        self.assertTrue(loading.call_args_list)
        for call in loading.call_args_list:
            self.assertIs(call.kwargs.get("weights_only"), True)
            self.assertEqual(str(call.kwargs.get("map_location")), "cpu")

    def test_report_metrics_match_independent_single_batch(self):
        # Eight rows with batches of three exercise sample-weighted aggregation.
        self.config["dataset"]["batch_size"] = 3
        self.write_config()
        result = self.evaluate()
        checkpoint = self.torch.load(self.checkpoint_path(), map_location="cpu", weights_only=True)
        config = checkpoint["config"]["model"]
        model = self.model_module.TransformerFingerprintingModel(
            num_classes=config["num_classes"], seq_len=config["seq_len"],
            d_model=config["d_model"], nhead=config["nhead"],
            num_layers=config["num_layers"], dropout=config["transformer_dropout"],
        ).to("cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        X = self.np.load(self.fixture / "numeric" / "X_test.npy", allow_pickle=False)
        y = self.np.load(self.fixture / "numeric" / "y_test.npy", allow_pickle=False)
        # Compute the expected transform independently of the engine dispatcher.
        prefix = self.np.zeros((len(X), 2), dtype=X.dtype)
        padded = self.np.concatenate((prefix, X), axis=1)[:, :X.shape[1]]
        labels = self.torch.tensor(y, dtype=self.torch.int64)
        for row, arrays in zip(result["results"], (X, padded), strict=True):
            with self.subTest(transform=row["transform"]):
                tensors = self.torch.tensor(arrays.copy(), dtype=self.torch.float32).unsqueeze(1)
                tensors = tensors[:, :, ::result["subsample_step"]]
                with self.torch.inference_mode():
                    logits = model(tensors)
                    expected_loss = self.torch.nn.functional.cross_entropy(logits, labels).item()
                    expected_correct = int((logits.argmax(dim=1) == labels).sum().item())
                self.assertEqual(row["total"], len(X))
                self.assertEqual(row["correct"], expected_correct)
                self.assertEqual(row["accuracy"], expected_correct / len(X))
                self.assertAlmostEqual(row["loss"], expected_loss, delta=1e-6)

    def test_literal_front_padding_crop(self):
        sequence = self.np.array([-1, 1, 0, 1], dtype=self.np.int8)
        result = self.engine._front_padding(sequence, pad_length=2, pad_value=0)
        self.assertEqual(result.tolist(), [0, 0, -1, 1])
        self.assertEqual(sequence.tolist(), [-1, 1, 0, 1])

    def test_repeatable_demo_and_generation_overwrite_refusal(self):
        another = self.case / "second-demo"
        result = run_script(self.case, "generate_demo.py", "--output-dir", another)
        self.assertEqual(result.returncode, 0, result.stderr)
        first_manifest = json.loads((self.master / "fixture_manifest.json").read_text())
        self.assertEqual((another / "fixture_manifest.json").read_bytes(),
                         (self.master / "fixture_manifest.json").read_bytes())
        for relative, expected_hash in first_manifest["files"].items():
            self.assertEqual(digest(self.master / relative), expected_hash)
            self.assertEqual((another / relative).read_bytes(), (self.master / relative).read_bytes())
        before = (another / "checkpoint.pt").read_bytes()
        refusal = run_script(self.case, "generate_demo.py", "--output-dir", another)
        self.assertEqual(refusal.returncode, 2)
        self.assertEqual((another / "checkpoint.pt").read_bytes(), before)

    def test_result_overwrite_refused_and_all_existing_bytes_preserved(self):
        self.evaluate()
        destination = self.case / "result"
        before = {p.name: p.read_bytes() for p in destination.iterdir() if p.is_file()}
        result = run_script(self.case, "evaluate_defenses.py", "--config", self.config_path,
                            "--output-dir", destination)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in destination.iterdir() if p.is_file()}, before)

    def test_missing_and_malformed_array_files_are_rejected(self):
        X_path = self.fixture / "numeric" / "X_test.npy"
        original = X_path.read_bytes()
        X_path.unlink()
        self.assert_rejected("missing-x")
        X_path.write_bytes(b"not a NumPy array")
        self.assert_rejected("malformed-x")
        X_path.write_bytes(original)
        (self.fixture / "numeric" / "y_test.npy").unlink()
        self.assert_rejected("missing-y")

    def test_invalid_numeric_array_boundaries(self):
        np = self.np
        cases = {
            "empty": np.empty((0, 16), dtype=np.int8),
            "wrong-width": np.zeros((8, 17), dtype=np.int8),
            "wrong-rank": np.zeros(16, dtype=np.int8),
            "nan": np.full((8, 16), np.nan),
            "infinity": np.full((8, 16), np.inf),
            "fractional": np.full((8, 16), 0.5),
            "out-of-domain": np.full((8, 16), 2, dtype=np.int8),
            "strings": np.full((8, 16), "1"),
            "object": np.full((8, 16), "inert string", dtype=object),
            "complex": np.full((8, 16), 1j),
            "boolean": np.ones((8, 16), dtype=bool),
            "structured": np.zeros((8, 16), dtype=[("direction", "i1")]),
        }
        for name, array in cases.items():
            with self.subTest(boundary=name):
                np.save(self.fixture / "numeric" / "X_test.npy", array)
                self.assert_rejected(name)

    def test_invalid_label_boundaries(self):
        np = self.np
        cases = {
            "empty-y": np.empty(0, dtype=np.int64),
            "wrong-row-count": np.zeros(7, dtype=np.int64),
            "label-column": np.zeros((8, 1), dtype=np.int64),
            "fractional-y": np.full(8, 0.5),
            "float-y": np.zeros(8, dtype=np.float32),
            "negative-y": np.full(8, -1, dtype=np.int64),
            "out-of-class": np.full(8, 2, dtype=np.int64),
            "object-y": np.full(8, "inert", dtype=object),
        }
        for name, array in cases.items():
            with self.subTest(boundary=name):
                np.save(self.fixture / "numeric" / "y_test.npy", array)
                self.assert_rejected(name)

    def test_unknown_transform_and_legacy_input_paths_rejected(self):
        original = copy.deepcopy(self.config)
        changes = [
            ("unknown-transform", lambda c: c["defense_eval"]["defenses"][0].update(name="front_paddding")),
            ("legacy-timing", lambda c: c["defense_eval"]["defenses"][0].update(name="timing_jitter")),
            ("rimmer-format", lambda c: c["dataset"].update(format="rimmer")),
            ("label-encoder", lambda c: c["dataset"].update(label_encoder_path="must-not-be-opened.pkl")),
            ("negative-padding", lambda c: c["defense_eval"]["defenses"][0]["params"].update(pad_length=-1)),
            ("unknown-model-option", lambda c: c["model"].update(unrecognized=True)),
            ("unknown-dataset-option", lambda c: c["dataset"].update(data_path="silent-alternative")),
        ]
        for name, mutate in changes:
            with self.subTest(boundary=name):
                config = copy.deepcopy(original)
                mutate(config)
                self.write_config(config)
                self.assert_rejected(name)

    def test_checkpoint_and_config_consistency(self):
        original_checkpoint = self.checkpoint_path().read_bytes()
        original_config = copy.deepcopy(self.config)
        cases = [
            ("cnn", lambda c: c["config"]["model"].update(name="cnn")),
            ("missing-model-field", lambda c: c["config"]["model"].pop("d_model")),
            ("invalid-heads", lambda c: c["config"]["model"].update(d_model=7)),
            ("zero-subsample", lambda c: c["config"]["model"].update(subsample_seq_len=0)),
            ("oversized-subsample", lambda c: c["config"]["model"].update(subsample_seq_len=32)),
            ("checkpoint-path-drift", lambda c: c["config"]["dataset"].update(data_dir="different-inputs")),
            ("checkpoint-width-drift", lambda c: c["config"]["dataset"].update(seq_len=17)),
            ("missing-state", lambda c: c.pop("model_state_dict")),
        ]
        for name, mutate in cases:
            with self.subTest(boundary=name):
                self.checkpoint_path().write_bytes(original_checkpoint)
                self.write_config(original_config)
                self.rewrite_checkpoint(mutate)
                self.assert_rejected(name)
        self.checkpoint_path().write_bytes(original_checkpoint)
        self.config = copy.deepcopy(original_config)
        self.config["model"]["num_classes"] = 3
        self.write_config()
        self.assert_rejected("declared-model-drift")

    def test_missing_or_malformed_checkpoint_and_yaml(self):
        path = self.checkpoint_path()
        original = path.read_bytes()
        path.unlink()
        self.assert_rejected("missing-checkpoint")
        path.write_bytes(b"not a torch checkpoint")
        self.assert_rejected("malformed-checkpoint")
        path.write_bytes(original)
        self.config_path.write_text("model: [invalid yaml")
        self.assert_rejected("malformed-yaml")

    def test_cli_rejects_invalid_input_with_exit_two_before_outputs(self):
        destination = self.case / "cli-bad"
        self.np.save(self.fixture / "numeric" / "X_test.npy", self.np.full((8, 16), self.np.nan))
        result = run_script(self.case, "evaluate_defenses.py", "--config", self.config_path,
                            "--output-dir", destination)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(destination.exists())

    def test_floor_stride_is_preserved_and_effective_length_reported(self):
        self.config["model"]["subsample_seq_len"] = 6
        self.write_config()
        self.rewrite_checkpoint(lambda checkpoint: checkpoint["config"]["model"].update(subsample_seq_len=6))
        result = self.evaluate()
        self.assertEqual(result["subsample_step"], 2)
        self.assertEqual(result["effective_seq_len"], 8)

    def test_batch_size_is_runtime_choice_and_extra_checkpoint_metadata_is_ignored(self):
        self.config["dataset"]["batch_size"] = 4
        self.write_config()
        self.rewrite_checkpoint(lambda checkpoint: checkpoint.update(epoch=99, optimizer_state_dict={"unused": True}))
        result = self.evaluate()
        self.assertEqual(result["num_test_traces"], 8)
        self.assertEqual(result["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
