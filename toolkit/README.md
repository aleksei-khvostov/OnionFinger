# OnionFinger CPU evaluation toolkit

Version **0.1.0**, result schema **1.0**. Evaluate an existing Transformer on a numeric direction-array test set, first without transformation and then with deterministic front padding. This toolkit is for researchers who own compatible test inputs and a trusted checkpoint. It includes an offline synthetic first-run example.

The scope is CPU inference with the existing Transformer architecture. No training, traffic collection, CNN, model download, API key, or additional transformation is included. This toolkit is separate from the [historical public replay](https://github.com/aleksei-khvostov/OnionFinger/tree/dd7b5bd11f106fd0e21faa3355e586d8d3a31fb2); it does not reproduce historical experiments or supply their weights/data.

## Install

Run from the directory containing this README and `evaluate_defenses.py`: `toolkit/` in the repository, or the toolkit directory extracted from the release archive.

### Verified configurations

- **macOS arm64, CPython 3.13.5, CPU, PyTorch 2.12.0.** This is the previously documented verified environment. Its install command is `python -m pip install -r requirements-cpu.txt`.
- **Ubuntu 24.04.5 x86-64, CPython 3.13.5, CPU, PyTorch 2.12.0+cpu.** One GitHub-hosted `ubuntu-24.04` runner, Ubuntu 24.04.5 LTS with glibc 2.39, completed the synthetic quickstart and all 17 acceptance tests. Public log: [Actions run 46104825649](https://github.com/aleksei-khvostov/OnionFinger/actions/runs/46104825649). This is the only verified Linux configuration. It is not universal Linux support and not an independent human reproduction.

Windows and other Python versions remain **untested**.

The published archive [OnionFinger-0.1.0-source.zip](https://github.com/aleksei-khvostov/OnionFinger/releases/download/v0.1.0/OnionFinger-0.1.0-source.zip) (tag [v0.1.0](https://github.com/aleksei-khvostov/OnionFinger/releases/tag/v0.1.0), SHA-256 `1ac1fa15d6ddec9dcb911ade8a37f6deb9e159b3bf41ef6805b32d1ee22b5401`) contains the original copy of this README. That copy says Linux is untested. The text on this page is newer documentation for the same released code. The archive, release assets, dependency pins, and `v0.1.0` tag were not changed. After extracting the archive, use the commands on this page rather than the archive's Install and Core verification sections.

Dependencies stay pinned to NumPy 2.4.5, PyTorch 2.12.0, and PyYAML 6.0.4. Dependency acquisition needs network access and package availability. Both workflows below run offline afterward, without credentials or external model access.

### macOS arm64

On this configuration, `requirements-cpu.txt` installs the pinned `torch==2.12.0` wheel from PyPI. That is the macOS CPU wheel used by the documented macOS environment.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python evaluate_defenses.py --help
python generate_demo.py --help
```

### Ubuntu 24.04 x86-64

Do not use `python -m pip install -r requirements-cpu.txt` for this configuration. On the verified runner, a dry-run of that command selected the default PyPI `torch==2.12.0` manylinux wheel and its CUDA 13, NVIDIA, and Triton dependencies. That set was not installed.

The pin in `requirements-cpu.txt` stays `torch==2.12.0` because that specifier matches the macOS wheel. The official CPU-only Linux wheel is a different file, `torch==2.12.0+cpu`, from the PyTorch CPU index. The local version `+cpu` does not satisfy `torch==2.12.0`, so the requirements file is not pointed at that index and the pin is not changed.

The two `python -m pip install` commands below are the commands that passed. The job ran them with `python` after selecting CPython 3.13.5. `python3.13` is that interpreter.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: "numpy==2.4.5" "PyYAML==6.0.4"
python -m pip install --only-binary=:all: "torch==2.12.0+cpu" \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
python evaluate_defenses.py --help
python generate_demo.py --help
```

Do not run `python -m pip install -r requirements-cpu.txt` or `python -m pip install -r requirements-dev.txt` after this. `requirements-dev.txt` includes `requirements-cpu.txt`. Either command requests `torch==2.12.0` and can replace `2.12.0+cpu` with the default PyPI wheel.

## Workflow A: first-run demonstration

Use fresh output paths:

```sh
python generate_demo.py --output-dir demo
python evaluate_defenses.py --config demo/config.yaml --output-dir demo-results
```

The generator uses seed **42** to create a small synthetic numeric dataset, a compatible **untrained, randomly initialized** Transformer checkpoint, and `demo/config.yaml`. It requires no historical data or weights. Evaluation writes:

```text
demo-results/defense_results.json
demo-results/defense_results.md
```

The results identify CPU execution and `demonstration_only: true`. They demonstrate installation, validation, inference and reporting. Random-weight accuracy/loss values are **not scientific model-performance or defense-effectiveness evidence**. Regenerating into another fresh directory repeats the synthetic example; output paths must not be reused to overwrite an existing result.

## Workflow B: your own compatible inputs

1. Prepare a numeric test directory containing `X_test.npy` and `y_test.npy` under the contract below.
2. Export your trusted Transformer and its exact model/data metadata as a compatible checkpoint.
3. Copy the [configuration template](examples/custom_eval.yaml):

```sh
cp examples/custom_eval.yaml own_eval.yaml
```

Edit `own_eval.yaml` before running it: replace both placeholder paths and set every model field to your checkpoint's actual settings. The template is **not a ready-to-run demonstration**; Workflow A generates its own runnable configuration. Resolve paths relative to your edited YAML file.

4. Evaluate into a fresh output directory:

```sh
python evaluate_defenses.py --config own_eval.yaml --output-dir my-results
```

Optional assertions are supported:

```sh
python evaluate_defenses.py --config own_eval.yaml --output-dir another-new-result \
  --format numpy --data-path /absolute/path/to/my-test-data
```

`--data-path` is an **assertion**, not a data override: it must resolve to the same directory already specified by the evaluation configuration and checkpoint metadata. A relative CLI assertion resolves from the current working directory. Configuration paths resolve from the YAML's directory; a relative dataset path stored inside the checkpoint resolves from the checkpoint's directory. Absolute paths avoid ambiguity. A mismatch is an error; the tool does not silently choose another dataset.

### Exact array and class contract

| Input | Required contract |
|---|---|
| `X_test.npy` | A nonempty real integer/floating array of exact shape `(N, L)`. Every element must be finite and equal to `-1`, `0`, or `1`. Boolean/complex/object arrays, NaN/infinity, other values, and three-dimensional arrays are rejected; no automatic squeezing is performed. |
| `y_test.npy` | An integer array of exact shape `(N,)`, with the same nonzero `N`. Every class index is in `0..num_classes-1`. Boolean/fractional/float labels and out-of-range labels are rejected. |
| Sequence width | `L` must equal both `dataset.seq_len` and `model.seq_len`, and agree with the checkpoint. The supported full width is at most 5,000. |
| Class mapping | You supply the same integer class mapping used by the checkpoint. No domain-name mapping, label encoder, joblib file, or implicit relabeling is loaded. Shape/range validation cannot prove that your semantic class mapping is correct. |

NumPy loading uses `allow_pickle=False`. Inputs are read; they are not transformed in place or rewritten.

### Model and checkpoint contract

Only `onionfinger.model.TransformerFingerprintingModel` is supported. Its configuration must explicitly name `transformer` and include `num_classes`, `seq_len`, `d_model`, `nhead`, `num_layers`, `transformer_dropout`, and `subsample_seq_len`. Use the values that actually produced your weights. The implementation's constructor uses `dropout` for the configuration field `transformer_dropout`; positional encoding uses the existing default `max_seq_len=5000`.

`d_model` must be positive and even, divisible by positive `nhead`; `num_layers` and `num_classes` must be positive integers. `transformer_dropout` must be finite in `0..1`. The evaluation configuration and checkpoint model metadata must agree. State-dictionary tensors must be finite float32 values with the exact keys and shapes of the existing architecture; they are loaded onto CPU.

`subsample_seq_len` is a positive integer no greater than `seq_len`. The input stride is `floor(seq_len / subsample_seq_len)`. The effective width is `ceil(seq_len / stride)`, which can exceed the requested target when widths do not divide evenly. Set the target equal to `seq_len` for stride 1. Apply the same preprocessing/class mapping used with your checkpoint; the tool cannot infer it from tensor weights.

Export from a model you already own and trust. This example assumes `model` is your existing compatible instance; it does not train or obtain weights:

```python
from pathlib import Path
import torch
from onionfinger.model import TransformerFingerprintingModel

assert isinstance(model, TransformerFingerprintingModel)
model.cpu().float()

# Replace these example settings with the exact settings of your model.
model_settings = {
    "name": "transformer", "num_classes": 3, "seq_len": 128,
    "d_model": 32, "nhead": 4, "num_layers": 2,
    "transformer_dropout": 0.0, "subsample_seq_len": 64,
}
dataset_settings = {
    "format": "numpy", "data_dir": str(Path("my-test-data").resolve()),
    "seq_len": 128, "batch_size": 8,
}
torch.save({
    "model_state_dict": model.state_dict(),
    "config": {"model": model_settings, "dataset": dataset_settings},
}, "my-checkpoint.pt")
```

The checkpoint is a dictionary containing `model_state_dict` and `config` with model/dataset metadata. An optional Boolean `demonstration_only` marks synthetic/random-weight checkpoints. Extra epoch/training/optimizer metadata is ignored; it does not select another execution path. A non-null `label_encoder_path` is rejected. Evaluation `batch_size` is a positive integer runtime choice and may differ from the checkpoint's recorded training batch size. Do not export a serialized model object or substitute an incompatible checkpoint.

### Supported transformation

Baseline is always evaluated. The only optional transformation is `front_padding`, configured as in the example YAML. `pad_length` is an integer from `0` through `L`; `pad_value` is an integer in `{-1, 0, 1}`. Front padding prepends those values, then crops the array back to width `L`; stride subsampling follows. Unknown transformations and unsupported parameters are errors.

This is an array operation. It is not a traffic generator or an implemented network defense, and added positions are not a measured bandwidth or latency cost.

## Results and interpretation

Both reports use schema 1.0. Selected fields in a demonstration result look like this; metric/provenance details are omitted from this abbreviated shape:

```json
{
  "schema_version": "1.0",
  "tool": {"name": "onionfinger-eval", "version": "0.1.0"},
  "device": "cpu",
  "demonstration_only": true,
  "model_name": "transformer",
  "results": [{"transform": "baseline"}, {"transform": "front_padding"}]
}
```

The complete JSON records trace count, original/effective width, stride and each row's parameters, correct/total counts, accuracy, loss, accuracy drop in percentage points, and mean added positions before cropping. It also records SHA-256 identities for toolkit Python code (including entry points), configuration, checkpoint and both input arrays, with the Python/NumPy/PyTorch/PyYAML environment. Preserve these identities with any result you share.

Accuracy is the fraction of supplied labels predicted correctly. Loss is mean cross-entropy. Accuracy drop is `100 * (baseline_accuracy - transformed_accuracy)`, in **percentage points**; a negative drop means higher measured accuracy after transformation. These metrics describe this fixed model and supplied test set. They do not establish privacy, anonymity, deployment robustness, general defense effectiveness, or historical reproduction.

Existing results are not overwritten. Missing or invalid inputs and conflicting configurations fail explicitly. Use a new output directory rather than deleting results to force a rerun.

## Trust boundary and limitations

Use only checkpoints and configuration from a source you trust. Checkpoints load on CPU with `torch.load(..., weights_only=True)` and strict state-dictionary matching. Restricted unpickling reduces what can be deserialized; it is **not an arbitrary-file sandbox or a guarantee that hostile checkpoints are safe**. This workflow does not expose Rimmer, joblib, object-array or other legacy deserialization paths.

The toolkit has no training, automatic checkpoint conversion, adaptive/open-world evaluation or independent check of your labeling/preprocessing choices. Transformer attention has quadratic sequence cost; even valid large inputs can exhaust local resources. The synthetic smoke verifies mechanics, not practical usability for every research dataset or independent human adoption.

## Core verification

Tests create only new numeric fixtures and untrained checkpoints. They cover the real CLI, CPU enforcement, input/checkpoint rejection, independent metric and prefix checks, schema/provenance and preservation of existing outputs. Fixture byte repeatability is verified within the tested environment and pinned versions; it is not a scientific reproducibility claim.

On macOS, `requirements-dev.txt` includes `requirements-cpu.txt` and matches the installed `torch==2.12.0` wheel:

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

On the verified Ubuntu configuration, do not install `requirements-dev.txt`. That file requests `torch==2.12.0` and can replace the CPU wheel. Install only its additional test dependency, `jsonschema==4.26.0`. This is the separate install the Ubuntu run used, and all 17 tests passed in one `unittest` process:

```sh
python -m pip install --only-binary=:all: "jsonschema==4.26.0"
python -m unittest discover -s tests -v
```

## License and source identity

The source is distributed under the [MIT License](LICENSE), retaining the existing notice. User datasets/checkpoints retain their own terms. [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) records the exact exported source slice and release identity.
