# Module 6 — Developing Deep Learning Models with Python

Build, train, inspect, transfer and tune image classifiers with PyTorch, on one
8 GB GPU or a plain CPU laptop.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

---

## 2. What you will learn

- **6.1** Set up the stack, move tensors between CPU and GPU, time work, read
  the errors PyTorch raises, and call a JSON API with timeout, retries and an
  offline fallback.
- **6.2** Write a network as `nn.Module`, count parameters by hand, and run the
  four-step loop: forward, loss, backward, update. Meet the reusable engine.
- **6.3** Verify a forward pass by hand, derive gradients with the chain rule,
  check autograd, and see why `zero_grad` matters.
- **6.4** Choose activations, losses and optimisers from evidence: ReLU versus
  tanh/sigmoid, cross-entropy versus label smoothing, SGD versus Adam, and a
  learning-rate sweep.
- **6.5** Build the handbook SmallCNN, print every shape, train with
  augmentation, overfit 16 images as a sanity check, and visualise filters.
- **6.6** Use current torchvision weights, freeze a ResNet-18 backbone, unfreeze
  `layer4` with a smaller learning rate, and compare with SmallCNN and
  MobileNetV3-Small.
- **6.7** Read learning curves, use `ReduceLROnPlateau`, early stopping, best
  checkpoints, seeded random search and mean ± standard deviation over seeds.

## 3. Prerequisites and hardware

- Python 3.10+ (tested with 3.13), PyTorch 2.3+ and torchvision 0.18+.
- No GPU required. Every training script has a `--smoke` mode on synthetic
  images. A GPU makes the full runs practical.
- **8 GB contract:** full training paths target peak allocated GPU memory at or
  below **6.5 GB**. They use 224-pixel images for transfer learning, 160 for the
  small CNN, batch 32, CUDA mixed precision, out-of-memory batch back-off and
  gradient accumulation. CPU fallback is automatic.
- Read [`../../docs/gpu-8gb-guide.md`](../../docs/gpu-8gb-guide.md) before a long
  run.

## 4. Quick start (5 commands)

```bash
cd labs/module_06_cnn_transfer_learning
uv sync --all-packages
uv run python -m cnnlab.cli smoke
```

Then run the first hands-on lab:

```bash
uv run python labs/lab_6_1_environment_api/environment_api.py
```

Windows PowerShell without `make`:

```powershell
cd labs\module_06_cnn_transfer_learning
uv sync --all-packages
uv run python -m cnnlab.cli smoke
```

`pyproject.toml` declares the dependencies and the local `labkit` workspace package, so
`uv run python -m cnnlab.cli` works from the module folder. If you prefer not to install
the package, run `$env:PYTHONPATH="src"` (PowerShell) or
`set PYTHONPATH=src` (cmd) first.

## 5. Project structure

```text
module_06_cnn_transfer_learning/
├── README.md                  # this file
├── Makefile                   # setup, smoke, test, lint, run-all, clean
├── pyproject.toml             # installable src-layout package
├── configs/                   # five experiment YAMLs + offline API sample
│   ├── smoke.yaml             # synthetic CPU run, no downloads
│   ├── small_cnn.yaml         # handbook CNN on CIFAR-10
│   ├── resnet18_feature_extraction.yaml
│   ├── resnet18_finetune.yaml
│   ├── mobilenetv3_small.yaml
│   └── sample_api_response.json
├── docs/DATA.md               # sources, licences and citations
├── data/.gitkeep              # downloads live here (ignored)
├── outputs/.gitkeep           # runs and figures (ignored)
├── src/cnnlab/
│   ├── config.py              # typed YAML config + validation
│   ├── data.py                # synthetic, CIFAR-10, ImageFolder loaders
│   ├── backprop.py            # scalar/vector forward & finite-difference helpers
│   ├── models.py              # SmallCNN, ResNet-18, MobileNetV3, transforms
│   ├── engine.py              # epoch loop, evaluate, AMP, fit, checkpoints
│   ├── train.py               # end-to-end run + run_summary.json
│   ├── transfer.py            # scratch vs frozen vs fine-tuned comparison
│   ├── tune.py                # random search, seed variance, diagnosis
│   ├── viz.py                 # curves, filters, maps, comparisons, demo curves
│   └── cli.py                 # train, smoke, tune, diagnose
├── labs/
│   ├── lab_6_1_environment_api/
│   ├── lab_6_2_architecture_learning_process/
│   ├── lab_6_3_forward_backprop/
│   ├── lab_6_4_losses_activations_optimizers/
│   ├── lab_6_5_build_train_cnn/
│   ├── lab_6_6_transfer_learning/
│   ├── lab_6_7_training_tuning/
│   └── run_all_labs.py        # all fast lab steps in order
└── tests/                     # fast CPU tests with synthetic data
```

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time GPU / CPU | Peak GPU memory |
|---|---|---|---|---|---|
| 6.1 | `Hybrid` (`api_client.py` `.py`) | Environment and API | `uv run python labs/lab_6_1_environment_api/environment_api.py` & `labs/lab_6_1_environment_api/notebooks/tensors_and_gpu_benchmark.ipynb` (`api_client.py` standalone) | <1 min / <1 min | none |
| 6.2 | `Hybrid` | Architecture and loop | `uv run python labs/lab_6_2_architecture_learning_process/architecture.py --smoke` & `labs/lab_6_2_architecture_learning_process/notebooks/architecture_and_training_loop.ipynb` | <1 min / <1 min | <0.5 GB |
| 6.3 | `Hybrid` | Forward and backward | `uv run python labs/lab_6_3_forward_backprop/forward_backprop.py` & `labs/lab_6_3_forward_backprop/notebooks/forward_and_backprop.ipynb` | seconds / seconds | none |
| 6.4 | `Hybrid` | Losses and optimisers | `uv run python labs/lab_6_4_losses_activations_optimizers/experiments.py --smoke` & `labs/lab_6_4_losses_activations_optimizers/notebooks/activations_losses_optimizers.ipynb` | 2 min / 5 min | <1 GB |
| 6.5 | `Hybrid` | Build and train CNN | `uv run python labs/lab_6_5_build_train_cnn/train_smallcnn.py --smoke` & `labs/lab_6_5_build_train_cnn/notebooks/build_and_train_smallcnn.ipynb` | 2 min / 5 min | <1.5 GB |
| 6.6 | `Hybrid` | Transfer learning | `uv run python labs/lab_6_6_transfer_learning/compare_models.py --smoke` & `labs/lab_6_6_transfer_learning/notebooks/transfer_learning_comparison.ipynb` | 3 min / 8 min | <2.5 GB at 224 px, batch 32 |
| 6.7 | `Hybrid` | Tuning | `uv run python labs/lab_6_7_training_tuning/tune_experiment.py --smoke` & `labs/lab_6_7_training_tuning/notebooks/learning_curve_diagnosis.ipynb` | 5 min / 15 min | <1.5 GB |

Times are for the synthetic or tiny-subset commands shown. Full CIFAR-10 runs are
much longer on CPU. The 8 GB budget applies to the default 224-pixel transfer
configs; smoke runs are far below it.

## 7. Step-by-step instructions per lab

### 6.1 Environment and API

Run `environment_api.py`. Read the version table and the device line. On a CUDA
machine compare the CPU/GPU timings and the speed-up. The three caught errors are
the most common first-day mistakes. Then run `api_client.py --offline`; it reads
`configs/sample_api_response.json`. With internet, omit `--offline` to try the
live call. Output: `outputs/lab_6_1/benchmark.json`. Optional secrets go in
`.env` (copy `.env.example`); `python-dotenv` is optional.

### 6.2 Architecture and the learning process

Run with `--smoke`. Confirm the 393,602-parameter handbook network, watch the
explicit four-step loop drive a fixed batch's loss down, then inspect the engine
run: `outputs/lab_6_2/run/history.csv`, `best.pt`, `learning_curves.png`,
`run_summary.json`. The checkpoint reload prints the same prediction before and
after loading.

### 6.3 Forward and backward

Run `forward_backprop.py`. Check the hand values, the `-24` gradient, the manual
versus automatic versus numerical gradient table, the three learning-rate paths
in `outputs/lab_6_3/gradient_descent.png`, and the `zero_grad` demonstration.
The `lr=0.5` curve diverges; that is the point.

### 6.4 Losses, activations and optimisers

Run `--smoke` first. The dashboard has four panels: activation training loss,
per-layer gradient norms, optimiser validation loss, and the learning-rate
sweep. `results.csv` stores every epoch, not only the final number. The full run
uses a CIFAR-10 subset and downloads it once.

### 6.5 Build and train the CNN

Run `--smoke`. The shape printer shows the three pooling stages. Training writes
the usual run folder; the script then reloads `best.pt` to draw the 16 first-layer
filters and one image's feature maps, and runs the 16-image overfit sanity check.
If the overfit loss does not fall, check labels and shapes before blaming the
data. Figures: `outputs/lab_6_5/first_layer_filters.png`,
`feature_maps.png`, `overfit_16_images.png`.

### 6.6 Transfer learning

Run `--smoke` to verify the code path without downloads. The full command
`--include-mobilenet` downloads ImageNet weights once and CIFAR-10 once. The
ResNet-18 row is a two-stage story: first a frozen backbone, then `layer4`
unfrozen at `1e-4` while the head uses `1e-3`. Read the comparison table:
accuracy, trainable parameters and time tell different parts of the trade-off.
The fine-tuned row's time includes both stages. Chart:
`outputs/lab_6_6/comparison.png`.

### 6.7 Training and tuning

Run the three scripts. `tune_experiment.py` writes eight trials to
`outputs/lab_6_7/tuning/experiments.csv`, then retrains the winner with
`ReduceLROnPlateau` and early stopping. `seed_variance.py` reports mean ± std
over three seeds. `diagnose_curves.py` labels the three textbook curve shapes and
your real run, and prints advice for each.

## 8. Configuration

All experiments are YAML files with three sections. Important keys:

| Section | Key | Meaning |
|---|---|---|
| `data` | `source` | `synthetic`, `cifar10` or `imagefolder` |
| | `root` | dataset folder (downloads go here) |
| | `image_size` | 224 by default, 160 for quick experiments, 32 for smoke |
| | `per_class` | cap images per class for a balanced subset |
| | `download` | allow CIFAR-10 download; `false` in smoke and tests |
| | `num_workers` | `null` means 0 on Windows, `min(4, cpu)` elsewhere |
| `model` | `name` | `small_cnn`, `resnet18`, `mobilenet_v3_small` |
| | `pretrained` | load ImageNet weights |
| | `freeze_backbone` | feature extraction mode |
| | `unfreeze_layer4` | fine-tune the last block |
| | `dropout` | classifier dropout |
| `train` | `epochs`, `batch_size`, `lr` | core schedule |
| | `backbone_lr` | smaller rate for pretrained layers |
| | `optimizer` | `sgd`, `adam`, `adamw` |
| | `weight_decay`, `label_smoothing` | regularisation |
| | `scheduler` | `none`, `plateau`, `cosine` |
| | `early_stopping_patience` | stop after this many bad epochs; 0 disables |
| | `amp` | CUDA mixed precision (ignored on CPU) |
| | `auto_batch` | probe and halve batch size on CUDA OOM |
| | `max_steps` | cap micro-batches per epoch (smoke) |

Unknown keys are rejected, so a typo such as `learning_rate` fails immediately.
Use `--epochs`, `--batch-size`, `--image-size`, `--run-name` and `--output-dir`
for temporary overrides without editing YAML.

### Commands and outputs

```bash
uv run python -m cnnlab.cli smoke
uv run python -m cnnlab.cli train --config configs/resnet18_finetune.yaml --smoke
uv run python -m cnnlab.cli train --config configs/resnet18_finetune.yaml --simulate-8gb
uv run python -m cnnlab.cli tune --config configs/small_cnn.yaml --trials 8 --smoke
uv run python -m cnnlab.cli diagnose --run outputs/smoke
```

Every training run writes `outputs/<run_name>/`:

- `run_summary.json` — device, GPU name, peak memory, batch size, image size,
  epochs, seconds, metrics, config, git commit, trainable parameters and the
  micro-batch/accumulation split.
- `history.csv`, `learning_curves.png`, `confusion_matrix.png`.
- `best.pt` (best validation epoch) and `final.pt` (last epoch).

Check `peak_memory_gb` after a GPU run. A number above 6.5 GB means lower the
image size, the batch size, or freeze more layers.

Make targets and Windows equivalents:

| Make | Windows PowerShell |
|---|---|
| `make setup` | `uv sync --all-packages` |
| `make check-env` | `python -c "import torch; from labkit import describe_hardware; print(describe_hardware())"` |
| `make smoke` | `uv run python -m cnnlab.cli smoke` |
| `make test` | `uv run python -m pytest tests -q` |
| `make lint` | `uv run python -m ruff check .` then `uv run python -m ruff format --check .` |
| `make clean` | remove `outputs`, `.pytest_cache`, `.ruff_cache` by hand |

## 9. Troubleshooting

- **CUDA out of memory.** Use `--simulate-8gb` on a larger card, lower
  `--image-size 160`, lower `--batch-size 16`, or choose MobileNetV3-Small.
  `auto_batch` halves the micro-batch automatically and gradient accumulation
  keeps the effective batch. Restart the process if memory stays reserved.
- **Windows worker freeze.** Keep `num_workers: 0` or `null` (the default on
  Windows). Every entry point has an `if __name__ == "__main__":` guard.
- **Slow download.** CIFAR-10 is about 170 MB and ImageNet weights are about
  45 MB for ResNet-18. Download once; later runs reuse `data/` and the torch
  cache. Use `--smoke` while offline.
- **CUDA missing.** `torch.cuda.is_available()` is false with a CPU wheel. That
  is expected; install the build for your driver from
  <https://pytorch.org/get-started/locally/>.
- **Wrong PyTorch build.** `python -c "import torch; print(torch.__version__, torch.version.cuda)"`
  shows `+cpu` for a CPU wheel. Reinstall the matching CUDA wheel if needed.
- **Test accuracy is chance in smoke mode.** Smoke runs take one or two steps on
  a tiny synthetic set. They prove the code path, not model quality.
- More help: [`../../docs/troubleshooting.md`](../../docs/troubleshooting.md).

## 10. Exercises

1. **Easy:** change `configs/smoke.yaml` to four classes and run the CLI smoke.
   What changes in the confusion matrix?
2. **Medium:** add a `cosine` versus `plateau` scheduler comparison to Lab 6.7
   and report validation curves and final accuracy.
3. **Medium/hard:** implement a `--freeze-epochs N` option that trains the head
   with the backbone frozen for N epochs, then unfreezes `layer4` and switches
   to discriminative learning rates in one run. Compare with two separate runs.
4. **Hard:** add MixUp or CutMix to the training transform and measure whether
   it helps the validation gap on the 16-image overfit test.
5. **Challenge:** expose `evaluate` as a CLI verb that loads `best.pt` and prints
   per-class precision and recall. Keep the test evaluation to one call.

## 11. Key ideas recap

- The learning loop is **forward → loss → backward → update**. Backprop computes
  gradients; the optimiser moves weights.
- Activations add bends, cross-entropy measures class error, and the learning
  rate controls step size.
- A CNN stacks convolution, ReLU and pooling to learn edges, then textures, then
  objects with few weights.
- Transfer learning keeps the pretrained eyes and trains a new decision. Freeze
  first; unfreeze the last block with a smaller learning rate if needed.
- Tune on validation data, keep the best checkpoint, report mean and spread over
  seeds, and touch the test set once.

Next: [Module 7 — Deep Learning Model Evaluation](../module_07_evaluation/).

## Interactive Notebooks & Execution Formats

`cnnlab.engine` automatically uses hardware-checked mixed precision (`bf16` on NVIDIA RTX Ada/Ampere+ GPUs, `fp16` + `GradScaler` on older CUDA cards, `fp32` on CPU).

| Lab | Format | Notebook / Entry Point | Rationale |
|---|---|---|---|
| 6.1 Environment & API client | `api_client`: Script · `environment_api`: **Hybrid** | [`labs/lab_6_1_environment_api/notebooks/tensors_and_gpu_benchmark.ipynb`](labs/lab_6_1_environment_api/notebooks/tensors_and_gpu_benchmark.ipynb) + `environment_api.py`, `api_client.py` | Interactive CPU vs RTX GPU timing & HTTP client |
| 6.2 Architecture & loop | **Hybrid** | [`labs/lab_6_2_architecture_learning_process/notebooks/architecture_and_training_loop.ipynb`](labs/lab_6_2_architecture_learning_process/notebooks/architecture_and_training_loop.ipynb) + `architecture.py` | Explicit 4-step PyTorch loop & parameter table |
| 6.3 Forward & backprop | **Hybrid** | [`labs/lab_6_3_forward_backprop/notebooks/forward_and_backprop.ipynb`](labs/lab_6_3_forward_backprop/notebooks/forward_and_backprop.ipynb) + `forward_backprop.py` | Step-by-step gradient checks & `zero_grad()` visualisation |
| 6.4 Losses, activations & optimisers | **Hybrid** | [`labs/lab_6_4_losses_activations_optimizers/notebooks/activations_losses_optimizers.ipynb`](labs/lab_6_4_losses_activations_optimizers/notebooks/activations_losses_optimizers.ipynb) + `experiments.py` | Interactive GPU micro-benchmarks & LR sweep |
| 6.5 Build & train `SmallCNN` | **Hybrid** | [`labs/lab_6_5_build_train_cnn/notebooks/build_and_train_smallcnn.ipynb`](labs/lab_6_5_build_train_cnn/notebooks/build_and_train_smallcnn.ipynb) + `train_smallcnn.py` | Block shapes, 16-image sanity check, GPU training & filter maps |
| 6.6 Transfer learning | **Hybrid** | [`labs/lab_6_6_transfer_learning/notebooks/transfer_learning_comparison.ipynb`](labs/lab_6_6_transfer_learning/notebooks/transfer_learning_comparison.ipynb) + `compare_models.py` | SmallCNN vs frozen/fine-tuned ResNet-18 comparison |
| 6.7 Training & tuning | `diagnose_curves`: **Hybrid** · `seed_variance`/`tune`: Script | [`labs/lab_6_7_training_tuning/notebooks/learning_curve_diagnosis.ipynb`](labs/lab_6_7_training_tuning/notebooks/learning_curve_diagnosis.ipynb) + `tune_experiment.py`, `seed_variance.py`, `diagnose_curves.py` | Curve diagnosis notebook + multi-trial CLI sweeps |

## 12. License and credits

Code is MIT licensed. CIFAR-10, Oxford-IIIT Pet, ImageNet weights and httpbin keep
their own terms; see [`docs/DATA.md`](docs/DATA.md) and
[`../../docs/LICENSE`](../../docs/LICENSE). The course structure follows the *AI Models with
Python Lessons Handbook*, Module 6.
