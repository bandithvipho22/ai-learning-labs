# Module 6 — Convolutional Neural Networks & Transfer Learning

Build, inspect, train, and tune convolutional neural networks in PyTorch—from
tensors and GPU benchmarking through backpropagation, activations, optimizers,
transfer learning, and systematic diagnostics (`cnnlab` package + seven notebooks).

## Learning Objectives

- Verify PyTorch tensor devices, catch common runtime errors, benchmark CPU vs. CUDA (`fp32` / `bf16`), and parse JSON APIs with offline fallback.
- Count parameters in MLPs and `SmallCNN`, implement the explicit 4-step PyTorch training loop, and verify autograd chain-rule gradients against finite differences.
- Compare activations, label smoothing, optimizers (`SGD`, `Momentum`, `Adam`, `AdamW`), and logarithmic learning-rate sweeps.
- Run a 16-image overfit sanity check, train `SmallCNN` with mixed precision, and visualise learned filters and feature maps.
- Benchmark frozen and selectively fine-tuned pretrained `ResNet-18` against from-scratch `SmallCNN`, measure multi-seed variance, diagnose learning curves, and tune hyperparameters.

## Labs Included

1. **Lab 6.1 — Environment, GPU & APIs:** [`labs/lab_6_1_environment_api.ipynb`](labs/lab_6_1_environment_api.ipynb) — Hardware checks, beginner tensor errors, CPU/GPU matmul timing, and offline JSON parsing.
2. **Lab 6.2 — Architecture & Learning Loop:** [`labs/lab_6_2_architecture_learning_process.ipynb`](labs/lab_6_2_architecture_learning_process.ipynb) — Parameter counting (`MLP` & `SmallCNN`), explicit 4-step loop, and safe checkpoint reload.
3. **Lab 6.3 — Forward & Backprop:** [`labs/lab_6_3_forward_backprop.ipynb`](labs/lab_6_3_forward_backprop.ipynb) — Hand-checked forward/backward pass, finite differences, LR stability, and the missing-`zero_grad()` bug.
4. **Lab 6.4 — Activations, Losses & Optimisers:** [`labs/lab_6_4_losses_activations_optimizers.ipynb`](labs/lab_6_4_losses_activations_optimizers.ipynb) — Activation comparison, per-layer gradient norms, label smoothing, optimizers, and LR sweep.
5. **Lab 6.5 — Build & Train `SmallCNN`:** [`labs/lab_6_5_build_train_cnn.ipynb`](labs/lab_6_5_build_train_cnn.ipynb) — Block shape audit, 16-image sanity check, GPU training, and first-layer filter/feature maps.
6. **Lab 6.6 — Transfer Learning:** [`labs/lab_6_6_transfer_learning.ipynb`](labs/lab_6_6_transfer_learning.ipynb) — `SmallCNN` vs. frozen `ResNet-18` vs. selectively fine-tuned `ResNet-18` (`layer4`).
7. **Lab 6.7 — Diagnostics & Tuning:** [`labs/lab_6_7_training_tuning.ipynb`](labs/lab_6_7_training_tuning.ipynb) — Underfitting/overfitting curve diagnosis, 3-seed variance, and random search tuning.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_06_cnn_transfer_learning/`:

```bash
make test
make lint
```

All labs run offline by default using synthetic image datasets and [`configs/sample_api_response.json`](configs/sample_api_response.json); full CIFAR-10 and pretrained ImageNet runs can be enabled inside each notebook config (see [`docs/DATA.md`](docs/DATA.md)).
