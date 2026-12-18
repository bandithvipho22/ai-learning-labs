# Lab 2.2 — Neural network components

**Handbook:** Module 2, Lesson 2.2 (Neural networks: architecture and
components). **Time:** 30–40 minutes.

One neuron is a weighted sum, a bias and an activation. A network is layers of
those. This lab checks the handbook arithmetic in code, compares a NumPy forward
pass with PyTorch, counts parameters layer by layer, trains a small MLP, and
draws the network.

## Notebook (recommended for tracing)

Open `notebooks/neurons_and_networks.ipynb` in VS Code or Jupyter and select
`labs/.venv`. It walks from one neuron to the NumPy/PyTorch comparison, the
parameter table and a GPU training run, with inline plots.

## Run

```bash
uv run python labs/lab_2_2_neural_network_components/neuron.py
uv run python labs/lab_2_2_neural_network_components/network.py --device cuda
```

From `labs/module_02_dl_fundamentals`. Both finish in seconds on GPU or CPU and write non-overwriting experiment folders under `outputs/lab_2_2/experiment_YYYYMMDD_HHMMSS_*/` (or pass `--out DIR` for a fixed path).

## Part 1 — one neuron

`neuron.py` reproduces the handbook example:

```text
inputs  = [0.5, 0.8]
weights = [0.4, 0.9]
bias    = 0.1
z       = 0.5*0.4 + 0.8*0.9 + 0.1 = 1.02
ReLU(z) = 1.02
```

It then shows a negative sum clipped to zero and saves
`outputs/lab_2_2/activations.png` with ReLU, sigmoid and tanh side by side.
ReLU keeps positive values and clips negatives; sigmoid squashes to (0, 1);
tanh squashes to (-1, 1). Without a non-linear bend, stacking layers would still
be one big linear function.

## Part 2 — a network

`network.py` performs four checks:

1. **NumPy equals PyTorch.** A `NumpyMLP(4, 6, 6, 3)` forward pass is compared
   with the same weights copied into `torch.nn.Sequential`. The maximum absolute
   difference is around `1e-8`.
2. **Parameters per layer.** A `32×32×3 → 256 → 128 → 5` MLP prints every layer
   that owns weights. Expected totals:
   - layer 1: `3*32*32*256 + 256 = 786,688`
   - layer 2: `256*128 + 128 = 32,896`
   - output: `128*5 + 5 = 645`
   - total: **820,229**
3. **A short training run.** Two epochs on synthetic images, with train/val loss
   and accuracy printed. `outputs/lab_2_2/run_summary.json` records device,
   batch size, image size, epochs, seconds, metrics and git commit.
4. **A diagram to scale.** `outputs/lab_2_2/network.png` shows an example
   `16 → 12 → 8 → 5` network; taller layers really have more nodes.

Expected terminal fragment:

```text
Maximum absolute difference: 2.59e-08
Forward passes agree: True
...
Total parameters: 820,229
device=cpu, seconds=0.07, val_acc=60.0%
```

## Why this matters

Every PyTorch model is still this arithmetic, with autograd computing the
gradients. Seeing the NumPy version makes `nn.Linear`, `nn.ReLU` and
`loss.backward()` less magical. The parameter table is also how you check an
8 GB budget before training.

## Exercises

1. **Easy — another neuron.** Compute inputs `(1, 2)`, weights `(0.5, -0.25)`,
   bias `0.1` by hand, then check it with `forward_neuron`. What does ReLU
   return?
2. **Medium — count first.** For layers `4 → 6 → 6 → 3`, calculate weights and
   biases on paper, then build the model and compare with
   `count_parameters`. The answer is 96.
3. **Hard — remove the bend.** Set the activation to `"identity"` in
   `NumpyMLP` and show that two layers collapse into one linear map. Explain in
   two sentences why the network can no longer separate a curved boundary.
