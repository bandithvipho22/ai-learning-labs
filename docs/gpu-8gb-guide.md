# Training on an 8 GB GPU

The course targets **one GPU with 8 GB of memory**. A run is healthy when its
peak allocated memory stays at or below **6.5 GB**, leaving about 1.5 GB for the
operating system, the display and other applications.

Every training script writes `outputs/<run_name>/run_summary.json` with
`peak_memory_gb`, `batch_size`, `image_size`, `device` and the final metrics.
Check that file after a run; Do not trust a screenshot of a terminal.

## The four levers

| Lever | Effect on memory | Typical setting |
|---|---|---|
| Image size | Quadratic: 224 → 160 roughly halves activation memory | 224 for transfer learning, 160 for experiments |
| Batch size | Linear in activations | 32, halved automatically on OOM |
| Model size | Linear in weights and gradients | SmallCNN, ResNet-18, MobileNetV3-Small, EfficientNet-B0 |
| Precision | Roughly halves activation memory | `torch.autocast` + `GradScaler` on CUDA |

## Mixed precision

```python
from torch.amp import GradScaler, autocast

scaler = GradScaler("cuda", enabled=device.type == "cuda")
for images, labels in loader:
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad(set_to_none=True)
    with autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits = model(images)
        loss = criterion(logits, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

Notes:

- The current API lives in `torch.amp`; `torch.cuda.amp` is the older location.
  Both behave the same, but new code should use `torch.amp`.
- Prefer `bfloat16` when `torch.cuda.is_bf16_supported()` is true (Ampere and
  newer); otherwise `float16` with a gradient scaler.
- Mixed precision changes numerics slightly. Accuracy should be within noise of a
  full-precision run, not worse by several points.

## Batch size back-off and gradient accumulation

If a batch does not fit, the shared helper catches the CUDA out-of-memory error,
empties the cache and halves the batch:

```python
from labkit import auto_batch_size

batch_size, _ = auto_batch_size(lambda size: train_one_step(size), start=32, min_batch=1)
```

To keep the same effective batch after shrinking the micro-batch, accumulate:

```python
from labkit import gradient_accumulation_steps

steps = gradient_accumulation_steps(effective_batch=32, micro_batch=8)  # 4
loss = loss / steps
loss.backward()
if (batch_index + 1) % steps == 0:
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

## Simulating an 8 GB card on a larger GPU

```bash
python -m cnnlab.cli train --config configs/resnet18_finetune.yaml --simulate-8gb
```

This calls `torch.cuda.set_per_process_memory_fraction(8 / total_memory)`. If your
card is smaller than 8 GB, the fraction is clamped to 1.0 and a warning is
logged — a 6 GB card cannot be made larger. Test the real limit on the smallest
card you have.

## Reading `nvidia-smi`

```text
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 550.54    Driver Version: 550.54    CUDA Version: 12.4           |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA RTX 1000...  Off  | 00000000:01:00.0 Off |                  N/A |
| N/A   62C    P0    38W /  60W |   2145MiB /  6141MiB |     74%      Default |
+-------------------------------+----------------------+----------------------+
```

- **Memory-Usage**: the second number is total memory. The first is everything
  using the GPU, including the desktop.
- **GPU-Util**: near 0% during training usually means the data loader is the
  bottleneck, not the GPU.
- Watch it live with `nvidia-smi -l 2` (refresh every 2 seconds).

## When you run out of memory

1. Close other GPU users (browser, games, other notebooks).
2. Lower the image size: `--image-size 160`.
3. Lower the batch size: `--batch-size 16`, then use gradient accumulation.
4. Freeze more of the backbone in transfer learning.
5. Choose the smaller model: MobileNetV3-Small instead of ResNet-18.
6. Restart the kernel. Python does not always return freed GPU memory to the
   driver.
7. Check `run_summary.json` to confirm the fix instead of guessing.

## What not to do

- Do not raise the batch size until the card is full. Leaving 1.5 GB free avoids
  intermittent failures when Windows or the display asks for memory.
- Do not benchmark with the first epoch only; some memory peaks appear during
  validation or when saving a checkpoint.
- Do not compare timings across machines without noting the GPU model, driver and
  PyTorch version.


## Windows laptops with two GPUs

Many laptops expose an **Intel integrated GPU** and an **NVIDIA GPU**. Task
Manager lists both, but they are not interchangeable:

- CUDA runs only on the NVIDIA GPU.
- PyTorch cannot combine an Intel iGPU and an NVIDIA GPU in one training job.
- The Intel GPU usually drives the laptop display and saves battery.
- `nvidia-smi` showing `0 MiB` while idle is normal; it is not proof of failure.

Confirm which GPU CUDA sees:

```powershell
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Expected: one `NVIDIA RTX 1000 Ada Generation Laptop GPU`. That is the only
device `cuda:0` refers to.

### Route Python to the NVIDIA GPU

Windows can prefer the integrated GPU for an executable. Force the project
interpreter to high performance:

1. **Settings ? System ? Display ? Graphics ? Add desktop app**, choose
   `labs\.venv\Scripts\python.exe`, then **Options ? High performance**.
2. **NVIDIA Control Panel ? Manage 3D settings ? Program Settings**, add
   `python.exe`, select **High-performance NVIDIA processor**.
3. Keep the laptop plugged in and use the performance power plan.

Do not disable the Intel GPU: the internal display may be wired to it. Keep both
enabled and simply let CUDA use NVIDIA.

### Read the right Task Manager graph

Task Manager's **GPU 0 / GPU 1 ? 3D** graph is a rendering metric. CUDA training
appears under **Compute_0** (switch the graph), or use:

```powershell
nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv -l 1
```

A tiny MLP may still show low utilization because the model is small and the
data loader runs on the CPU. The proof is `Device : cuda` in the lab and
`"device": "cuda"` in `run_summary.json`.

### Multiple GPUs for training

This course targets one GPU. To split training across GPUs you need two or more
**CUDA** GPUs and a larger model/batch; an Intel iGPU cannot participate.
`DataParallel`/`DistributedDataParallel` would add overhead and memory pressure
on a 6 GB card, so the labs deliberately use one device.
