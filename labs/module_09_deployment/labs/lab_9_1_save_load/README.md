# Lab 9.1 - Saving and loading trained models

**Handbook:** Module 9, Lesson 9.1 (1 hour).

## Purpose

Export a trained model as a `state_dict` plus a metadata contract, then rebuild
the same architecture in a fresh process and prove the predictions are
identical. Practice safe loading with `weights_only=True`. ONNX export is
optional.

## Run

From the module root:

```bash
uv run python labs/lab_9_1_save_load/train_for_api.py --smoke
uv run python labs/lab_9_1_save_load/inspect_checkpoint.py --model-dir outputs/smoke_model
uv run python labs/lab_9_1_save_load/onnx_export.py --model-dir outputs/smoke_model
```

Full training (downloads Oxford-IIIT Pet, needs internet):

```bash
uv run python labs/lab_9_1_save_load/train_for_api.py --download
```

## What you should see

- `outputs/smoke_model/model.pt` - weights only, 23 tensors for SmallCNN.
- `outputs/smoke_model/model_meta.json` - classes `["cat", "dog"]`, image size,
  mean/std, architecture, version, training date, git commit, metrics.
- `outputs/smoke_model/run_summary.json` - device, seconds, batch size.
- The inspector prints `weights_only=True load succeeded`, a max logit
  difference of `0.00000000` between two independent loads, one JSON prediction
  and CPU timing.
- ONNX prints either an export plus parity difference, or a clear install hint.

The key sentence: **weights are the knowledge, code is the shape, metadata is
the recipe.** A checkpoint without class order and normalisation is not a usable
model.

## Exercises

1. **Easy.** Load `model.pt` with `torch.load(..., weights_only=False)` and
   explain why the safer flag is the default in new code.
2. **Medium.** Hand-edit `model_meta.json` to swap `cat` and `dog`, run the
   inspector, and watch the labels change while the logits do not. Restore it.
3. **Hard.** Export ONNX and compare logits for a batch of four images. Add a
   test that fails when the maximum difference exceeds 1e-3.
