# Lab 3.3 — End-to-end model development lifecycle

**Handbook lesson:** 3.3 End-to-end model development lifecycle.

**Purpose:** run all seven stages on a tiny synthetic task and inspect the
artefact each stage leaves behind. Then watch the pipeline loop back when the
target is missed.

## Run

```bash
uv run python labs/lab_3_3_lifecycle/run_pipeline.py
```

The script writes two timestamped runs below `outputs/lab_3_3/`. Each run
folder contains:

| File | Stage | What it proves |
|---|---|---|
| `problem_canvas.md` | define | the decision and metric were agreed first |
| `raw/`, `labels.csv` | collect | every image has a source and annotator |
| `dataset/`, `splits.csv`, `dataset_summary.json` | prepare | clean split, no file leakage |
| `model.pt`, `training_log.json` | build | weights plus loss/accuracy history |
| `metrics.json`, `run_summary.json` | evaluate | validation and test accuracy |
| `deploy_stub.md/.json` | deploy | the API contract, not a server |
| `monitor_stub.md`, `monitoring_plan.json` | monitor | weekly checks and alert rules |
| `lifecycle.md` | all | mermaid diagram and stage table |
| `artifacts.json` | all | SHA-256, size, timestamp, git commit, config |

## What you should see

Run 1 (reachable target): every stage is `done`, and `artifacts.json` lists about
twenty files. The generated model is small: this is a workflow lesson, not a
record attempt.

Run 2 (deliberately untrained, target 0.95): the pipeline stops after
`evaluate`. The later stages are marked `skipped`; `recommendation.json` says
`check_labels` because validation accuracy is far below target. `lifecycle.md`
draws a dashed arrow from evaluate back to collect.

The recommendation comes from a lookup table:

| Accuracy / target | Action | Meaning |
|---|---|---|
| below 0.70 | `check_labels` | suspect the data before the model |
| 0.70 to 0.90 | `add_data` | more and more varied images |
| 0.90 and above | `regularise` | close the train/validation gap |

## Verify the manifest

```bash
python -c "from blueprint.manifest import verify_manifest; import sys; print(verify_manifest(sys.argv[1]))" outputs/lab_3_3/run_XXXX
```

Replace `run_XXXX` with a real folder. A result containing `"ok": true` means
the files still
match the recorded hashes. Edit any artefact and run again: it appears under
`changed`.

## Exercises

1. **Easy:** open `lifecycle.md` from run 2 and add the pre-deployment artefact
   you think is missing from the deploy stub.
2. **Medium:** rerun run 1 with `strategy: group` in a copy of the config.
   Compare the split counts and the `reason` line in `dataset_summary.json`.
3. **Hard:** change the smoke target to 0.95 but keep training. Does the model
   meet it? Explain the result with the train/validation gap.
