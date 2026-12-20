# Module 10: Final Deep Learning Project and Demo

Build and demo a complete image-classification product. Module 10 contains one
final project, the Pet Species Classifier in `final_project/`.

The project follows the full workflow from earlier modules:

1. Prepare and inspect real image data.
2. Train a CNN baseline and a ResNet-18 transfer-learning model.
3. Tune on validation data and evaluate once on the held-out test split.
4. Write an evaluation report, model card, and responsible-AI notes.
5. Serve predictions with a tested FastAPI API and browser demo.
6. Present the result with a concise slide deck and speaker notes.

## Current state
 
| Item | Status |
|---|---|
| Dataset | Oxford-IIIT Pet in `final_project/data/oxford-iiit-pet` |
| Prepared split | `final_project/data/pets_mini`: 280 train / 60 val / 60 test |
| Classes | cat and dog |
| Current model | ResNet-18 transfer learning, `models/best.pt` |
| Validation accuracy | 81.7% |
| Test accuracy | 80.0% on 60 real test photos (95% CI 68.3%–90.0%) |
| Tests | 23 passing on real data and a temporary API checkpoint |

Only the real Oxford-IIIT Pet dataset is used. The reports, figures, model card,
and experiment log come from real-photo runs.

## What is inside

```text
module_10_capstone/
  final_project/       Final cat-versus-dog project, API, reports, and presentation
  docs/                Data, checklist, walkthrough, ideas, and presentation guides
  scripts/             Submission verifier
  Makefile             Test, lint, verify, and full-run commands
```

The final project contains the data pipeline, models, training and tuning CLIs,
evaluation reports, notebooks, FastAPI service, tests, and documentation. There
is no separate scaffold folder.

## Quick start

Run these commands from `labs/module_10_capstone`.

### 1. Install dependencies

```bash
cd labs/module_10_capstone
uv sync --all-packages
```

### 2. Prepare the real dataset

The dataset is already downloaded locally. This command reuses
`final_project/data/pets_mini`; if the split is missing, it builds it from
`data/oxford-iiit-pet`, and if the raw data is missing, it downloads it once.

```bash
cd final_project
uv run python -m src.data --config configs/smallcnn.yaml
```

Expected summary:

```text
train  :  280  (cat 140, dog 140)
val    :   60  (cat 30, dog 30)
test   :   60  (cat 30, dog 30)
```

Add `--force` to rebuild `data/pets_mini` from the raw Oxford-IIIT Pet files.

### 3. Train and evaluate on real photos

Reproduce the current ResNet-18 transfer-learning model:

```bash
uv run python -m src.train --config configs/resnet18.yaml
uv run python -m src.evaluate --config configs/resnet18.yaml
```

For the SmallCNN baseline instead:

```bash
uv run python -m src.train --config configs/smallcnn.yaml
uv run python -m src.evaluate --config configs/smallcnn.yaml
```

Optional tuning run:

```bash
uv run python -m src.tune --config configs/smallcnn.yaml --trials 4
```

Training writes `models/best.pt` and `models/model_meta.json`. Evaluation
rebuilds the reports and figures from the real test split.

### 4. Start the demo

From `final_project`:

```bash
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- <http://127.0.0.1:8000/demo> — upload page with prediction and detected pet box.
- <http://127.0.0.1:8000/docs> — interactive API documentation.
- <http://127.0.0.1:8000/health> — model status.

Upload your own photo or use one from `data/pets_mini/test/cat` or
`data/pets_mini/test/dog`. The box comes from a pretrained COCO pet detector;
Grad-CAM is the fallback if no cat or dog is detected. Stop the server with
`Ctrl+C`.

### 5. Test and verify

The test suite uses the prepared real dataset and does not download data. Run
`src.data` first if `data/pets_mini` is missing.

```bash
uv run python -m pytest tests -q
cd ..
uv run python scripts/verify_submission.py final_project --run-tests
```

Expected: 23 tests pass and the verifier reports 100%.

## Notebooks

From `labs/module_10_capstone` or `final_project`:

```bash
uv run jupyter lab
```

Open in order:

1. `final_project/notebooks/01_eda.ipynb` — split counts, class balance, sample
   images, and brightness checks on the real photos.
2. `final_project/notebooks/02_experiments.ipynb` — experiment log, run summary,
   and test predictions.

Each notebook finds the project root automatically.

## Results and documentation

Read these files in `final_project`:

- `reports/evaluation_report.md` — test metrics, confusion matrix, errors.
- `reports/model_card.md` — responsible-AI model card.
- `reports/metrics.json` — machine-readable metrics and intervals.
- `reports/experiment_log.csv` — all real experiment rows.
- `docs/LIMITATIONS.md` — measured limits and failure modes.
- `docs/presentation.md` — 12-slide Marp deck with speaker notes.

## Troubleshooting

- `data/pets_mini` exists but the split config changed: rerun `src.data` with
  `--force`.
- The raw download is missing: rerun `src.data` with a network connection.
- The demo prediction looks wrong after changing models: run the matching
  `src.train` and `src.evaluate` commands, then restart the API.
- A full run is slow on CPU: use a GPU when available or reduce epochs with
  `--epochs`.

## More help

- `docs/LAB_WALKTHROUGH.md` — six-hour plan with checkpoints.
- `docs/PROJECT_CHECKLIST.md` — ten-step delivery checklist.
- `docs/PROJECT_IDEAS.md` — alternative datasets and tasks.
- `docs/PRESENTATION_GUIDE.md` — story, timing, and demo tips.
- `final_project/README.md` — detailed project documentation.
- `final_project/docs/LIMITATIONS.md` — measured limits and failure modes.
- `final_project/docs/presentation.md` — final slide deck.

## License

Code is MIT. The Oxford-IIIT Pet dataset keeps its CC BY-SA 4.0 licence.
