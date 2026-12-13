# Guided lab walkthrough

This is the command-by-command route through all ten modules. It assumes
**Windows PowerShell** and the repository at:

```text
D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning
```

Every command is plain Python; `make` is optional. Run the labs in order if you
are new. Each lab is independent after setup, so you can return to any section.

---

## Step 0 — One-time setup

Open PowerShell and create one virtual environment for the whole course.

```powershell
cd D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e labs\shared\
python -c "import torch, labkit; print(torch.__version__, torch.cuda.is_available(), labkit.get_device())"
```

The last line prints the PyTorch version, whether CUDA is available, and the
device `labkit` selected. CPU is fine for every lab.

> **NVIDIA GPU instead of CPU?** Replace the `pip install torch ...` line with the
> exact command from <https://pytorch.org/get-started/locally/> for your driver.
> Keep the rest unchanged. Your laptop GPU has 6 GB, so use the smoke modes and
> `--simulate-8gb` when the module offers it.

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Every new terminal needs this first:

```powershell
cd D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning
.\.venv\Scripts\Activate.ps1
```

**Golden rule:** after each module, run its test suite. A module is "done" when
`pytest` is green and its real lab commands have produced the expected outputs.
The `--smoke` commands shown in a few sections are optional fallbacks for
machines without the dataset or GPU; we use the full lab path in this course.

---

## Module 1 — Introduction to Python (5 h)

```powershell
cd labs\module_01_python
pip install -r requirements.txt
```

### Lab 1.1 — Environment setup

```powershell
python labs\lab_1_1_environment_setup\check_env.py
```

Expected: a table with PASS/WARN/FAIL. On a CPU laptop, the CUDA/MPS/GPU rows
are WARN, not failures. **You must see `FAIL 0`.** If a package has FAIL, the
last column tells you what to install.

Optional machine-readable version:

```powershell
python labs\lab_1_1_environment_setup\check_env.py --json
```

### Lab 1.2 — Project management

```powershell
python labs\lab_1_2_project_management\new_project.py --dest "$HOME\Documents\ai-practice\image-classifier"
```

Expected: a new folder with `data/raw`, `data/processed`, `notebooks`, `src`,
`models`, `tests`, `README.md`, `.gitignore` and `requirements.txt`.

Preview without writing:

```powershell
python labs\lab_1_2_project_management\new_project.py --dest "$HOME\Documents\ai-practice\demo" --dry-run
```

### Lab 1.3 — Coding techniques

This lab is notebook-first. Open the notebooks under `notebooks\` and run them
top to bottom, or execute all three from the terminal (install the kernel once):

```powershell
pip install nbclient ipykernel
python labs\lab_1_3_coding_techniques\run_notebooks.py
```

Notebooks:

```text
labs\lab_1_3_coding_techniques\notebooks\basics.ipynb
labs\lab_1_3_coding_techniques\notebooks\oop_dataset.ipynb
labs\lab_1_3_coding_techniques\notebooks\numpy_pandas.ipynb
```

Expected: a vectorisation timing table, a groupby table and figures in
`outputs\lab_1_3\`.

Debugging exercise: each broken script fails on purpose; read the last line of
the traceback, then compare with the solution.

```powershell
python labs\lab_1_3_coding_techniques\debugging\broken\name_error.py
python labs\lab_1_3_coding_techniques\debugging\solutions\name_error.py
python -m pytest tests\test_debugging.py -q
```

Substitute `type_error`, `index_error`, `shape_error` or `file_not_found` for
`name_error` to practise the other four.

### Module 1 project — image-folder-inspector

Generate a realistic sample folder, then scan it. This is the actual project
code, not a smoke test:

```powershell
python -m image_folder_inspector.cli sample --root data\sample --classes cat dog bird --per-class 8
python -m image_folder_inspector.cli scan --path data\sample --out outputs\summary.csv --json-out outputs\summary.json
python -m pytest tests -q
```

Expected: `outputs\summary.csv`, `outputs\summary.json`, and a printed
class/format/size summary. **Stop here until all module 1 tests pass.**

---

## Module 2 — Deep Learning Fundamentals (2 h)

```powershell
cd ..\module_02_dl_fundamentals
pip install -r requirements.txt
```

### Lab 2.1 — AI, ML and DL on one task

```powershell
python labs\lab_2_1_ai_ml_dl\three_ways.py --smoke
```

Expected: accuracy table for rule / classical ML / neural network, a bar chart
under `outputs\lab_2_1\`, `findings.md`, and the AI-ML-DL diagram.

Full CIFAR-10 version (downloads ~170 MB; slower on CPU):

```powershell
python labs\lab_2_1_ai_ml_dl\three_ways.py --epochs 5
```

### Lab 2.2 — Neuron and network components

```powershell
python labs\lab_2_2_neural_network_components\neuron.py
python labs\lab_2_2_neural_network_components\network.py
```

Expected: `z = 1.0200`, activation plots, a NumPy-vs-PyTorch difference near
zero, a parameter table and `outputs\lab_2_2\network.png`.

### Lab 2.3 — Architecture tour

```powershell
python -m dlfund.cli compare --smoke
```

Expected: MLP, CNN, GRU and ViT comparison table, `comparison.csv`,
`accuracy.png` and `when-to-use-what.md` in `outputs\smoke\`.

Full version (3 epochs, downloads CIFAR):

```powershell
python -m dlfund.cli compare --epochs 3
python -m dlfund.cli compare --epochs 3 --simulate-8gb
```

### Module 2 checks

```powershell
python -m pytest tests -q
```

---

## Module 3 — Deep Learning Development Workflow (2 h)

```powershell
cd ..\module_03_dl_workflow
pip install -r requirements.txt
```

### Lab 3.1 — Problem canvas

```powershell
python labs\lab_3_1_problem_definition\render_canvas.py
```

Expected: rendered invoice and container canvases in `outputs\lab_3_1\`, plus a
deliberately failing template that shows validation messages.

### Lab 3.2 — Data strategy

```powershell
python labs\lab_3_2_data_strategy\agreement_report.py
python labs\lab_3_2_data_strategy\split_plan.py
```

Expected: percent agreement, Cohen's kappa, an annotator confusion plot, and
random / stratified / group / time split CSVs with a leakage report.

### Lab 3.3 — End-to-end lifecycle

```powershell
python labs\lab_3_3_lifecycle\run_pipeline.py
```

Expected: `outputs\lab_3_3\run_<timestamp>\artifacts.json` (hashes and metadata)
and `lifecycle.md` with a mermaid diagram. A below-target run stops with a
recommendation.

### Module 3 checks

```powershell
python -m blueprint.cli smoke
python -m pytest tests -q
```

---

## Module 4 — Image Data Preparation (8 h)

```powershell
cd ..\module_04_image_data
pip install -r requirements.txt
```

### Lab 4.1 — Image representation

```powershell
python labs\lab_4_1_image_representation\pixel_lab.py
python labs\lab_4_1_image_representation\pixel_lab.py
```

Expected: pixel grids, RGB channels, grayscale, HWC/CHW/NCHW shapes, tensor
round-trip, and a checked shape quiz (6/6) printed at the end.

### Lab 4.2 — Collection and labeling

Start with synthetic data (no download):

```powershell
python labs\lab_4_2_collection_labeling\build_dataset.py --smoke
python labs\lab_4_2_collection_labeling\label_types.py --smoke
```

Real Oxford-IIIT Pet (~800 MB, one time):

```powershell
python labs\lab_4_2_collection_labeling\build_dataset.py --per-class 200
python labs\lab_4_2_collection_labeling\label_types.py
```

Expected: `data\pets_mini\train|val|test\cat|dog`, `labels.csv`, and three label
visualisations (class, bbox from mask, mask overlay).

### Lab 4.3 — Cleaning and splitting

```powershell
python labs\lab_4_3_cleaning_splitting\clean_demo.py
python labs\lab_4_3_cleaning_splitting\split_demo.py
python labs\lab_4_3_cleaning_splitting\check_leakage.py
python labs\lab_4_3_cleaning_splitting\deliberate_leak.py
```

Expected: `cleaning_log.csv`, stratified and group-aware split trees, a leakage
check that passes, and a deliberate-leak demo showing inflated accuracy.

### Lab 4.4 — Transforms and augmentation

```powershell
python labs\lab_4_4_transforms_augmentation\transforms_lab.py
```

Expected: augmentation gallery, resize comparison, normalisation histograms and
a batch report (shape, dtype, range) in `outputs\lab_4_4\`.

### Lab 4.5 — Quality checks

```powershell
python labs\lab_4_5_quality_checks\quality_demo.py
```

Expected: `quality.csv`, flagged blurry/dark images and a 24-image contact sheet.

### Module 4 checks

```powershell
python -m imgprep.cli smoke
python -m pytest tests -q
```

---

## Module 5 — Statistical Foundations (6 h)

```powershell
cd ..\module_05_statistics
pip install -r requirements.txt
```

### Lab 5.1 — Descriptive EDA

```powershell
python labs\lab_5_1_descriptive_eda\eda.py --smoke
```

Expected: `features.csv`, histograms, box plots, class balance, size scatter,
mean image per class, and `eda_report.md` with observations and actions.

Real images (downloads pets):

```powershell
python -m imgstats.cli data --per-class 60
python labs\lab_5_1_descriptive_eda\eda.py --data data\pets_mini --out outputs\lab_5_1
```

### Lab 5.2 — Probability and distributions

```powershell
python labs\lab_5_2_probability_distributions\distributions_lab.py
```

Expected: four distribution panels, 68-95-99.7 percentages, z-score outliers,
CLT figure, softmax sum and standard-error comparison.

### Lab 5.3 — Inferential statistics

```powershell
python labs\lab_5_3_inferential_statistics\inference_lab.py
```

Expected: Welch and Mann-Whitney results, Cohen's d, correlation heatmaps,
bootstrap confidence interval, paired model comparison and the multiple-testing
demo.

### Module 5 checks

```powershell
python -m imgstats.cli smoke
python -m pytest tests -q
```

---

## Module 6 — Developing Deep Learning Models (17 h)

```powershell
cd ..\module_06_cnn_transfer_learning
pip install -r requirements.txt
```

Run the real lab command shown in each section. The smoke variants are optional
fallbacks if you have no dataset or no time for a full run.

### Lab 6.1 — Environment and API

```powershell
python labs\lab_6_1_environment_api\environment_api.py --size 512 --repeats 2
python labs\lab_6_1_environment_api\api_client.py --offline
```

Optional with internet: `python labs\lab_6_1_environment_api\api_client.py --url https://httpbin.org/get`
Expected: device timing table, common-error demonstrations, and parsed JSON from
the offline sample.

### Lab 6.2 — Architecture and learning process

```powershell
python labs\lab_6_2_architecture_learning_process\architecture.py --smoke
```

Expected: parameter table, explicit forward/loss/backward/update trace, and a
short training history.

### Lab 6.3 — Forward and backpropagation

```powershell
python labs\lab_6_3_forward_backprop\forward_backprop.py
```

Expected: hand-computed forward values verified, gradient `-24` for
`w=2, x=3, y=10`, numerical gradient check, three learning-rate curves and the
`zero_grad` bug demonstration.

### Lab 6.4 — Losses, activations and optimizers

```powershell
python labs\lab_6_4_losses_activations_optimizers\experiments.py --smoke
```

Expected: activation comparison, gradient norms, loss and optimizer comparison,
learning-rate curves, `results.csv` and one dashboard figure.

### Lab 6.5 — Build and train the CNN

```powershell
python labs\lab_6_5_build_train_cnn\train_smallcnn.py --smoke
```

Expected: shape printout after each block, learning curves, a 16-image overfit
check, filter/feature-map figures, best checkpoint and `run_summary.json`.

Full version: `python labs\lab_6_5_build_train_cnn\train_smallcnn.py --epochs 15`

### Lab 6.6 — Transfer learning

```powershell
python labs\lab_6_6_transfer_learning\compare_models.py --smoke
```

Expected: SmallCNN vs ResNet-18 comparison (accuracy, trainable parameters, time,
peak memory) and a bar chart. The smoke run uses random weights.

Full transfer learning (downloads ImageNet weights):

```powershell
python labs\lab_6_6_transfer_learning\compare_models.py --include-mobilenet
```

### Lab 6.7 — Training and tuning

```powershell
python labs\lab_6_7_training_tuning\tune_experiment.py --smoke
python labs\lab_6_7_training_tuning\seed_variance.py --smoke
python labs\lab_6_7_training_tuning\diagnose_curves.py --run outputs\smoke
```

Expected: `experiments.csv`, a trial table, seed mean ± standard deviation and a
curve diagnosis (`underfitting`, `overfitting` or `healthy`).

Full search: `python labs\lab_6_7_training_tuning\tune_experiment.py --trials 8`

### Module 6 checks

```powershell
python -m cnnlab.cli smoke
python -m pytest tests -q
```

---

## Module 7 — Model Evaluation (5 h)

```powershell
cd ..\module_07_evaluation
pip install -r requirements.txt
```

### Lab 7.1 — Metrics

```powershell
python labs\lab_7_1_metrics\metrics_lab.py
```

Expected: accuracy/precision/recall/F1, the imbalanced accuracy trap, ROC/AUC,
PR curve, threshold table, reliability diagram + ECE and a majority baseline.

### Lab 7.2 — Confusion matrix

```powershell
python labs\lab_7_2_confusion_matrix\confusion_lab.py
```

Expected: hand-worked 2x2 check (precision 0.80, recall 0.667, F1 0.727, accuracy
0.85), raw and row-normalised matrices, per-class report and most confused pairs.

### Lab 7.3 — Error analysis and comparison

```powershell
python labs\lab_7_3_error_analysis_comparison\error_analysis.py --boot 1000
python labs\lab_7_3_error_analysis_comparison\error_tagger.py --pred outputs\lab_7_3\predictions.npz
```

Expected: confident-error gallery, tag sheet + summary chart, bootstrap intervals,
paired bootstrap, McNemar, cost table and the full Markdown/HTML report.

### Module 7 checks

```powershell
python -m evaltk.cli smoke
python -m pytest tests -q
```

---

## Module 8 — Responsible AI (3 h)

```powershell
cd ..\module_08_responsible_ai
pip install -r requirements.txt
```

### Lab 8.1 — Overfitting and leakage

```powershell
python labs\lab_8_1_overfit_leakage\overfit_demo.py
python labs\lab_8_1_overfit_leakage\regularisation_ablation.py --smoke
python labs\lab_8_1_overfit_leakage\leakage_experiment.py
python labs\lab_8_1_overfit_leakage\leak_checks.py
```

Expected: underfit/good/overfit curves, a generalisation-gap table, an A/B
leakage accuracy comparison and a leak report listing planted duplicates/groups.

### Lab 8.2 — Imbalance and bias

```powershell
python labs\lab_8_2_imbalance_bias\imbalance_experiment.py --smoke
python labs\lab_8_2_imbalance_bias\slice_analysis.py --meta data\smoke\meta.csv
```

Expected: per-class recall, macro-F1 and confusion matrices for five remedies;
slice accuracy with error bars and flagged gaps.

### Lab 8.3 — Ethics and model card

```powershell
python labs\lab_8_3_ethics_model_card\make_model_card.py
python labs\lab_8_3_ethics_model_card\human_in_the_loop.py
python labs\lab_8_3_ethics_model_card\strip_exif.py
```

Expected: `MODEL_CARD.md`, human-review threshold table/chart, and before/after
EXIF reports with GPS removed.

### Module 8 checks

```powershell
python -m rai.cli smoke
python -m pytest tests -q
```

---

## Module 9 — Deployment (6 h)

```powershell
cd ..\module_09_deployment
pip install -r requirements.txt
```

### Lab 9.1 — Save and load

```powershell
python labs\lab_9_1_save_load\train_for_api.py --smoke
python labs\lab_9_1_save_load\inspect_checkpoint.py --model-dir outputs\smoke_model
```

Expected: `outputs\smoke_model\model.pt`, `model_meta.json`,
`run_summary.json`, and identical predictions after reload.

### Lab 9.2 — FastAPI basics

Terminal 1:

```powershell
python -m uvicorn minimal_app:app --app-dir labs\lab_9_2_fastapi_basics --port 8011 --reload
```

Terminal 2:

```powershell
python labs\lab_9_2_fastapi_basics\client_examples.py --base-url http://127.0.0.1:8011
```

Open <http://127.0.0.1:8011/docs>. Stop the server with `Ctrl+C`.

### Lab 9.3 — Image prediction API

Terminal 1:

```powershell
$env:MODEL_DIR = "outputs/smoke_model"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (offline TestClient, no server needed):

```powershell
python labs\lab_9_3_image_prediction_api\client_predict.py --model-dir outputs\smoke_model
```

With the server running, open <http://127.0.0.1:8000/> and
<http://127.0.0.1:8000/docs>, upload an image, and try `/predict-batch`.

### Lab 9.4 — Testing and validation

```powershell
python -m pytest tests -q
```

With the server running:

```powershell
python labs\lab_9_4_testing_validation\load_test.py --requests 40 --concurrency 5 --out outputs\load_test.json
```

Expected: 43 tests pass; `load_test.json` has p50, p95, throughput and errors.

### Module 9 checks

```powershell
python -m pytest tests -q
```

---

## Module 10 — Final Project (6 h)

```powershell
cd ..\module_10_capstone
pip install -r requirements.txt
python scripts\verify_submission.py reference_project
```

Expected: verification table and **PASS (100%)**.

### Reference project smoke run

```powershell
cd reference_project
python -m src.data --config configs\smoke.yaml --smoke --force
python -m src.train --config configs\smoke.yaml --smoke
python -m src.tune --config configs\smoke.yaml --smoke --trials 4
python -m src.evaluate --config configs\smoke.yaml --smoke
python -m src.evaluate --config configs\smoke.yaml --smoke --report-only
python -m pytest tests -q
```

Expected: synthetic dataset, a trained checkpoint, tuning rows, evaluation report,
confusion matrix/calibration/error figures and 22 passing tests.

### Open the report and API

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs>, or read
`reference_project\reports\evaluation_report.md` and `model_card.md`.

Full project (real Oxford-IIIT Pet, optional):

```powershell
cd ..
make all
```

or run the equivalent `python -m src.*` commands with
`configs\smallcnn.yaml`; this needs the 800 MB dataset and a longer run.

### Student project

```powershell
cd ..
Copy-Item -Recurse student_template $HOME\Documents\ai-practice\my-capstone
cd $HOME\Documents\ai-practice\my-capstone
```

Follow `PROJECT_CHECKLIST.md`, then score it from the module folder:

```powershell
cd D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning\labs\module_10_capstone
python scripts\verify_submission.py "$HOME\Documents\ai-practice\my-capstone" --run-tests
```

---

## After every module: see your outputs

From the repository root:

```powershell
cd D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning
python labs\scripts\preview_outputs.py --open
```

This builds `labs\outputs.html` with thumbnails of every figure and links to
every CSV/JSON/Markdown result. Clean the generated files when you want a fresh
start:

```powershell
python labs\scripts\clean_outputs.py --dry-run
python labs\scripts\clean_outputs.py
```

The outputs convention is documented in [`OUTPUTS.md`](OUTPUTS.md).
