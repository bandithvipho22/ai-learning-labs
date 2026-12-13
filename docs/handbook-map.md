# Handbook to repository map

The *AI Models with Python Lessons Handbook* has 10 modules and 37 lessons. This
table maps every lesson to a folder you can open and run. Folder names are
stable; lab numbers never change.

## Module 1 — Introduction to Python (5 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 1.1 Environment setup | 0.5 | `modules/module_01_python/labs/lab_1_1_environment_setup/` |
| 1.2 Project management | 1 | `modules/module_01_python/labs/lab_1_2_project_management/` |
| 1.3 Coding techniques | 3.5 | `modules/module_01_python/labs/lab_1_3_coding_techniques/` |

Project: **image-folder-inspector** — scan a folder of images, write a CSV and a
summary of classes, formats, sizes and file problems.

## Module 2 — Deep Learning Fundamentals (2 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 2.1 Introduction to AI and deep learning concepts | 0.5 | `modules/module_02_dl_fundamentals/labs/lab_2_1_ai_ml_dl/` |
| 2.2 Neural networks: architecture and components | 0.5 | `modules/module_02_dl_fundamentals/labs/lab_2_2_neural_network_components/` |
| 2.3 Deep learning architecture and applications | 1 | `modules/module_02_dl_fundamentals/labs/lab_2_3_architectures_tour/` |

Project: **dl-fundamentals-lab** (`dlfund`) — see and count what a network is
made of, and compare four architectures on the same data.

## Module 3 — Deep Learning Development Workflow (2 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 3.1 Problem definition and project objectives | 0.5 | `modules/module_03_dl_workflow/labs/lab_3_1_problem_definition/` |
| 3.2 Data collection, labeling and preparation strategy | 0.5 | `modules/module_03_dl_workflow/labs/lab_3_2_data_strategy/` |
| 3.3 End-to-end model development lifecycle | 1 | `modules/module_03_dl_workflow/labs/lab_3_3_lifecycle/` |

Project: **ml-project-blueprint** (`blueprint`) — validated problem canvas,
annotation agreement, split planning and a seven-stage pipeline.

## Module 4 — Image Data Preparation and Processing (8 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 4.1 Digital image representation | 1 | `modules/module_04_image_data/labs/lab_4_1_image_representation/` |
| 4.2 Dataset collection, labeling and organization | 2 | `modules/module_04_image_data/labs/lab_4_2_collection_labeling/` |
| 4.3 Data cleaning and dataset splitting | 2 | `modules/module_04_image_data/labs/lab_4_3_cleaning_splitting/` |
| 4.4 Resizing, normalization and augmentation | 2 | `modules/module_04_image_data/labs/lab_4_4_transforms_augmentation/` |
| 4.5 Image data quality checks | 1 | `modules/module_04_image_data/labs/lab_4_5_quality_checks/` |

Project: **image-data-prep-pipeline** (`imgprep`) — `prepare-data` runs
build → clean → split → quality → report.

## Module 5 — Statistical Foundations (6 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 5.1 Descriptive statistics and exploratory data analysis | 2 | `modules/module_05_statistics/labs/lab_5_1_descriptive_eda/` |
| 5.2 Probability and distributions | 2 | `modules/module_05_statistics/labs/lab_5_2_probability_distributions/` |
| 5.3 Inferential statistics and comparing results | 2 | `modules/module_05_statistics/labs/lab_5_3_inferential_statistics/` |

Project: **image-dataset-statistics** (`imgstats`) — one command produces an EDA
report with figures for any ImageFolder dataset.

## Module 6 — Developing Deep Learning Models Using Python (17 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 6.1 Python environment, libraries and Call API | 1 | `modules/module_06_cnn_transfer_learning/labs/lab_6_1_environment_api/` |
| 6.2 Neural network architecture and learning process | 2 | `modules/module_06_cnn_transfer_learning/labs/lab_6_2_architecture_learning_process/` |
| 6.3 Forward propagation and backpropagation | 1 | `modules/module_06_cnn_transfer_learning/labs/lab_6_3_forward_backprop/` |
| 6.4 Loss functions, activation functions and optimizers | 4 | `modules/module_06_cnn_transfer_learning/labs/lab_6_4_losses_activations_optimizers/` |
| 6.5 Building and training CNN models | 4 | `modules/module_06_cnn_transfer_learning/labs/lab_6_5_build_train_cnn/` |
| 6.6 Transfer learning using pretrained models | 2 | `modules/module_06_cnn_transfer_learning/labs/lab_6_6_transfer_learning/` |
| 6.7 Model training and hyperparameter tuning | 3 | `modules/module_06_cnn_transfer_learning/labs/lab_6_7_training_tuning/` |

Project: **cnn-training-framework** (`cnnlab`) — config-driven training CLI,
SmallCNN and ResNet-18 fine-tuning, tuning and experiment logs.

## Module 7 — Deep Learning Model Evaluation (5 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 7.1 Model performance evaluation metrics | 2 | `modules/module_07_evaluation/labs/lab_7_1_metrics/` |
| 7.2 Confusion matrix, precision, recall and F1 | 1 | `modules/module_07_evaluation/labs/lab_7_2_confusion_matrix/` |
| 7.3 Error analysis and model comparison | 2 | `modules/module_07_evaluation/labs/lab_7_3_error_analysis_comparison/` |

Project: **model-evaluation-toolkit** (`evaltk`) — markdown and HTML evaluation
reports from a `predictions.npz` file.

## Module 8 — Responsible AI Practices (3 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 8.1 Overfitting, underfitting and data leakage | 1 | `modules/module_08_responsible_ai/labs/lab_8_1_overfit_leakage/` |
| 8.2 Class imbalance and model bias | 1 | `modules/module_08_responsible_ai/labs/lab_8_2_imbalance_bias/` |
| 8.3 Ethical considerations and responsible AI use | 1 | `modules/module_08_responsible_ai/labs/lab_8_3_ethics_model_card/` |

Project: **responsible-ai-toolkit** (`rai`) — audit report, slice performance and
a generated model card.

## Module 9 — Deep Learning Model Deployment (6 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 9.1 Saving and loading trained models | 1 | `modules/module_09_deployment/labs/lab_9_1_save_load/` |
| 9.2 Introduction to API development using FastAPI | 1 | `modules/module_09_deployment/labs/lab_9_2_fastapi_basics/` |
| 9.3 Integrating models into APIs for image prediction | 2 | `modules/module_09_deployment/labs/lab_9_3_image_prediction_api/` |
| 9.4 Testing and validating model predictions | 2 | `modules/module_09_deployment/labs/lab_9_4_testing_validation/` |

Project: **image-classifier-api** (`serving` + `app`) — production-style FastAPI
service with validation, logging, tests and Docker.

## Module 10 — Final Deep Learning Project and Presentation (6 h)

| Handbook lesson | Hours | Repository folder |
|---|---|---|
| 10.1 Practical project implementation | 3 | `modules/module_10_capstone/reference_project/` |
| 10.2 Model testing and performance documentation | 2 | `modules/module_10_capstone/reference_project/reports/` |
| 10.3 Project presentation and discussion | 1 | `modules/module_10_capstone/reference_project/slides/` |

Student workspace: `modules/module_10_capstone/student_template/` with
`PROJECT_CHECKLIST.md`. Alternatives: `docs/PROJECT_IDEAS.md`. Presentation
coaching: `docs/PRESENTATION_GUIDE.md`.

## Cross-cutting documents

| Topic | Document |
|---|---|
| Windows setup | [`setup-windows.md`](setup-windows.md) |
| Linux and macOS setup | [`setup-linux-macos.md`](setup-linux-macos.md) |
| 8 GB memory budget | [`gpu-8gb-guide.md`](gpu-8gb-guide.md) |
| Common errors | [`troubleshooting.md`](troubleshooting.md) |
