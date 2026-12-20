# Model card — Pet Species Classifier

Version: 2026-12-20T16:18:26Z  
Checkpoint SHA-256: `e2a53d9e3e753a6df95aef5fb086e07aff72c6145b5a393f7bbabf9effd7369e`  
Licence: MIT (code); dataset keeps its own licence.

## Model details

- Task: binary image classification (cat, dog).
- Architecture: `resnet18` (11177538 parameters in the saved run).
- Input: RGB image resized to 224 x 224 pixels, ImageNet mean/std normalisation.
- Output: one probability per class; the API returns the highest-scoring label.
- Training: cross-entropy loss, AdamW, cosine learning-rate schedule, mixed precision on CUDA, batch-size back-off on out-of-memory.

## Intended use

- Teaching and demonstration of a complete image-classification pipeline.
- A first-pass suggestion in a low-stakes pet photo organiser, always with a human able to correct the label.
- Comparing baselines, transfer learning and evaluation methods in the course.

## Out-of-scope use

- Identifying a lost pet, matching a microchip or confirming ownership.
- Veterinary triage, disease detection or any health decision.
- Wildlife monitoring, biosecurity or legal evidence.
- Any decision about a person, or any use where an error causes harm.
- Inputs that are not cats or dogs; the model has no reject class.

## Training data

Training used the Oxford-IIIT Pet mini dataset (cat and dog images, 200 per class by default), downloaded into `data/pets_mini` and split 70/15/15 by a fixed seed. The test split was held out until the final evaluation.

## Evaluation data

- Held-out test split with 60 images.
- Classes: cat, dog; image size 224 pixels.
- Preprocessing in evaluation is the same code used by the API (`src.data.build_transforms`).

## Performance

- Accuracy: **80.0%** (95% CI 68.3% to 90.0%).
- Macro F1: **80.0%** (95% CI 68.1% to 90.0%).
- Log loss: 0.544.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cat | 80.0% | 80.0% | 80.0% | 30 |
| dog | 80.0% | 80.0% | 80.0% | 30 |

## Limitations

- Accuracy is 80.0% on the 60-image test split; the 95% interval is 68.3% to 90.0%, so a different sample could move the result.
- Only cats and dogs are supported. Breeds, wildlife, drawings and screenshots are outside the training distribution.
- Low light, motion blur, extreme rotation and heavy occlusion are under-represented. Expect lower accuracy on phone photos taken at night.
- The model can use background and fur colour as shortcuts. A cat on a sofa and a dog on the same sofa may be confused when colour cues disagree with shape.
- No breed, age, camera or location metadata is stored, so subgroup fairness is not measured. Collect slice labels before claiming fairness.

## Ethical considerations

- **Privacy:** images of pets can reveal homes, people and locations. Strip EXIF/GPS metadata before upload and do not store raw images longer than needed.
- **Bias:** the dataset is not a random sample of all cats and dogs. Breed, colour, lighting and camera differences can create systematic errors.
- **Overclaiming:** a high score on a small test split is not evidence of field performance. Report the sample size and interval with every number.
- **Animal welfare:** the model must not be used to make health or safety decisions.

## Human oversight

- Treat every prediction as a suggestion. A person confirms the label before it is used.
- Reject or escalate when the top probability is below 0.60. The API returns all probabilities so a caller can apply this rule.
- Keep an audit trail of model version, checkpoint hash and evaluation date.

## Maintenance

- Re-run the evaluation when the camera, location or pet population changes.
- Monitor the share of low-confidence predictions and the share of rejected uploads.
- Retrain when a slice (for example night photos) drops by more than five points against the validation baseline.
- Re-run `uv run python scripts/verify_submission.py final_project` from the module folder before publishing a new version.
