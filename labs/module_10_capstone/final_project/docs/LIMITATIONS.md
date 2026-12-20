# Limitations and responsible use

This document is deliberately specific. "May not work in all cases" is not a
limitation; "accuracy is 80.0% on 60 real test photos" is.

## What the current numbers measure

The reports in this repository were generated from the real Oxford-IIIT Pet
split with the ResNet-18 transfer-learning model:

| Item | Value |
|---|---|
| Dataset | Oxford-IIIT Pet, 400 photos (200 cat, 200 dog) |
| Split | 280 train / 60 validation / 60 test |
| Test images | 60 real photos (30 cat, 30 dog) |
| Accuracy | 80.0% (95% bootstrap CI 68.3% to 90.0%) |
| Macro F1 | 80.0% |
| Log loss | 0.544 |
| Mean confidence on the predicted class | 65.7% |
| Model | ResNet-18, 11,177,538 parameters, 224 x 224 input |
| Validation accuracy | 81.7% |

The confusion matrix is symmetric: 24 cats and 24 dogs are correct, and 6 of
each are wrong. The test split was held out until the final evaluation. The
SmallCNN baseline reached 83.3% validation accuracy but 43.3% test accuracy,
which shows why the held-out test pass is required.

To reproduce the current result from the project folder:

```bash
uv run python -m src.evaluate --config configs/resnet18.yaml
uv run python -m src.evaluate --report-only
```

## Where the model works

- Images with a single, clearly visible cat or dog in the centre of the frame.
- Daylight photos similar to the Oxford-IIIT Pet images.
- The two classes the model was trained on. The pipeline itself is reusable for
  any ImageFolder dataset with two or more classes.

## Where it fails or is untested

1. **Breed differences.** The class is species, not breed. Confident errors in
   the current report include Bengal and Maine Coon cats predicted as dogs, and
   chihuahua, samoyed and Pomeranian dogs predicted as cats.
2. **Low light and motion blur.** The training augmentation rotates and jitters
   colour, but night photos and heavy blur are under-represented. Expect a drop;
   measure it before deploying.
3. **Occlusion and cropping.** A pet behind furniture, in a carrier, or cut off
   at the frame edge may lose the shape cues the model relies on.
4. **Multiple animals.** The model returns one label for the whole image. Two
   pets, or a pet and a person, have no defined answer.
5. **Non-photographic input.** Drawings, cartoons, screenshots, x-rays and
   textures may receive a confident but meaningless label.
6. **Background shortcut.** The model can learn sofa, grass, fur colour or owner
   cues instead of the animal. The current evaluation does not isolate this.
7. **Group fairness.** No breed, age, lighting, camera or location metadata is
   stored, so subgroup accuracy and fairness are not measured. A single overall
   number cannot support a fairness claim.
8. **Distribution shift.** A new city, season, camera or photo-editing style can
   change the input distribution. The bootstrap interval does not cover this.
9. **Small-sample uncertainty.** The 95% interval for 80.0% accuracy on 60 test
   photos is 68.3% to 90.0%. A different sample could move the result.
10. **Calibration.** Mean confidence is 65.7% and log loss is 0.544. The model
    is not calibrated for a strict automatic threshold without review.
11. **Object box.** The demo box comes from a pretrained SSDLite COCO pet
    detector, not from the capstone classifier. It is independent, so it can
    miss, duplicate or mislabel animals. If no cat or dog is detected, the API
    falls back to a Grad-CAM attention box.

## Images the API should reject or escalate

The service validates the file, not the content. The caller must add the content
rules:

- Reject files that are not JPEG, PNG or WebP.
- Reject files larger than 5 MB (implemented).
- Reject corrupt or empty files (implemented).
- Escalate when the top probability is below **0.60**. The API returns both
  probabilities so the caller can apply this threshold.
- Reject images with no visible animal, more than one animal, or a heavily
  cropped subject. The model has no "none of the above" class.
- Ask for a new photo when the image is very dark, very small or blurred.

## What it must not be used for

- Identifying, finding or proving ownership of a lost pet.
- Veterinary advice, disease detection, pain assessment or triage.
- Wildlife monitoring, biosecurity or invasive-species decisions.
- Surveillance, profiling or any decision about a person.
- Legal, insurance or safety-critical evidence.
- Any fully automatic decision with no human review.

## Privacy and data handling

Pet photos can reveal homes, people, GPS coordinates and daily routines. The API
does not strip EXIF metadata before decoding, and it does not store uploads in
this reference implementation. A production service must remove EXIF/GPS, avoid
logging raw images, set a retention limit, and tell users what is stored.

## Engineering limits

- The service is a single process with no authentication, rate limiting or TLS.
- Latency was not benchmarked; CPU inference is fast for one image but a
  production load test is required.
- There is no drift monitor, alert or automatic retraining. The maintenance
  section of the model card lists the manual triggers.
- The checkpoint is a PyTorch state dictionary, not an ONNX or mobile export.
- The model was trained and evaluated on one machine and one seed. Seed variance
  was not measured; small differences between runs are expected.

## Honest one-sentence summary

> This project demonstrates a complete, tested image-classification system; its
> current ResNet-18 model reaches 80.0% accuracy on 60 real held-out pet photos,
> with a 95% confidence interval of 68.3% to 90.0%.
