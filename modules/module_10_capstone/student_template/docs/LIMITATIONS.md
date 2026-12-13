# Limitations and responsible use — TODO: your project

TODO: replace every prompt with a specific statement. A useful limitation names a
number, a slice or a named failure. "May not work in all cases" is not useful.

## What the committed numbers measure

- Dataset: TODO (name, size, licence)
- Test images: TODO (count per class)
- Metric: TODO (accuracy, macro F1, interval)
- Device and time: TODO
- What the numbers do **not** cover: TODO

## Where the model works

- TODO: subject, lighting, camera, framing conditions that match the data.
- TODO: the classes and the decision the model supports.

## Where it fails or is untested

1. TODO: a measured weak class or slice, with the drop in points.
2. TODO: an untested condition (night, blur, occlusion, multiple subjects).
3. TODO: a class that is easy to confuse, and why.
4. TODO: non-photographic or out-of-distribution inputs.
5. TODO: a group or slice for which no metadata exists, so no fairness claim is
   possible.

## Images the API should reject or escalate

- TODO: wrong file type, oversized file, corrupt file (implemented?).
- TODO: confidence below a chosen threshold.
- TODO: no subject visible, more than one subject, tiny or very dark image.
- TODO: anything outside the trained classes.

## What it must not be used for

- TODO: at least three high-stakes uses.
- TODO: any use involving people, health, safety, law or money.
- TODO: fully automatic decisions without human review.

## Privacy and data handling

- TODO: what the images can reveal.
- TODO: EXIF/GPS removal, retention period, logging policy.
- TODO: who can access the model and the predictions.

## Engineering limits

- TODO: single process, no auth/rate limit/TLS, latency not load-tested.
- TODO: no drift monitor or automatic retraining.
- TODO: one seed; seed variance not measured.

## Honest one-sentence summary

> TODO: "This project demonstrates X; its committed accuracy describes Y; Z
> remains unmeasured."
