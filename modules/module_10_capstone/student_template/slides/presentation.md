---
marp: true
theme: default
paginate: true
title: TODO — your project title
author: TODO — your name
---

# TODO — project title

### TODO — one-sentence description

**AI Models with Python — Final project**
TODO name · TODO date

<!--
TODO speaker note: 20 seconds. Say what the project does and for whom.
-->

---

## Problem and why

- **Decision:** TODO
- **Users:** TODO
- **Success metric:** TODO
- **Cost of an error:** TODO

> TODO: one sentence that a non-technical listener will remember.

<!--
TODO speaker note: 1 minute. Name the user and the decision.
-->

---

## Data

| Item | Value |
|---|---|
| Source and licence | TODO |
| Classes | TODO |
| Split sizes | TODO train / TODO val / TODO test |
| Image size | TODO |
| Known gaps | TODO |

- TODO: one observation from your EDA.
- TODO: one leakage or duplicate check you ran.

<!--
TODO speaker note: 1 minute. Point at the balance figure and the split sizes.
-->

---

## Method

```text
TODO: draw your pipeline in one line
data → transforms → model → validation → test once → API → tests
```

- TODO: preprocessing shared by training and serving.
- TODO: baseline model and its parameter count.
- TODO: one command that reproduces training.

<!--
TODO speaker note: 1.5 minutes. Explain the chain, not every library call.
-->

---

## Models compared fairly

| Model | Parameters | Trained | Validation accuracy |
|---|---|---|---|
| TODO baseline | TODO | TODO | TODO |
| TODO transfer | TODO | TODO | TODO |

- TODO: same split, same preprocessing, same metric.
- TODO: what you froze or unfroze, and why.
- TODO: memory and time on your hardware.

<!--
TODO speaker note: part of method, 45 seconds. Justify the comparison.
-->

---

## Experiments

| Run | Setting changed | Val accuracy | Val loss |
|---|---|---|---|
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |

- TODO: at least four runs in `reports/experiment_log.csv`.
- TODO: which setting won, and which surprised you.
- TODO: confirm the test set stayed closed during tuning.

<!--
TODO speaker note: results block, 45 seconds. Do not read every cell.
-->

---

## Results

- **Accuracy:** TODO% (95% CI TODO%–TODO%)
- **Macro F1:** TODO% (95% CI TODO%–TODO%)
- **Log loss:** TODO
- **Test images:** TODO

> TODO: what this result does and does not prove.

<!--
TODO speaker note: 1.5 minutes. Number, interval, sample size, one caveat.
-->

---

## Confusion matrix and errors

| True \ Predicted | TODO | TODO |
|---|---|---|
| TODO | TODO | TODO |
| TODO | TODO | TODO |

- TODO: explain one cell in plain words.
- TODO: show one error image and your proposed fix.
- TODO: what the errors have in common.

<!--
TODO speaker note: 45 seconds. The error image is more convincing than the table.
-->

---

## Limits and ethics

- TODO: the strongest measured limitation.
- TODO: an untested slice (night, blur, breed, camera).
- TODO: privacy risk and mitigation.
- TODO: what the model must never be used for.

<!--
TODO speaker note: 1 minute. Invite the hardest question instead of hiding.
-->

---

## Deployment: a tested API

- `GET /health` — TODO
- `POST /predict` — TODO
- TODO: validation status codes.
- TODO: number of tests passing and what they cover.
- TODO: one consistency check between evaluation and API.

<!--
TODO speaker note: 1 minute. Mention one bad-input test.
-->

---

## Live demo

1. TODO: open `/docs`.
2. TODO: upload a clear, easy image.
3. TODO: upload a hard image (dark, blurry, ambiguous).
4. TODO: state the confidence threshold and the escalation rule.
5. TODO: fallback screenshot or recorded response if the live call fails.

<!--
TODO speaker note: 1.5 minutes. Rehearse with the network off.
-->

---

## Next steps and conclusion

- TODO: the first data improvement you would make.
- TODO: the first model or threshold improvement.
- TODO: monitoring or maintenance work.
- TODO: one thing you would measure next.

> **One sentence:** TODO — repeat the conclusion you want the audience to keep.

**Questions?**

<!--
TODO speaker note: 30 seconds. Repeat the conclusion, then stop.
-->
