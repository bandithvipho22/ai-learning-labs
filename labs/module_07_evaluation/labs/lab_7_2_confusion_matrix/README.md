# Lab 7.2 — Confusion matrix, precision, recall and F1

**Handbook:** Module 7, Lesson 7.2 (see
[the handbook map](../../../../docs/handbook-map.md#module-7--deep-learning-model-evaluation-5-h)).

## Purpose

Fill a 2 by 2 table by hand, verify the handbook numbers in code, draw raw and
row-normalised confusion matrices, read a per-class report, and list the most
confused class pairs in a five-class problem automatically.

## Run

From the module folder:

```bash
uv run python labs/lab_7_2_confusion_matrix/confusion_lab.py
```

No dataset is needed.

## What you should see

- Printed check of the hand-worked example: TP 40, FP 10, FN 20, TN 130,
  giving accuracy 0.850, precision 0.800, recall 0.667 and F1 0.727.
- `outputs/lab_7_2/two_by_two.png` — the four cells labelled TP, FP, FN, TN.
- `confusion_raw_binary.png` and `confusion_normalised_binary.png`.
- A per-class table where cat recall is lower than dog recall even though
  overall accuracy looks strong.
- A five-class example with accuracy around 0.74 and macro F1 around 0.74.
- `most_confused_pairs.csv` with the top five off-diagonal pairs and the share
  of the actual class that went to the wrong column.
- `confusion_raw_five.png` and `confusion_normalised_five.png`.

## Exercises

1. **Easy.** In the hand-worked example, which cell is the false negative? Say
   in one sentence what the model failed to do.
2. **Medium.** Change the five-class accuracy in `make_synthetic_predictions`
   from 0.74 to 0.55. Which pair becomes the top confusion? Does macro F1 fall
   by the same amount as accuracy?
3. **Harder.** Add a column to the most-confused table that reports the share
   of the predicted class that came from the actual class (column-normalised
   view). Explain when that view is more useful.
