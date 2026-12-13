# Lab 2.1 — One task, three ways

**Handbook:** Module 2, Lesson 2.1 (Introduction to AI and deep learning
concepts). **Time:** 20–30 minutes.

The same five-class problem is solved by a hand-written colour rule, by classical
machine learning on gradient features, and by a small PyTorch MLP. Comparing
them shows what "learning rules from examples" adds — and what it costs.

## Run

Fast CPU path (synthetic images, one MLP epoch, seconds):

```bash
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --smoke
```

Full path (may download CIFAR-10 on first use, five MLP epochs):

```bash
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5
```

Useful flags: `--per-class 500`, `--no-download`, `--out outputs/lab_2_1`.
Run from `labs/module_02_dl_fundamentals`.

## What you should see

```text
Loaded synthetic: 90 train, 30 val
Classes: ['circle', 'cross', 'square', 'star', 'triangle']

Hand colour rule : 100.0%
Logistic regress.: 73.3%
Linear SVM       : 73.3%
Small MLP        : 60.0% (0.1 s)
Chart    : ...\outputs\lab_2_1\comparison.png
Diagram  : ...\outputs\lab_2_1\ai_ml_dl.png
Findings : ...\outputs\lab_2_1\findings.md
```

Generated files:

| File | Contents |
|---|---|
| `outputs/lab_2_1/comparison.png` | Three bars: hand rule, best classical model, small MLP |
| `outputs/lab_2_1/ai_ml_dl.png` | AI ⊃ ML ⊃ DL nested-circle diagram |
| `outputs/lab_2_1/findings.md` | Table plus generated interpretation of the result |

The synthetic images separate by colour, so the hand rule is very strong. On
CIFAR-10 the same rule is weak, classical features improve, and the learned MLP
usually improves further. The exact numbers depend on the split; read the
generated `findings.md` rather than memorising the smoke output.

## What each approach does

1. **Hand rule.** A 12-bin colour histogram per image, then nearest class mean.
   No training, no parameters, no GPU. It encodes a human assumption.
2. **Classical ML.** A HOG-like descriptor: gradient direction histograms on a
   4 × 4 grid plus mean colour. Logistic regression and a linear SVM are fitted
   on those features with `scikit-learn`.
3. **Small MLP.** Raw 32 × 32 × 3 pixels enter a two-hidden-layer network. It
   learns its own features from the loss signal, but ignores pixel neighbours.

## Exercises

1. **Easy — break the rule.** Set some images to grayscale before the colour
   histogram. Which classes collapse? Why?
2. **Medium — more features.** Add a 2 × 2 mean-colour grid or edge density to
   `hog_like` and rerun. Does the SVM improve, and by how much?
3. **Hard — fair comparison.** Hold the split fixed, repeat the MLP with three
   seeds, and report mean ± standard deviation. Is the difference from the
   classical model still larger than the seed noise?
