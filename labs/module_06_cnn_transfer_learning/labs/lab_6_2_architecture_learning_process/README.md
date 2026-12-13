# Lab 6.2 — Architecture and the learning process

**Purpose.** Write an MLP as an `nn.Module`, count its parameters by hand, run
the four-step learning loop explicitly, then replace it with the reusable engine
that adds validation, checkpointing, scheduling and a run summary.

**Handbook.** Module 6, Lesson 6.2 — *Neural network architecture and learning
process*.

## Run

```bash
uv run python labs/lab_6_2_architecture_learning_process/architecture.py --smoke
# full-size demo:
uv run python labs/lab_6_2_architecture_learning_process/architecture.py --epochs 3
```

## What you should see

- A parameter table for hidden widths 64/128/256 and the handbook result:
  **393,602** parameters at hidden 128.
- The explicit loop printing a loss that falls over eight steps, with the four
  steps named: forward, loss, backward, update.
- The engine training a tiny SmallCNN on synthetic images. It prints the best
  epoch, test loss/accuracy and the checkpoint reload check.
- `outputs/lab_6_2/run/history.csv`, `best.pt`, `final.pt`,
  `learning_curves.png`, `run_summary.json`.

## Things to notice

1. Logits are raw scores. `CrossEntropyLoss` applies softmax internally.
2. `optimizer.step()` changes weights; `loss.backward()` only computes
   gradients.
3. `best.pt` is written when validation improves, so early stopping can return
   to the best epoch instead of the last one.

## Exercises

1. **Easy:** change `hidden=128` to 256 and predict the parameter count before
   running. Confirm with the table.
2. **Medium:** delete `optimizer.zero_grad()` from the explicit loop and print
   the gradients for three steps. Explain the growing values.
3. **Harder:** add a `--label-smoothing 0.1` option to the engine demo and
   compare the validation curve with the default.
