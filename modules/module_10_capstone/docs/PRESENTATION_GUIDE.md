# Presentation guide — 7–8 minutes, then questions

The handbook's storyline answers the listener's questions in their natural
order: why does this matter, what did you do, did it work, can I trust it, what
next? Use one idea per slide, a diagram instead of a paragraph, and finish by
repeating your one-sentence conclusion.

## The seven parts and their timing

| # | Part | Time | The one thing to show | Your slide |
|---|---|---|---|---|
| 1 | Problem and why | 1:00 | Decision, users, cost of an error | Title + problem |
| 2 | Data | 1:00 | Class balance, examples, split sizes, licence | Data table/figure |
| 3 | Method | 1:30 | Pipeline diagram; baseline versus transfer | Method + models |
| 4 | Results | 1:30 | Metrics with intervals, confusion matrix | Results + errors |
| 5 | Limits and ethics | 1:00 | Error examples, slices, model card | Limits |
| 6 | Live demo | 1:30 | `/docs`, one good and one hard image | Demo checklist |
| 7 | Next steps | 0:30 | What data or work would improve it | Next steps |

Total: **7 minutes 30 seconds**. Leave 30 seconds of slack for a slow click or a
laugh. Questions follow for about five minutes.

## Slide plan (12 slides)

1. Title and one-sentence description.
2. Problem: decision, users, success metric.
3. Data: source, licence, counts, split.
4. Method: the chain from data to API.
5. Models: baseline and transfer, compared fairly.
6. Experiments: at least four runs; what changed.
7. Results: accuracy and macro F1 with 95% intervals.
8. Confusion matrix and one error image.
9. Limits and ethics: the strongest limitation, not a list of disclaimers.
10. Deployment: endpoints, validation, tests.
11. Live demo: what you will click, in order.
12. Next steps and the one-sentence conclusion.

Do not put the report on the slides. If a slide has more than about 25 words, move
the detail to your speaker notes.

## What "good" sounds like

- **Problem:** "A person sorting pet photos wants a first suggestion, not an
  automatic decision. A mistake costs a few seconds."
- **Data:** "Eighty synthetic images for the smoke path; four hundred real images
  for the full run. The test split was opened once."
- **Method:** "The API calls the same transform as evaluation; that is how we
  avoid train-serve skew."
- **Results:** "Accuracy was 94% with a 95% interval of 89% to 97% on 120 test
  images. Macro F1 was 92%."
- **Limits:** "On the 15 night images, recall fell from 94% to 78%. We do not have
  enough night data to fix that yet."
- **Demo:** "Here is a clear photo. Here is a dark one; the confidence drops and
  we escalate it."
- **Next:** "The first improvement is 200 night images, not a bigger model."

## Demo checklist

### Before the session

- [ ] `python -m src.train --smoke` (or the full run) finished; `models/best.pt`
      and `models/model_meta.json` exist.
- [ ] `make test` passes.
- [ ] `make report` regenerates the report from saved predictions.
- [ ] `python -m uvicorn app.main:app --port 8000` starts; `/docs` loads.
- [ ] Three image files are ready: one easy, one hard, one non-pet/edge case.
- [ ] A screenshot of a successful `/predict` response is saved.
- [ ] A short screen recording of the demo is saved.
- [ ] The terminal font is large; notifications are off; the browser has one tab.

### During the demo

1. Show `/health`; say "model loaded, two classes".
2. Open `/docs`; upload the easy image. Read the label and confidence, not the
   whole JSON.
3. Upload the hard image. If confidence is below your threshold, say what the
   product would do.
4. Upload the non-pet image. Show that the model still answers; explain why a
   reject class is needed.
5. Stop. Do not debug live for more than 20 seconds.

### Backup, in order

1. **Saved response:** show the screenshot and read the JSON.
2. **Recorded demo:** play the 30-second recording.
3. **Offline evidence:** `python -m src.evaluate --smoke --report-only` and open
   `reports/evaluation_report.md`.
4. **Last resort:** walk through the confusion matrix and the error table; the
   story still works without the live call.

Never say "it worked on my machine" and keep clicking. Say "the live service is
not responding; here is the saved response from the same model", then continue.

## Ten likely questions and model answers

**1. Why is your accuracy not 100%?**
"Because the test images are real and some are genuinely ambiguous. A model that
says 100% on a small sample usually has leakage, too-easy data or a metric that
hides weak classes. I report the interval and per-class recall for that reason."

**2. How do I know the test set was not used for tuning?**
"The experiment log records validation accuracy for every trial. The test script
runs once, after the final checkpoint is chosen, and writes `predictions.csv`.
Re-running the report from that file reproduces the same numbers without the
model."

**3. Why did you choose this model?**
"I compared a SmallCNN baseline with a pretrained ResNet-18 on the same split.
The baseline is cheap and easy to explain; transfer learning won on validation
accuracy per minute. I report both, not only the winner."

**4. Is the model biased?**
"I cannot claim it is not. I did not collect breed, lighting or camera slices for
the smoke run, so subgroup performance is unmeasured. The full-run plan reports
per-slice recall, and the model card lists this as a limitation."

**5. What happens with a photo of a person or a car?**
"It still returns cat or dog with some confidence, because there is no reject
class. That is why the API exposes both probabilities and the product escalates
below 0.60. A proper fix is a third 'none of these' class trained on negatives."

**6. How did you handle class imbalance?**
"I report per-class precision and recall, not only accuracy. If one class is
rare, I would add class weights or a weighted sampler and compare macro F1. The
current data is balanced by construction, so that experiment is still open."

**7. What about privacy?**
"Pet photos can reveal homes, people and GPS. The reference service does not strip
EXIF and does not store uploads; a production service must strip metadata, avoid
logging raw images and set a retention limit."

**8. Why is the log loss high when accuracy is perfect?**
"Accuracy only checks the top label. Log loss checks the probability assigned to
the true class. The model is correct but under-confident, which matters if a
product uses a threshold. Calibration is a next step."

**9. What would you do with two more weeks?**
"First, collect night and blurry images and report the slice drop. Second, add a
reject class and calibrate the threshold. Third, run a latency load test. A
bigger model is last, because the data gaps are larger than the model gap."

**10. What is the one thing you are least sure about?**
"The real-photo accuracy. The committed report is a 12-image synthetic fixture;
it proves the pipeline, not field performance. The next run on Oxford-IIIT Pet is
the number I would quote."

### If you do not know

Say: "I do not know yet. I would measure it by ___, and the decision would be
___. " That is a stronger answer than inventing a number. Write the question down
and follow up after the session.

## Rehearsal plan

| When | What | Target |
|---|---|---|
| 2 days before | Read the slides aloud with a timer | under 8:30 |
| 1 day before | Demo with the network off, twice | under 2:00 |
| Morning of | Full run-through with one peer | 7:30–8:00 |
| Before entering | Open the app, the report and the backup screenshot | ready |

## Common mistakes to avoid

- Reading the slides aloud.
- Showing a table of 20 numbers instead of two numbers and one error.
- A live demo with no fallback.
- Defending the model instead of discussing its limits.
- Ending with "thank you" instead of the one-sentence conclusion.
- Using the smoke numbers as if they were real-photo performance.

## Feedback form for peers

Give one compliment and one improvement per part:

| Part | Compliment | Improvement |
|---|---|---|
| Problem | | |
| Data | | |
| Method | | |
| Results | | |
| Limits | | |
| Demo | | |
| Next steps | | |
