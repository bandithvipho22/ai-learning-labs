# Case discussion: the invoice classifier

## The situation

An accounts-payable team deploys a classifier that routes invoices to the right
approval queue. The evaluation report says **97% overall accuracy**. In the
first month, clerks notice that **handwritten invoices** are often routed
wrongly. A separate check finds **70% accuracy on handwritten invoices**, which
are 8% of the volume.

## Who is affected?

- The supplier waiting for payment, especially small suppliers who send
  handwritten or scanned forms.
- The clerk who has to find and fix every misrouted invoice.
- The finance team, if a late-payment penalty or a duplicate payment follows.
- People whose names and bank details appear on the misrouted document.

## Questions for the group

1. Why does 97% overall accuracy coexist with 70% on handwritten invoices?
   Compute a weighted average for 92% printed and 8% handwritten to see whether
   the reported number is even plausible.
2. Which metric should the team have reported first: accuracy, per-slice recall
   or macro-F1? What would each one have revealed?
3. Is "handwritten" a legitimate slice to evaluate? Could handwriting act as a
   proxy for supplier size, region or language? What would you check next?
4. What is the cost of a false approval versus a false rejection? Does the
   answer change the threshold?
5. The model card says "invoice routing". Does that cover a second use such as
   flagging suspected fraud? What must be added to the out-of-scope section?
6. Who owns the decision to deploy? Who can override a prediction? How does a
   supplier appeal?
7. What monitoring would have caught this in week one rather than month two?

## What a responsible team does next

- Re-report results per slice with sample counts and confidence intervals.
- Route handwritten invoices to a human until a model trained on them is
  validated. Do not simply lower the threshold for everyone.
- Collect more handwritten examples with consent and check the labelling
  guideline with the clerks.
- Add the limitation to the model card and tell users what "uncertain" means.
- Track routing corrections weekly and investigate drift.
- Keep a human approval step for payments above a risk limit. Automation can
  propose; a person remains accountable.

## 30-second answer

"The overall score hid a group that the system fails. Measure every slice, send
the weak slice to a person, document the limit, and fix the data before widening
the automation."
