# Labelling guideline — Invoice types (template)

**Task:** assign exactly one class to each scanned invoice page.
**Version:** 1.0 · **Owner:** finance data team · **Last review:** 2026-01-15

A label is a promise. Two people reading this guide should reach the same label
for the same page. Keep this file next to the data and update the version
number whenever a rule changes.

## 1. What counts as an invoice

A page is an invoice when it has a supplier name, a date, at least one line item
and a total amount. Delivery notes, receipts and packing slips are **not**
invoices unless they carry a payable amount and an invoice number.

## 2. Classes

| Class | Definition | Example images (describe or link) |
|---|---|---|
| `standard` | Printed or scanned invoice in the expected template, one currency, machine-readable amounts. | 3 examples: archive_2025/0001, 0142, 0899 |
| `credit_note` | A document that reduces a previous invoice; usually has a negative total or the words "credit note". | 3 examples: archive_2025/0310, 0311, 0455 |
| `foreign_currency` | An invoice whose total is not in the company's base currency, even if the layout is standard. | 3 examples: archive_2025/0520, 0521, 0602 |
| `handwritten` | Any invoice where the supplier, line items or total are handwritten, in whole or in part. | 3 examples: scans/hw_01, hw_02, hw_03 |

Use the class folder name exactly as written: lower case, underscore instead of
spaces. `CreditNote`, `credit note` and `credit_note` are three different
folders to the computer.

## 3. Decision order (edge cases)

Apply the rules in order and stop at the first match:

1. If any essential field is handwritten → `handwritten`.
2. Else if the document is a credit note → `credit_note`.
3. Else if the total is in another currency → `foreign_currency`.
4. Else → `standard`.

This order matters. A handwritten credit note is labelled `handwritten`, not
`credit_note`. Write the order down so two annotators make the same choice.

## 4. Hard cases

| Situation | Label | Why |
|---|---|---|
| Page is blank, unreadable, or a duplicate of another page | **skip** and log the reason | It carries no usable signal. Never guess. |
| Photo is rotated 90° but readable | the content class | Rotation is not a class; fix orientation during preparation. |
| Two invoices on one page | **skip** and log "two invoices" | One label per image. Crop and re-submit if needed. |
| Stamp covers the total | **skip**, reason "total unreadable" | The amount is the evidence for the class. |
| Mixed currency but total in base currency | `standard` | Rule 3 looks at the total, not the line items. |

## 5. How to label

1. Open the image at full size; do not label from a thumbnail.
2. Read the decision order above.
3. Choose one class. If none fits, use **skip** plus a reason.
4. Record `image`, `label`, `annotator`, `date` in the CSV.
5. Do not change another person's labels. Disagreements go to the reviewer.

## 6. Quality check

- Every class has 3-5 example images in the table above.
- Two annotators label the same 40 images independently.
- Run `labs/lab_3_2_data_strategy.ipynb` to compute Cohen's kappa.
- Cohen's kappa below 0.60 → rewrite the unclear rule and re-label.
- Keep the old guideline version so older labels can be explained later.
