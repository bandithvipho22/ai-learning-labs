# Proxy features: how bias comes back after you remove a column

Removing a sensitive attribute from the table does not make a model fair. Other
columns can carry the same information in disguise. Those columns are **proxy
features**.

## A concrete image example

Suppose you do not record the site or the operator. The image still contains:

- the camera model, visible in the metadata or in the sensor noise pattern;
- the background colour of the room;
- the lighting direction and white balance;
- the JPEG compression quality of the upload pipeline;
- the file name or folder if it ever reaches the model.

If site A uses webcams under dim light and site B uses DSLRs under bright light,
then `camera` and `lighting` are proxies for `site`. A model can learn "webcam +
dim -> reject" and look accurate overall while failing one site.

## How to check

1. Slice the test set by the suspected proxy, not only by the attribute you
   removed. Show the count and a confidence interval.
2. Train a small model that predicts the sensitive group from the remaining
   features. If it is much better than chance, the features leak group identity.
3. Compare error rates, not just accuracy. A group can have the same accuracy
   but a different false-positive rate.
4. Change the proxy at test time (re-photograph with another camera, adjust the
   lighting) and measure again.

## What to do

- Collect data that breaks the correlation: the same site with several cameras,
  the same camera across sites.
- Add augmentation that changes the proxy (brightness, compression, background
  crop) and check that the gap shrinks.
- Keep the proxy columns in the evaluation metadata even if the model must not
  use them. You cannot audit what you do not record.
- Document the remaining correlation in the model card and route weak slices to
  a human.

The lesson from Module 8: fairness is a property of the whole pipeline, not of
the column you deleted.
