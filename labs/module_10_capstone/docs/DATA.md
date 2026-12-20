# Data used by the capstone

The project uses the real Oxford-IIIT Pet dataset. No image data is committed to
git.

## Oxford-IIIT Pet

- **Name:** Oxford-IIIT Pet Dataset.
- **Source:** <https://www.robots.ox.ac.uk/~vgg/data/pets/>
- **Download:** handled by `torchvision.datasets.OxfordIIITPet` through
  `labkit.prepare_pets_mini`, into `data/oxford-iiit-pet` (raw cache) and
  `data/pets_mini` (prepared ImageFolder split).
- **Size:** about 800 MB for the full dataset. The mini copy keeps 200 images per
  class by default, giving 400 photos total: 280 train / 60 validation / 60 test
  (140 / 30 / 30 per class).
- **Classes:** the reference task uses the two species, `cat` and `dog`, drawn
  across the Oxford-IIIT Pet cat and dog breeds. The dataset also provides 37
  breeds; see `docs/PROJECT_IDEAS.md` for a fine-grained alternative.
- **Layout:** `data/pets_mini/train|val|test/<class>/*.jpg`.
- **Licence:** CC BY-SA 4.0. The images keep this licence; the repository code is
  MIT. Check the official page before redistributing.
- **Citation:**

  > O. M. Parkhi, A. Vedaldi, A. Zisserman. *Cats and Dogs.* IEEE Conference on
  > Computer Vision and Pattern Recognition (CVPR), 2012.

- **Split:** created by `labkit.prepare_pets_mini` with a fixed seed, 70% train /
  15% validation / 15% test, stratified by class. The test split is opened once,
  after the final model is chosen.
- **Command:** `python -m src.data --config configs/smallcnn.yaml` (add `--force`
  to rebuild the split).
- **Current status:** the dataset and split are downloaded locally. The current
  model is ResNet-18 with 80.0% test accuracy on the 60-image test split.

## Rules

1. **No data in git.** `data/` is ignored; only `data/.gitkeep` belongs in the
   repository.
2. **No weights in git.** `models/best.pt` is generated; only
   `models/model_meta.json` is committed.
3. **Licence first.** Record the source, licence and citation in your own README
   before downloading a new dataset (`docs/PROJECT_IDEAS.md` lists five options).
4. **Test once.** The test split is not used for tuning, threshold selection or
   model choice.
5. **Tests use the prepared real data.** Run `src.data` first; tests do not
   download data.

## Privacy

Pet photos can contain people, homes and GPS coordinates. Strip EXIF/GPS before
upload in a real service, do not log raw images, and set a retention limit. The
reference API validates the file and does not persist uploads, but it does not
strip metadata; see `final_project/docs/LIMITATIONS.md`.
