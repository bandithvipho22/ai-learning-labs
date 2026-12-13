# Five alternative public image-classification projects

The capstone reference project classifies cats and dogs. If you want a different
task, choose one of these. Each entry records the licence **as listed by the
dataset authors at the time of writing**; licences can change and mirrors can be
wrong, so open the official page and record the licence in your own README before
you download anything.

## Quick comparison

| # | Task | Classes | Images | Difficulty | Licence | Best for |
|---|---|---|---|---|---|---|
| 1 | Pet breeds | 37 | ~7,400 | Medium | CC BY-SA 4.0 | Fine-grained comparison, ethics of breed labels |
| 2 | Satellite land use | 10 | ~27,000 | Easy–medium | MIT | Geography slices, small images, fast training |
| 3 | Recycling materials | 6 | ~2,500 | Easy | MIT | Clear user story, class imbalance, deployment |
| 4 | Food dishes | 101 (or 10) | ~101,000 | Hard | Research terms; verify | Transfer learning at scale, long-tail labels |
| 5 | Skin lesions | 7 | ~10,000 | Hard + high stakes | CC BY-NC 4.0 | Ethics discussion, imbalance, why not to deploy |

---

## 1. Pet breeds (fine-grained)

- **Question:** which breed is this cat or dog?
- **Dataset:** Oxford-IIIT Pet, 37 breeds, about 200 images per breed.
- **Licence:** CC BY-SA 4.0. Cite Parkhi, Vedaldi and Zisserman (2012).
- **Suggested classes:** start with 5 visually distinct breeds, for example
  Beagle, Persian, Siamese, Boxer and Sphynx. Add breeds only after the pipeline
  works.
- **Difficulty:** medium. The images are real photos, but some breeds differ only
  by ear shape or coat pattern.
- **Risks:** breed labels are human constructs and can be wrong; pedigree bias
  means mixed-breed animals are under-represented; a "breed classifier" can be
  misused for identification. Report per-breed recall, not only accuracy.
- **Why it fits:** it reuses the reference data loader and tests, but forces a
  real error analysis.

Official page: <https://www.robots.ox.ac.uk/~vgg/data/pets/>

## 2. Satellite land use

- **Question:** what land use does this Sentinel-2 patch show?
- **Dataset:** EuroSAT, 10 classes (annual crop, forest, herbaceous vegetation,
  highway, industrial, pasture, permanent crop, residential, river, sea/lake),
  about 27,000 64 × 64 patches.
- **Licence:** MIT (EuroSAT repository). Sentinel-2 imagery has its own
  Copernicus terms; check both.
- **Suggested classes:** all 10, or merge similar classes into 5.
- **Difficulty:** easy–medium. Small images train fast; the hard part is
  geography, not compute.
- **Risks:** the patches are not a random sample of the planet; one region can
  dominate. Cloud cover, season and label noise create errors. A model can learn
  country-specific colours instead of land use. Report per-class recall and a
  held-out-region slice.
- **Why it fits:** excellent for the 8 GB contract and for a map-style demo.

Official page: <https://github.com/phelber/EuroSAT>

## 3. Recycling materials

- **Question:** which recycling stream does this item belong to?
- **Dataset:** TrashNet, 6 classes (glass, paper, cardboard, plastic, metal,
  general trash), about 2,500 images on a white background.
- **Licence:** MIT (TrashNet repository); verify the image provenance.
- **Suggested classes:** all 6, or 4 useful streams (paper, glass, plastic,
  metal).
- **Difficulty:** easy. Small dataset, clear studio backgrounds.
- **Risks:** white-background images do not match a phone photo at a bin. The
  "trash" class is a catch-all. Class counts are uneven. A deployed model could
  give false confidence about recycling rules, which vary by city. Add a reject
  class and a "check your local rules" message.
- **Why it fits:** strong user story, clear deployment demo, honest domain-shift
  discussion.

Official page: <https://github.com/garythung/trashnet>

## 4. Food dishes

- **Question:** which dish is in this photo?
- **Dataset:** Food-101, 101 classes, 1,000 images per class (750 train / 250
  test), web photos.
- **Licence:** the official page describes research use; it does not use one
  standard open licence. **Verify the terms before use** and do not redistribute
  the images.
- **Suggested classes:** pick 10 cuisines or dish families, for example pizza,
  sushi, ramen, burger, salad, pasta, steak, soup, dessert, breakfast.
- **Difficulty:** hard. Fine-grained, long-tailed, noisy labels and people or
  text in images.
- **Risks:** web images can contain faces, logos and location cues; licence
  ambiguity; 101-way accuracy looks impressive but hides weak classes. Use
  macro F1 and per-class recall.
- **Why it fits:** a realistic transfer-learning scale-up, but only if you have
  the time and disk. Start with 10 classes.

Official page: <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>

## 5. Skin lesions (high stakes — ethics first)

- **Question:** which of seven lesion types does this dermatoscopic image show?
- **Dataset:** HAM10000, about 10,000 dermatoscopic images, 7 classes.
- **Licence:** CC BY-NC 4.0 (non-commercial). Confirm on the official page.
- **Suggested classes:** all 7, but do **not** build a diagnostic claim. Use the
  project to study imbalance, skin-tone bias, calibration and refusal.
- **Difficulty:** hard, and high stakes. Melanoma is rare in the data, so accuracy
  is misleading; use sensitivity, specificity, per-class recall and calibration.
- **Risks:** a wrong prediction can delay care; the dataset is not representative
  of all skin tones; dermatoscopes and clinical populations differ from phone
  cameras. This project must not be deployed, must carry a prominent "not a
  medical device" warning, and must be reviewed by a clinician if it leaves the
  classroom.
- **Why it fits:** the best dataset for a responsible-AI discussion, and a clear
  example of why "high accuracy" is not the goal.

Official page: <https://www.isic-archive.com/> (HAM10000 is distributed through
the ISIC archive and Kaggle mirrors; read the terms on the source you use).

---

## How to choose

| If you want… | Choose |
|---|---|
| A safe extension of the reference project | Pet breeds |
| A fast CPU/8 GB run with a geographic angle | Satellite land use |
| A clear demo and a domain-shift lesson | Recycling materials |
| A harder transfer-learning challenge | Food dishes (10 classes) |
| A serious ethics discussion | Skin lesions, with clinician review |

## Non-negotiable checks before you start

- [ ] The official licence allows your use (coursework, non-commercial, research).
- [ ] You can download the data without an account you do not have.
- [ ] The dataset fits your disk and time budget.
- [ ] You can name at least three risks and one slice you will report.
- [ ] The task is legal, ethical and does not require a professional licence.
- [ ] You will not commit the images, only the code and metadata.

## Record it in your README

```markdown
## Data
- Name:
- Source URL:
- Licence:
- Citation:
- Classes and counts:
- Split: 70/15/15, stratified, seed 42
- Known gaps and risks:
```

If you cannot fill every line, you are not ready to download. Ask your trainer.
