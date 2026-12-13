# Lab 4.2 — Collection, labeling and organisation

**Handbook lesson:** 4.2 Image dataset collection, labeling and organization.

**Purpose:** turn a pile of photos into an ImageFolder dataset with a labels.csv
that records the story of every image, and understand the three label types:
class, box and mask.

## Run

```bash
# no network: 24 synthetic images per class
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --smoke

# real Oxford-IIIT Pet (about 800 MB once)
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --per-class 200

# five breeds instead of cat/dog
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --breeds 5 --per-class 60

# label types from a trimap, offline or with the real data
uv run python labs/lab_4_2_collection_labeling/label_types.py --smoke
uv run python labs/lab_4_2_collection_labeling/label_types.py
```

## What you should see

`build_dataset.py` prints the class counts, the first rows of
`data/<name>/labels.csv`, and the ImageFolder mapping:

```text
classes      : ['cat', 'dog']
class_to_idx : {'cat': 0, 'dog': 1}
```

It writes `outputs/lab_4_2/dataset_preview.png`: one row of labelled images.
Smoke mode writes `outputs/lab_4_2/dataset_smoke/`; the real build writes
`data/pets_binary/` or `data/pets_breeds/`. The CSV columns are
`file,label,source,date,camera,annotator`.

`label_types.py` prints the class derived from the mask (`pet_present`), the box
from the pet pixels, and writes `outputs/lab_4_2/label_types.png` with four
panels: photo, trimap, box and overlay. Trimap values are 1 pet, 2 background,
3 border.

## Exercises

1. **Easy:** open `labels.csv` and count images per `camera`. Why might an
   uneven count matter for the next split?
2. **Medium:** add a `notes` column to `labels.csv` and record one edge case
   (blurry, two objects, rotated). Does the CSV still load in pandas?
3. **Hard:** write the bbox-to-YOLO conversion: centre x, centre y, width and
   height, all divided by image size. Test it on the printed box.
