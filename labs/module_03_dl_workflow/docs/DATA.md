# Data used by Module 3

## Datasets

Module 3 does **not** download a public dataset. Every stage runs on a tiny
synthetic collection generated on this computer by
`labkit.make_synthetic_imagefolder`:

| Item | Value |
|---|---|
| Name | Synthetic cat/dog images |
| Source | `shared/src/labkit/data.py`, function `make_synthetic_imagefolder` |
| Size | 40-60 PNG images, 32 x 32 pixels in the smoke run |
| Licence | The repository's MIT licence; the images are generated from code |
| Citation | Not applicable; cite this repository if you reuse the generator |

The synthetic images use a different background colour and shape per class, so
a tiny network can learn the task in seconds. That keeps the focus on the
*workflow*, not on model accuracy.

## Sample annotation data

The folder `data/sample/` contains small CSV files and a labelling guideline template that
are **generated for teaching**, not real invoices:

| File | Contents |
|---|---|
| `annotator_a.csv`, `annotator_b.csv` | 40 images, four document classes, two annotators |
| `metadata.csv` | 60 rows with `file`, `label`, `group` and `date` |

These files are committed because they are a few kilobytes of text and the lab
must run without the network.

## Project data rules

1. Never commit `data/` or `outputs/`; both are ignored by git.
2. Record the source, date, camera and annotator for every image you add.
3. Check the licence before collecting. For Oxford-IIIT Pet see
   `labs/module_04_image_data/docs/DATA.md` (CC BY-SA 4.0).
4. The pipeline writes everything into `outputs/run_<timestamp>/`.

## Reproducing a pipeline run

`artifacts.json` stores the SHA-256 of every output, the git commit, the Python
version and the resolved config. Re-running the same config on the same commit
should give the same split and the same artefacts (up to timestamps).
