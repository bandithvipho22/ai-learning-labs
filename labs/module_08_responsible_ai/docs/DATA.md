# Data for Module 8

No dataset is committed and no lab in this module needs the network. All data
is generated locally so the exercises run on a train, a plane or a locked-down
laptop.

## Generated data

| Folder | Created by | Contents | Licence |
|---|---|---|---|
| `outputs/lab_8_1/reg_data/` | Lab 8.1 notebook | 2 classes x 24 images, train/val/test, 48 px PNG | repository code |
| `outputs/lab_8_1/leaky_demo/` | Lab 8.1 notebook | 36 images with planted duplicates, shared groups and label names in file names, plus `meta.csv` | repository code |
| `outputs/lab_8_2/imbalance_data/` | Lab 8.2 notebook | 95/5 image folders and `meta.csv` with camera and lighting slices | repository code |
| `outputs/lab_8_3/privacy_demo/photo_with_gps.jpg` | Lab 8.3 notebook | demo JPEG with camera, author, timestamp and GPS EXIF | repository code |

The synthetic images come from `labkit.make_synthetic_imagefolder` and
`labkit.make_synthetic_image`. Each class has a different colour and shape, so
a small model can learn a real (if easy) signal. The planted-leak demo is
generated directly with NumPy and Pillow.

## Metadata

`meta.csv` has one row per image:

| Column | Meaning |
|---|---|
| `image_id` | Relative path such as `test/normal/normal_0003.png` |
| `split` | `train`, `val` or `test` |
| `label` | Class name |
| `group` | Synthetic group id used by the leakage checks |
| `camera` | Synthetic slice: `phone`, `dslr` or `webcam` |
| `lighting` | Synthetic slice: `bright`, `dim` or `backlit` |

The slice labels are synthetic and deliberately unbalanced. They exist to
teach the method; they are not claims about real cameras.

## Using real images instead

Copy an ImageFolder dataset into `data/` with this layout:

```text
data/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/*.jpg
  meta.csv
```

Keep the same `image_id` convention (`split/class/file.jpg`) so the audit can
join predictions to metadata. Run the leakage checks before trusting any score.
If you use Oxford-IIIT Pet, cite:

> A. Khosla, N. Jayadev, B. Yao, A. Torralba, "Novel Dataset for Fine-Grained
> Image Categorization", ICCV Workshops, 2011. Dataset licence: CC BY-SA 4.0.
> <https://www.robots.ox.ac.uk/~vgg/data/pets/>

Never commit images, predictions or model weights. `data/` and `outputs/` are
ignored by git.
