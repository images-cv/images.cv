# images.cv

**Discover, evaluate, and share computer vision datasets.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb)

This is the public developer entry point for [images.cv](https://images.cv):
a starter notebook, a growing library of runnable computer vision notebooks,
a Python download example, and documentation for working with images.cv
datasets in code.

## Notebook library

Each notebook opens directly in Google Colab, runs top to bottom on the free
CPU runtime by default, and needs no account, API key or credits. Every one
documents its data source and license and records the exact images, settings
and package versions it used. CI executes notebooks 02, 03, 05 and 07 on CPU
with network access blocked, each on a small committed fixture. The starter
notebook needs a live dataset download, so CI only checks it statically
(valid notebook, cleared outputs, syntax, links, badges and its copies of the
shared helpers); it is not executed in CI.

### Getting started

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [images.cv Dataset Starter](notebooks/images_cv_starter.ipynb) | Download any public images.cv dataset by slug, verify and safely extract it, explore metadata, samples and class/split counts, optional PyTorch `DataLoader`. | Free CPU. Depends on dataset size; small datasets take under a minute (estimated). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb) |

### Model training

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [02 Train YOLO Object Detection](notebooks/02_train_yolo_object_detection.ipynb) | Check YOLO box labels (negatives, missing files), deterministic split, `data.yaml`, overlays of every box, short YOLO26n training, box mAP50 and mAP50-95, predictions, checkpoint reload. Default data: the free images.cv Cat sample. | Free CPU. About 35 s on a local CPU (measured); Colab CPU not yet measured. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/feature/notebook-library/notebooks/02_train_yolo_object_detection.ipynb) (review link until merged) |
| [03 Train YOLO Instance Segmentation](notebooks/03_train_yolo_instance_segmentation.ipynb) | Polygon labels checked against PNG masks and boxes, box versus mask on the same cats, touching instances kept apart, short YOLO26n-seg training, mask mAP, rendered masks, checkpoint reload. Default data: the free images.cv Cat sample. | Free CPU. About 50 s on a local CPU (measured); Colab CPU not yet measured. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/feature/notebook-library/notebooks/03_train_yolo_instance_segmentation.ipynb) (review link until merged) |

### Data preparation

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [05 Find Bad Images and Dataset Leakage](notebooks/05_find_bad_images_and_dataset_leakage.ipynb) | Decode check, SHA-256 exact duplicates, dHash/pHash near duplicates, train/val/test leakage, tiny, blur and exposure flags; exports a keep/review/exclude manifest and reports and never deletes anything. Default data: two small images.cv bird datasets, `puffin` and `cockatoo`, downloaded by slug. | Free CPU. About 21 s on a local CPU including the download (measured); about a minute on Colab (estimated). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/feature/notebook-library/notebooks/05_find_bad_images_and_dataset_leakage.ipynb) (review link until merged) |
| 06 Fix Class Imbalance in Computer Vision | Real-only baseline versus weighted loss or sampling on a deliberately imbalanced set. | - | Planned |
| [07 Convert COCO to YOLO Annotations](notebooks/07_convert_coco_to_yolo.ipynb) | COCO boxes to YOLO labels and `data.yaml` with an explicit class map; keeps empty images and splits, reports every skipped or clipped annotation, checks the result against the sample's own YOLO labels and the Ultralytics loader, exports a ZIP. Default data: the free images.cv Cat sample. | Free CPU. About 5 s on a local CPU including the 5.6 MB download (measured). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/feature/notebook-library/notebooks/07_convert_coco_to_yolo.ipynb) (review link until merged) |

### Evaluation

| Notebook | What it will do | Status |
|---|---|---|
| 08 Analyze Why Your Model Makes Mistakes | Confusion matrix, per-class metrics and an error gallery from a predictions file. | Planned |

### Research

| Notebook | What it will do | Status |
|---|---|---|
| 04 Do Synthetic Images Improve Accuracy? | Reproducible TrashNet real-only versus real-plus-synthetic comparison. Published only once the underlying experiment has measured results. | Planned |

### How the notebooks are built

- Shared download, checksum, safe-extraction and manifest code lives in one
  standard-library-only file, [`notebooks/_shared/imagescv_nb.py`](notebooks/_shared/imagescv_nb.py).
  Numbered notebooks load it from your checkout or from GitHub at a pinned
  git ref, and refuse to run if its SHA-256 differs from the pinned value.
  The starter keeps verbatim copies of the few helpers it needs so it stays
  self-contained; CI fails if those copies drift.
- Test fixtures live under [`notebooks/fixtures/`](notebooks/fixtures/), each
  with a manifest (source, license, attribution, SHA-256, class, split,
  role) and a README describing how it was made.
- CI ([`.github/workflows/validate-notebook.yml`](.github/workflows/validate-notebook.yml))
  checks every notebook for validity, cleared outputs and syntax, scans for
  keys and signed URLs, checks links, badges, pins and manifests, runs the
  helper unit tests, and executes notebooks 02, 03, 05 and 07 on CPU with
  network access blocked. A green CI run shows the code paths work on the
  small fixtures; it is not a measure of model quality.
- The test suite passes in a fresh virtual environment with exactly the CI
  pins (CPU torch 2.11.0, torchvision 0.26.0, then
  [`tests/requirements.txt`](tests/requirements.txt): Ultralytics 8.4.264,
  NumPy 2.2.6, Pillow 11.3.0, matplotlib 3.10.6) on Python 3.13, checked
  locally on Windows. CI installs the same pins on Python 3.11 (Linux).

## 1. Overview

images.cv hosts **3,000+ labeled classes across 2M+ images**, searchable
and downloadable for machine learning and computer vision work. It is
developing into a community platform for computer vision datasets - not
just a static directory - with dataset search, per-dataset trust/quality
signals, public profiles, collections, and a dataset submission flow, in
addition to the free hosted dataset catalog this repo's notebook downloads
from.

## 2. Why images.cv

- Free, searchable, labeled image datasets spanning everyday objects,
  animals, food, vehicles, and hundreds of other categories.
- A real, working, **anonymous** download path - no account required to
  pull a dataset (see [§5](#5-dataset-package-structure) and the notebook).
- A growing set of community features (below) built around dataset
  discovery and reuse, not just hosting.

## 3. Explore datasets

Browse and search the catalog at [images.cv](https://images.cv). Every
dataset has a short **slug** (its key, e.g. `pug`, `golden_pheasant`)
visible in its URL - that's what you'll use to download it via the
notebook or the Python example.

## 4. Community platform

Confirmed, live site features beyond the dataset catalog itself:

- **Search and discovery** - full dataset search.
- **Dataset trust/quality summary** - each dataset page shows a computed
  trust/quality signal for that dataset.
- **Public profiles** - `images.cv/users/<username>`.
- **Collections** - create and browse curated sets of datasets.
- **Dataset submission/upload** - contribute your own dataset (requires an
  account).
- **Community dataset pages** - a separate, community-contributed dataset
  surface alongside the main catalog.

> Some of these features (e.g. community-contributed dataset hosting) are
> present in the product but not yet enabled for general public use - this
> repository only documents and downloads from what's actually live and
> anonymous today. See `docs/dataset-package-format.md` for the exact
> download flow and package contents.

## 5. Dataset package structure

**The free catalog download is a classification (ImageFolder) package:
images only.** It contains no bounding-box, mask, COCO, or YOLO annotation
data.

```
images.cv_<id>/
  meta.json
  data/
    train/<label>/<file>.jpg
    val/<label>/<file>.jpg
    test/<label>/<file>.jpg
```

> For some datasets (for example Cat), **bounding boxes and segmentation
> masks are sold as paid add-ons** on the dataset page, in YOLO, COCO and
> PNG mask formats. A free sample shows the exact layout before you buy;
> see [`docs/dataset-package-format.md` section 5](docs/dataset-package-format.md#5-bounding-boxes-and-segmentation-masks).
> As with any labels, review them for your use case before production use.

**Dataset licenses vary.** Review the license and attribution requirements
shown for each dataset on its images.cv page before using or
redistributing it. This does not imply the repository's own software
license (see [§12](#12-license)) covers any dataset's contents.

## 6. Open a dataset in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb)

Open any dataset page on images.cv and select **Open in Colab**. The
dataset name is copied automatically. Paste it into the notebook's
`DATASET_SLUG` field, then run the notebook cells in order.

If you open the notebook directly (via the badge above, without coming
from a dataset page first), browse the [images.cv](https://images.cv)
catalog, copy a dataset's slug, and paste it into `DATASET_SLUG` yourself
- the notebook ships with a placeholder value and will not run against a
real dataset until you do this.

The starter notebook downloads the chosen dataset by slug, verifies and
safely extracts it, explores its metadata/images/class distribution, and
visualizes bounding boxes/masks/COCO/YOLO annotations when a package
actually includes them. See
[`docs/notebook-usage.md`](docs/notebook-usage.md) for a full walkthrough,
timing expectations, and troubleshooting.

## 7. Python example

```bash
pip install -r requirements.txt
python examples/download_dataset.py --dataset pug --output ./datasets/pug
```

See [`examples/download_dataset.py`](examples/download_dataset.py) for a
CLI version of the same download → verify → extract → inspect flow used by
the notebook, including `--force` and `--metadata-only`.

## 8. Annotation formats

- **Free catalog download:** images only (`data/{train,val,test}/<label>/`),
  described above.
- **Paid box and mask add-ons (some datasets):** YOLO detection labels,
  YOLO segmentation polygons, one PNG mask per object instance, COCO
  (boxes and segmentation) and per-image JSON. The layout is in
  [`docs/dataset-package-format.md` section 5](docs/dataset-package-format.md#5-bounding-boxes-and-segmentation-masks),
  with a free 50-photo Cat sample. Notebooks 02, 03 and 07 read that sample
  by default, and the starter notebook shows these annotations when a
  package includes them.

## 9. Contributing

Suggestions and pull requests are welcome - notebook improvements, docs
fixes, or the Python example. Keep new notebooks/examples honest about
what the live API actually returns; don't assume a package contains a
format it does not include.

Before opening a pull request, run the same checks as CI (CPU only, no
network needed for the tests themselves):

```bash
pip install -r tests/requirements.txt   # plus torch and torchvision
python tools/validate_repo.py
python -m pytest -q tests
```

Commit notebooks with outputs cleared. If you change
`notebooks/_shared/imagescv_nb.py` or a fixture, update the matching
`*_SHA256` pin in the notebooks that use it; `tools/validate_repo.py`
reports stale pins.

## 10. Reporting issues

Open an issue in this repository for problems with the notebook, the
Python example, or the docs here. For dataset content issues (wrong
label, broken image, etc.), use images.cv's own site tools.

## 11. Project links

- Site: [images.cv](https://images.cv)
- Dataset categories: [images.cv/computer-vision-dataset-categories](https://images.cv/computer-vision-dataset-categories)
- How to use: [images.cv/how-to-use](https://images.cv/how-to-use)
- FAQ: [images.cv/faq](https://images.cv/faq)
- Contact: [images.cv/contact](https://images.cv/contact)

## 12. License

The code and documentation written for this repository (notebooks,
`notebooks/_shared/`, `examples/`, `tools/`, `tests/`, `docs/`) are released
under the [MIT License](LICENSE).

Third-party files keep their own licenses, as stated in each fixture's
manifest and README under `notebooks/fixtures/`. Datasets on images.cv are not
covered by this license: each keeps the license shown on its images.cv page.
The images.cv name and logo, and pretrained model weights that notebooks
download, follow their owners' terms.
