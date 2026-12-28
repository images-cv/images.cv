# images.cv

**Run practical computer vision workflows using free images.cv datasets.**
Explore datasets, train a YOLO detector or segmentation model, find bad
images and leakage, and convert COCO annotations to YOLO. Open an example
in Colab to get started.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb)

This is the public developer entry point for [images.cv](https://images.cv):
a starter notebook, a growing library of runnable computer vision notebooks,
a Python download example, and documentation for working with images.cv
datasets in code.

## Notebook library

The notebooks run on free Colab CPU runtimes. Run the example datasets for
free without an images.cv account or API key. Download other datasets using a
free API key. Each notebook opens with its example preconfigured: `puffin` in
the starter, `puffin` and `cockatoo` in 05, the Cat sample in 02, 03 and 07.
The examples are free **with their fixed options** only; any other dataset,
or an example with other options (for example `puffin` at another resolution
or split), needs the key. No images.cv account is needed for the examples,
but Google may ask you to sign in to run Colab.

To download another catalog dataset (in the starter or notebook 05), create a
free key at [images.cv/dashboard/api-keys](https://images.cv/dashboard/api-keys)
and add it in Colab Secrets (key icon in the left sidebar) as `IMAGESCV_API_KEY` with
Notebook access switched on. It is the same key and daily limit (25 downloads
per account) as the imagescv Python library. Without a key, a notebook stops
with these steps before it sends any request. Free Colab may allow only one
active session, so close other notebooks' runtimes before starting another.

**What data each notebook needs.** A normal images.cv catalog download has
images in class folders (`data/<split>/<label>/`) and no annotation labels.
That is what the starter and notebook 05 read. Notebooks 02, 03 and 07 need
labels that a catalog ZIP does not contain: 02 needs YOLO box labels, 03
needs YOLO polygon labels, and 07 needs COCO boxes plus the matching images.
To use your own images (or a catalog download) there, label them first, for
example with the free [Image annotator](https://images.cv/tools/image-annotator)
on images.cv (boxes, polygons and click-to-segment AI polygons in your
browser; it exports a ZIP with the images and YOLO or COCO labels), or
convert existing box labels between YOLO, COCO and Pascal VOC with the free
[Annotation converter](https://images.cv/tools/annotation-converter). For the
Cat dataset only, boxes and masks are also available as a paid add-on:
[images.cv/annotated-datasets/cat](https://images.cv/annotated-datasets/cat).

Every notebook documents its data source and license and records the exact
images, settings and package versions it used. CI executes notebooks 02, 03, 05 and 07 on CPU
with network access blocked, each on a small committed fixture. The starter
notebook needs a live dataset download, so CI only checks it statically
(valid notebook, cleared outputs, syntax, links, badges and its copies of the
shared helpers); it is not executed in CI.

### Getting started

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [images.cv Dataset Starter](notebooks/images_cv_starter.ipynb) | Download a public dataset supported by the images.cv catalog download API: the example `puffin` out of the box, or any dataset key copied from its page with a free API key; verify and safely extract it, explore metadata, samples and class/split counts, optional PyTorch `DataLoader`. | Free CPU. Under 1 min with the example `puffin` (measured on a free Colab CPU runtime, Dec 2026); other datasets depend on their size. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb) |

### Model training

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [02 Train YOLO Object Detection](notebooks/02_train_yolo_object_detection.ipynb) | Check YOLO box labels and decode every image (negatives, missing files, cut-off images), keep a supplied test split or make a deterministic split, `data.yaml`, overlays of every box, short YOLO26n training, box mAP50 and mAP50-95, predictions, checkpoint reload. Default data: the free images.cv Cat sample. Your own data: images with YOLO box labels (a catalog download has no labels; see above). | Free CPU. 138 s, training 102 s (measured on a free Colab CPU runtime, Dec 2026). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/02_train_yolo_object_detection.ipynb) |
| [03 Train YOLO Instance Segmentation](notebooks/03_train_yolo_instance_segmentation.ipynb) | Polygon labels checked against PNG masks and boxes, box versus mask on the same cats, touching instances kept apart, short YOLO26n-seg training, mask mAP, rendered masks, checkpoint reload. Default data: the free images.cv Cat sample. Your own data: images with YOLO polygon labels (a catalog download has no labels; see above). | Free CPU. 193 s, training 146 s (measured on a free Colab CPU runtime, Dec 2026). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/03_train_yolo_instance_segmentation.ipynb) |

### Data preparation

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| [05 Find Bad Images and Dataset Leakage](notebooks/05_find_bad_images_and_dataset_leakage.ipynb) | Decode check, SHA-256 exact duplicates, dHash/pHash near duplicates, train/val/test leakage, tiny, blur and exposure flags; exports a keep/review/exclude manifest and reports; never edits or deletes your original images (an optional cleaned copy goes to a separate output folder). Default data: two small images.cv bird datasets, `puffin` and `cockatoo` (example packages, no key). Your own data: images in class folders, like a catalog download. | Free CPU. 17 s including the download (measured on a free Colab CPU runtime, Dec 2026). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/05_find_bad_images_and_dataset_leakage.ipynb) |
| [07 Convert COCO to YOLO Annotations](notebooks/07_convert_coco_to_yolo.ipynb) | COCO boxes to YOLO labels and `data.yaml` with an explicit class map; keeps empty images and splits, reports every skipped or clipped annotation, checks the result against the sample's own YOLO labels and, optionally, the Ultralytics loader (skipped when Ultralytics is not installed; `ULTRALYTICS_CHECK = "install"` installs it), exports a ZIP. Default data: the free images.cv Cat sample. Your own data: COCO box annotations plus the matching images (a catalog download has no labels; see above). | Free CPU. Under 10 s including the 5.6 MB download (measured on a free Colab CPU runtime, Dec 2026). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/07_convert_coco_to_yolo.ipynb) |

### How the notebooks are built

- Shared download, checksum, safe-extraction and manifest code lives in one
  standard-library-only file, [`notebooks/_shared/imagescv_nb.py`](notebooks/_shared/imagescv_nb.py).
  Numbered notebooks load it from your checkout or from GitHub at a pinned
  commit (not a branch, so older copies keep working after the helper
  changes), and refuse to run if its SHA-256 differs from the pinned value.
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

images.cv hosts labeled image datasets, searchable and downloadable for
machine learning and computer vision work: 3,300+ classes and 2.2M+ images on
images.cv (as shown on the site, December 2026). Besides the free dataset catalog
the notebooks here download from, it has community features such as dataset
search, per-dataset trust summaries, public profiles, collections and
community-shared datasets (see [section 4](#4-community-platform)).

## 2. Why images.cv

- Free, searchable, labeled image datasets spanning everyday objects,
  animals, food, vehicles, and hundreds of other categories.
- Free example packages that download without an account or API key, and a
  free API key for any other catalog dataset (see
  [§6](#6-open-a-dataset-in-colab) and [§7](#7-python-example)).
- A growing set of community features (below) built around dataset
  discovery and reuse, not just hosting.

## 3. Explore datasets

Browse and search the catalog at [images.cv](https://images.cv). Every
catalog dataset has a **key** (also called its slug), for example `puffin`
or `golden_pheasant`; that's what you use to download it with the notebooks
or the Python example. Copy it with **Copy for Colab** on the dataset page.
The key is not always the end of the page URL: the page
`https://images.cv/dataset/golden-pheasant-image-classification-dataset`
has the key `golden_pheasant`.

## 4. Community platform

Live on the site and open without an account:

- **Search and discovery** - [dataset search](https://images.cv/search-labeled-image-dataset).
- **Dataset trust summary** - each catalog dataset page shows a trust
  summary for that dataset.
- **Public profiles** - `images.cv/users/<username>`.
- **Collections** - [browse](https://images.cv/collections) curated sets
  of datasets.
- **Community datasets** - [browse](https://images.cv/community-dataset)
  datasets shared by users.

Needs an images.cv account:

- **Creating a collection.**
- **Sharing (uploading) a dataset** - see
  [Share a dataset](https://images.cv/submit-dataset).

This repository only downloads from the catalog download API (the fixed
example packages, or any catalog dataset with a free API key). Community
datasets are not available through that API, so the notebooks
and the Python example cannot download them. See
`docs/dataset-package-format.md` for the exact download flow and package
contents.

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

Run the example datasets for free without an images.cv account or API key.
Download other datasets using a free API key.

The starter opens with the example dataset `puffin` selected (free with its
default options: `size_128`, color, split 70/15/15), so **Runtime > Run all**
works right away. To explore another dataset, open its
page on images.cv, click **Copy for Colab** to copy the dataset key, then
**Open in Colab**. Paste the key into the notebook's `DATASET_SLUG` field,
add your free API key (create it at
[images.cv/dashboard/api-keys](https://images.cv/dashboard/api-keys), then
in Colab: key icon in the left sidebar, **Add new secret**, name
`IMAGESCV_API_KEY`, Notebook access on) and run the notebook cells in order.
Without a key, the notebook stops before it sends any request and shows these
steps.

The starter notebook downloads the chosen dataset by its key, verifies and
safely extracts it, explores its metadata/images/class distribution, and
visualizes bounding boxes/masks/COCO/YOLO annotations when a package
actually includes them. See
[`docs/notebook-usage.md`](docs/notebook-usage.md) for a full walkthrough,
timing expectations, and troubleshooting.

## 7. Python example

```bash
pip install -r requirements.txt
# Example dataset with its fixed options: no account, key or API request.
python examples/download_dataset.py --dataset puffin --output ./datasets/puffin
# Any other dataset (or puffin with other options) needs your free API key
# (get one at https://images.cv/dashboard/api-keys). Read it without echo so
# it stays out of your shell history, then export it for the script:
read -rs IMAGESCV_API_KEY && export IMAGESCV_API_KEY
python examples/download_dataset.py --dataset golden_pheasant --output ./datasets/golden_pheasant
# Or type it at a hidden prompt (also works on Windows):
python examples/download_dataset.py --dataset golden_pheasant --ask-api-key
```

See [`examples/download_dataset.py`](examples/download_dataset.py) for a
CLI version of the same download → verify → extract → inspect flow used by
the notebooks, including `--force` and `--metadata-only` (no key needed).
Downloads are cached per dataset and option set; a cached package is reused
only after its CRC, options and bytes are checked again. `--api-key` still
works, but a key typed on the command line can end up in your shell history
and the process list, so the script warns; prefer the environment variable or
`--ask-api-key`. The key is only sent to `https://api.images.cv` and never
with the ZIP download. For a full Python client, use the
[imagescv library](https://pypi.org/project/imagescv/) (`pip install imagescv`).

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
- **Your own labels:** the free
  [Image annotator](https://images.cv/tools/image-annotator) exports YOLO
  boxes, YOLO polygons or COCO together with the images, the input notebooks
  02, 03 and 07 need (see [Notebook library](#notebook-library)).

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
`*_SHA256` pin in the notebooks that use it, then pin `HELPER_REF` to the
commit that has those files, as described in
[`docs/helper-pinning.md`](docs/helper-pinning.md); `tools/validate_repo.py`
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
