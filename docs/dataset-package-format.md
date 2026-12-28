# Dataset package format

This document describes exactly what a dataset download from
[images.cv](https://images.cv) contains, and the layout of the optional box
and mask packages. It was checked by running a real, anonymous download
against production (`https://api.images.cv`) and unzipping the result.

## 1. How a download actually happens today

There is no single "give me a file" endpoint. A dataset download is an
asynchronous job:

1. `POST /download_images` - submits a packaging job for one dataset
   category (`categories: [slug]`) with your chosen options (image size,
   color mode, train/val/test split, optional augmentations). Returns
   `{"data": {"link_id": "<the id you sent>"}}`.
2. `POST /get_link` with `{"link_id": ...}` - poll this every few seconds.
   While the job is running, `data.public_url` is empty. Once the ZIP is
   ready, the same call returns `data.public_url` pointing at the finished
   archive.
3. `GET` the `public_url` directly. It is a **plain public HTTPS URL**, not
   a signed URL - it does not expire and there is no redirect chain
   involved.

Both `/download_images` and `/get_link` work **anonymously** - no API key,
login, or auth header is required or sent by the production frontend.

There is no dataset "version" concept on this flow (no `latest` alias, no
version field in the response) - every package is built from
whatever images currently belong to that category. A near-identical repeat
request (same slug/size/color/split/augmentations) may return instantly,
because a finished package with the same options can be reused. This is
expected, not a bug.

**Operational gotcha:** the API has automated-traffic protection, so a
well-formed request can still be refused with an HTML page and HTTP 403. The
notebooks and `examples/download_dataset.py` identify themselves with their
own User-Agent (`imagescv-notebooks/<version>`), send the free API key
(`X-API-Key`) only to `https://api.images.cv`, do not follow redirects on API
calls, download the finished ZIP without the key, and treat an HTML/non-ZIP
response as an error rather than silently corrupting a `.zip` file. See
`docs/notebook-usage.md` for the exact symptom.

## 2. Dataset identifiers ("slugs")

A dataset is identified by its category **key**, e.g. `"puffin"`,
`"golden_pheasant"`. On the website, **Copy for Colab** on a dataset page
copies its key. The key is not always the end of the page URL: the page
`https://images.cv/dataset/golden-pheasant-image-classification-dataset`
has the key `golden_pheasant`. Keys are opaque lowercase, underscore-separated
strings - there is no formally documented pattern, treat them as arbitrary
strings. You can discover keys via `POST /search_datasets` with
`{"q": "<query>", "minImages": -1}`, which returns
`[{"data_key": "...", "count": <image_count>, "image": "<thumbnail url>"}, ...]`.

## 3. ZIP contents - verified today

Confirmed by actually downloading and unzipping a real package
(`buoy`, 65 images) on 2026-09-21:

```
images.cv_<opaque_id>/
  meta.json
  data/
    train/<label>/<filename>.jpg
    val/<label>/<filename>.jpg
    test/<label>/<filename>.jpg
```

Notes:

- **`<label>`** is the space-joined list of categories the source image
  belongs to (e.g. `"boat buoy"`), not necessarily the slug you requested.
  Treat each immediate parent directory under `data/{train,val,test}/` as
  a class label - do not assume it equals the requested slug.
- **Filenames** are not guaranteed to have a single clean extension -
  names like `buoy-beacon-water-1661196.jpg.jpg` occur. Treat the whole
  filename as opaque; don't parse "the extension" out of it.
- Augmented copies (when augmentations are enabled) sit alongside the
  original with an `_aug` suffix, train split only.
- Image files are JPEGs. With a `size_N` option every image is `N×N`;
  with `nochange` each image keeps its original dimensions.
- **There is no `index.csv`, no `bboxes/`, no `masks/`, no `coco/`, and no
  `yolo/` in this package.** This is a plain classification (ImageFolder)
  layout only.

### `meta.json` - verified schema

```json
{
  "labels": ["buoy"],
  "amount_of_images": 65,
  "image_color_mode": "color",
  "image_size": "size_32",
  "split": { "train": 48, "val": 12, "test": 5 },
  "split_ratio": { "train": 70, "val": 15, "test": 15 },
  "description": "All the images are in the data folder (70% train / 15% val / 15% test).",
  "total_creation_time": "0:00:58.396162",
  "augmentation": {
    "active": false,
    "augmentation_count": 0,
    "augmentations": [],
    "description": "Augmented images have an _aug suffix."
  },
  "normalization": {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "note": "ImageNet default -- pair with transforms.Normalize(mean, std) in PyTorch or tf.image.per_image_standardization equivalents."
  },
  "about": {
    "provide_by": "www.images.cv",
    "useful_links": ["https://images.cv/how-to-use", "..."]
  }
}
```

The split percentages are a target, not exact: on a small dataset the
real counts can differ by a few images (for example 82/17/24 for 123
images at 70/15/15). `split` in `meta.json` and the notebooks' printed
counts are the real numbers.

`normalization.mean`/`std` are `[0.449]`/`[0.226]` (single channel) when
`image_color_mode` is `"gray"`.

The API does not return an independent expected checksum (there is no
checksum field in this response or the download job). We check the ZIP
structure and CRC during extraction and validate the package metadata, and
the notebook and CLI example say so rather than claiming the archive was
verified against a published checksum.

## 4. Required vs. optional files

| File/folder | Required today | Notes |
|---|---|---|
| `meta.json` | Yes | Always present |
| `data/train/`, `data/val/`, `data/test/` | Yes (may be empty) | Always created, even if a split gets 0 images |
| `bboxes/`, `masks/`, `coco/`, `yolo/`, `index.csv` | **Not present** | Separate paid add-on for some datasets, see §5 |

Tooling should detect each capability rather than assume it exists - a
dataset package with an empty `val/`/`test/` split, or with only one label,
is normal, not an error.

## 5. Bounding boxes and segmentation masks

The standard catalog download described above contains images only.

Some datasets also offer **bounding boxes and segmentation masks as paid
add-ons** on their dataset page (for example the Cat dataset). A free
sample shows the exact layout before you buy:
<https://images.cv/samples/cat-boxes-masks-sample.zip> (50 photos).

The sample unpacks to:

```
cat_sample/
  images/            the photos
  labels/            YOLO detection labels (one .txt per image)
  yolo_segments/     YOLO segmentation labels (polygons)
  masks/             one PNG mask per object instance
  annotations/       one JSON file per image
  index.csv, meta.json  file list and package details
  coco/              COCO annotations (boxes + segmentation)
  data.yaml          YOLO dataset config
```

Notebooks 02, 03 and 07 in this repo use that sample by default, so they
double as a working reference for reading these formats. Tooling should
still detect each folder rather than assume it exists.

## 6. Missing endpoints for a fuller "current" experience

If you want the starter notebook to eventually show license, description,
maintainer, or review/trust-signal fields per dataset, or an instant
GET-by-slug download without a submit/poll job, these do not exist today:

- No endpoint returns per-dataset `license`, `description`, `maintainer`,
  or `source_url` - `/get_items_image_category` returns only thumbnails,
  `sumCounter` (image count), and category names.
- No instant `GET /datasets/<slug>/download` - every download is the
  submit-then-poll job above.
- Box and mask packages are bought on the dataset page; they are not part
  of the anonymous download job (see §5).
