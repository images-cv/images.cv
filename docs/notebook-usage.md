# Using the images.cv Colab starter notebook

## Opening it

There are two ways to get here:

**From a dataset page (recommended).** Browse [images.cv](https://images.cv),
open a dataset, and click **Open in Colab** on the dataset page. The
dataset's slug is copied to your clipboard automatically, and this
notebook opens. Paste the copied slug into the `DATASET_SLUG` field
(section 1) and run the notebook.

**Opening the notebook directly.** Click **Open in Colab** at the top of
the [README](../README.md), or open directly:

https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb

Nothing is copied for you in this path. Browse the
[images.cv](https://images.cv) dataset catalog, copy a dataset's slug
(visible in its URL), and paste it into `DATASET_SLUG` yourself. The
notebook ships with a placeholder value in `DATASET_SLUG` and will refuse
to run against a real dataset until you replace it.

Either way, this runs the notebook straight from GitHub — no download or
account setup needed. Sign in with a Google account only if you want to
save your own copy (`File > Save a copy in Drive`).

## Running it

1. In the **Dataset configuration** cell (section 1, the only cell most
   people need to touch), replace the `DATASET_SLUG` placeholder with the
   dataset slug you copied or found on [images.cv](https://images.cv),
   pick image size/color/split options, and leave the optional sections
   (`RUN_PYTORCH_EXAMPLE`, `MOUNT_GOOGLE_DRIVE`) off unless you want them.
   The cell raises a clear error and makes no network request if
   `DATASET_SLUG` is still the placeholder, empty, or whitespace-only.
2. `Runtime > Run all`, or step through with Shift+Enter. Cells must run
   top to bottom — later cells depend on variables set earlier.
3. Watch the **Download dataset** cell — it submits a packaging job and
   polls until it's ready, which can take anywhere from a few seconds to a
   few minutes depending on how large the category is and whether an
   identical package was already built recently (in which case it's
   near-instant).

## What to expect timing-wise

- Metadata and job-submission calls occasionally take 10-25 seconds - the
  API can be slow to respond after it has been idle. The notebook
  already sets a 45-second timeout for these; if a cell still times out,
  just re-run it.
- Package-build time scales with how many images are in the category and
  whether resizing/augmentation is requested. A few hundred images
  typically finishes in under a minute; large (1000+ image) categories can
  take several minutes on a first build.
- Everything runs fine on Colab's **free CPU runtime**. A GPU is not
  needed for any default section. If you enable the optional PyTorch
  section, it will use a GPU automatically if the runtime has one, but
  runs fine on CPU too since it only loads one batch — it does not train
  a model.

## Free Colab limitations to keep in mind

- Colab's free tier can disconnect idle sessions and has session-length
  limits. If you're exploring a very large dataset, download once, then
  do your exploration in the same session before it recycles.
- The notebook's workspace (`images_cv_workspace/`) lives on the Colab
  VM's local, ephemeral disk — it's gone when the runtime recycles. Use
  section 16 (**Optional: export to Google Drive**) if you want the
  downloaded package, image index, and capability report to persist.
- Colab's default disk quota is generous for typical dataset sizes here,
  but very large or repeated downloads (especially with `FORCE_DOWNLOAD`
  enabled) can fill it. Delete `images_cv_workspace/` if you hit that.
- Each combination of dataset slug, image size, color mode and split gets
  its own folder under `images_cv_workspace/` (for example
  `pug-1a2b3c4d5e6f7a8b/`, with the options recorded in `request.json`), so
  changing an option downloads a matching package instead of reusing one
  built with different settings. Old option folders are not deleted
  automatically.

## Saving a copy to Drive

`File > Save a copy in Drive` saves the *notebook itself* (your edited
form field values, any cells you added). This is separate from section 16,
which exports the *downloaded dataset and generated reports* — use
whichever (or both) you need.

## Dataset license responsibility

Downloading a dataset through this notebook does not grant you any rights
beyond what that dataset's own license allows. **Dataset licenses vary —
review the license and attribution requirements shown for the dataset on
its images.cv page before using or redistributing it.** The images.cv
platform's own terms, and this repository's code license (see the
top-level README's [License section](../README.md#12-license)), are separate from any
individual dataset's license.

## Understanding missing annotation sections

The free catalog download is **images-only** - no bounding boxes, masks,
COCO, or YOLO annotations. Sections 11-14 of the notebook detect this
automatically and print a short message instead of failing. This is
expected, not a bug. For some datasets, boxes and masks are sold as paid
add-ons on the dataset page; see
[`dataset-package-format.md` section 5](./dataset-package-format.md#5-bounding-boxes-and-segmentation-masks)
for their layout and a free sample.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError: No dataset selected...` | `DATASET_SLUG` is still the placeholder, empty, or whitespace-only | Paste a real dataset slug from images.cv (via **Open in Colab** or the catalog) into `DATASET_SLUG` and re-run from section 1 |
| A cell raises "returned non-JSON... challenge page" | The API's automated-traffic protection blocked an unusual request | Re-run the cell; if it persists, you may be on a flagged network |
| "Timed out waiting for the package to be built" | Large or first-time category taking longer than the timeout | Increase `DOWNLOAD_TIMEOUT_SECONDS` in the config cell and re-run from the Download section |
| Metadata shows 0 images | `DATASET_SLUG` doesn't match a real dataset key | Double-check the slug from the dataset's URL on images.cv |
| "Downloaded file is not a valid ZIP" | The download response was an error/HTML page, not a ZIP | Re-run; if persistent, the dataset or API may be temporarily unavailable |
| A capability section says "does not include..." | That dataset genuinely doesn't have that annotation type today | Expected — see `dataset-package-format.md` |
| A few images are skipped as "unreadable/corrupted" | A small number of source images failed to decode | Expected and non-fatal; the notebook continues |

## Reporting notebook problems

Open an issue in [images-cv/images.cv](https://github.com/images-cv/images.cv)
with: the dataset slug you used, the form field values, the full error
message/traceback, and whether it happens on a fresh "Run all" from a
freshly opened Colab session.
