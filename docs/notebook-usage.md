# Using the images.cv Colab starter notebook

## Free examples and the API key

Run the example datasets for free without an images.cv account or API key.
Download other datasets using a free API key.

- **Example datasets** (no account, no key): `puffin` in the starter (with
  its default options: `size_128`, color, 70/15/15), `puffin` and `cockatoo`
  in notebook 05 (its default options), and the Cat sample in notebooks 02,
  03 and 07. They are fixed packages on images.cv, and each download must
  match its pinned SHA-256. No API request is made for them: their image
  counts come from the pinned example list.
- **Any other dataset** (or an example with other options, for example
  `puffin` with another size or split) needs your free
  images.cv API key, the same key and daily limit as the
  [imagescv Python library](https://pypi.org/project/imagescv/): 25 dataset
  downloads per day per account, shared by all your keys, reset at 00:00 UTC.
- **Labels:** a catalog download has images in class folders and no
  annotation labels, which is what the starter and notebook 05 read.
  Notebooks 02, 03 and 07 need YOLO boxes, YOLO polygons, or COCO boxes plus
  the matching images; label your images first, for example with the free
  [Image annotator](https://images.cv/tools/image-annotator) (see
  [What data each notebook needs](../README.md#notebook-library)).

To add the key in Colab:

1. Sign in to images.cv and create a key at
   [images.cv/dashboard/api-keys](https://images.cv/dashboard/api-keys).
2. Click the key icon (**Secrets**) in Colab's left sidebar, choose
   **Add new secret**, name it `IMAGESCV_API_KEY`, paste the key as the value
   and switch on **Notebook access**.
3. Run the notebook again. Outside Colab, set the `IMAGESCV_API_KEY`
   environment variable instead.

The key is read only when a dataset needs it and is never printed. If it is
missing, the notebook stops with these steps before it sends any request.
With the key, it first checks that the dataset key exists ("No images were
found for ..." otherwise), then starts the package job. The key is only sent
to `https://api.images.cv`, API calls never follow a redirect, and the
finished ZIP is downloaded without the key. Error messages never show the
key or a download link. Requests identify themselves with the notebooks' own
User-Agent (`imagescv-notebooks/<version> (+https://github.com/images-cv/images.cv)`).

## Opening it

There are two ways to get here:

**From a dataset page.** Browse [images.cv](https://images.cv),
open a dataset, click **Copy for Colab** to copy the dataset key, then
click **Open in Colab** on the dataset page to open this notebook. Paste
the copied key into the `DATASET_SLUG` field (section 1), add your free API
key (see above) and run the notebook.

**Opening the notebook directly.** Click **Open in Colab** at the top of
the [README](../README.md), or open directly:

https://colab.research.google.com/github/images-cv/images.cv/blob/main/notebooks/images_cv_starter.ipynb

The notebook opens with the example dataset `puffin` in `DATASET_SLUG`, so
`Runtime > Run all` works right away. For another dataset, browse the
[images.cv](https://images.cv) dataset catalog, copy a dataset's key with
**Copy for Colab**, and paste it into `DATASET_SLUG` yourself. The key is
not always the end of the page URL: the page
`https://images.cv/dataset/golden-pheasant-image-classification-dataset`
has the key `golden_pheasant`.

Either way, this runs the notebook straight from GitHub - nothing to
install. Google may require you to sign in to run it; saving your own copy
(`File > Save a copy in Drive`) needs a Google account.

## Running it

1. In the **Dataset configuration** cell (section 1, the only cell most
   people need to touch), keep the example `puffin` or enter the
   dataset slug you copied or found on [images.cv](https://images.cv),
   pick image size/color/split options, and leave the optional sections
   (`RUN_PYTORCH_EXAMPLE`, `MOUNT_GOOGLE_DRIVE`) off unless you want them.
   The cell raises a clear error and makes no network request if
   `DATASET_SLUG` is empty or whitespace-only. For a dataset that is not an
   example (or an example with other options), section 2 looks for your API
   key and stops with the steps to add one if there is none.
2. `Runtime > Run all`, or step through with Shift+Enter. Cells must run
   top to bottom - later cells depend on variables set earlier.
3. Watch the **Download dataset** cell. The example package is a plain
   file download of about 1 MB. Any other dataset submits a packaging job
   and polls until it's ready, which can take anywhere from a few seconds to
   a few minutes depending on how large the category is and whether an
   identical package was already built recently (in which case it's
   near-instant).

## What to expect timing-wise

- Measured on a free Colab CPU runtime, Dec 2026: the starter with the
  example `puffin` under 1 minute, 02 138 s (training 102 s), 03 193 s
  (training 146 s), 05 17 s, 07 under 10 s (3 to 6 s).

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
  runs fine on CPU too since it only loads one batch - it does not train
  a model.

## Free Colab limitations to keep in mind

- Free Colab may allow only one active session ("Too many sessions"). Close
  other notebooks' runtimes (`Runtime > Disconnect and delete runtime`)
  before starting another.

- Colab's free tier can disconnect idle sessions and has session-length
  limits. If you're exploring a very large dataset, download once, then
  do your exploration in the same session before it recycles.
- The notebook's workspace (`images_cv_workspace/`) lives on the Colab
  VM's local, ephemeral disk - it's gone when the runtime recycles. Use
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
which exports the *downloaded dataset and generated reports* - use
whichever (or both) you need.

## Dataset license responsibility

Downloading a dataset through this notebook does not grant you any rights
beyond what that dataset's own license allows. **Dataset licenses vary -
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
| `ValueError: No dataset selected...` | `DATASET_SLUG` is empty or whitespace-only | Type `puffin`, or click **Copy for Colab** on a dataset page and paste the key into `DATASET_SLUG`, then re-run from section 1 |
| `ApiKeyRequiredError: '<slug>' is not one of the example datasets...` | Another dataset (or an example with other options) and no API key found | Create a free key at [images.cv/dashboard/api-keys](https://images.cv/dashboard/api-keys), add it in Colab Secrets as `IMAGESCV_API_KEY` with Notebook access on, re-run |
| "...this notebook was not given access to it" | The secret exists but Notebook access is off | Switch on **Notebook access** for `IMAGESCV_API_KEY` in the Secrets panel, re-run |
| "Your images.cv API key was not accepted" (HTTP 401) | The key is mistyped, revoked or deleted | Check it on the API keys page, update the secret, re-run |
| "Daily download limit reached" (HTTP 429) | Your account used its 25 downloads today (shared by all your keys) | Wait for the reset at 00:00 UTC; the example datasets still work without a key |
| "images.cv is limiting requests" or "already have a download being prepared" (HTTP 429) | Too many jobs in a short time, or one still being built | Wait the time shown and re-run |
| "refused this request before it reached the API" (HTTP 403) or "returned a web page instead of JSON" | The API's automated-traffic protection stopped the request | Wait a few minutes and re-run; open an issue if it keeps happening |
| "SHA-256 mismatch" for an example package | The example file changed or arrived damaged | Re-run; if it persists, open an issue |
| "Timed out waiting for the package to be built" | Large or first-time category taking longer than the timeout | Increase `DOWNLOAD_TIMEOUT_SECONDS` in the config cell and re-run from the Download section |
| "No images were found for '<key>'. Use the Copy for Colab button on the dataset page to get the exact key, e.g. puffin." | `DATASET_SLUG` is not a dataset key, usually the end of the page address | Click **Copy for Colab** on the dataset page and paste exactly what it copies; the notebook stops before downloading anything. This check runs once your API key is set; without a key you see the key steps first |
| "Downloaded file is not a valid ZIP" | The download response was an error/HTML page, not a ZIP | Re-run; if persistent, the dataset or API may be temporarily unavailable |
| A capability section says "does not include..." | That dataset genuinely doesn't have that annotation type today | Expected - see `dataset-package-format.md` |
| A few images are skipped as "unreadable/corrupted" | A small number of source images failed to decode | Expected and non-fatal; the notebook continues |

## Reporting notebook problems

Open an issue in [images-cv/images.cv](https://github.com/images-cv/images.cv)
with: the dataset slug you used, the form field values, the full error
message/traceback, and whether it happens on a fresh "Run all" from a
freshly opened Colab session.
