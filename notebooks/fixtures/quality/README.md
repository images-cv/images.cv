# Data-quality test fixture (generated)

Used by [notebook 05](../../05_find_bad_images_and_dataset_leakage.ipynb) with
`DATA_SOURCE = "fixture"` and by `tests/test_notebook05_offline.py`. For offline
tests only.

## Source and license

- Data type: **generated test fixture**. Every file was drawn by
  [`build_fixture.py`](build_fixture.py) (random coloured circles or squares on
  a gradient background, light noise, fixed seed). Nothing here is a real
  photo, nothing comes from images.cv, and nothing was made by an AI model.
- License: CC0-1.0 (public domain dedication). No attribution required.

## Layout

`images/<split>/<class>/<file>` with two classes (`circles`, `squares`) and
`train`, `val` and `test` folders: 20 clean 128x96 PNGs plus 10 files with
planted problems. `images/manifest.csv` lists every file with its class,
split, SHA-256, size and, in `planted_issue` and `related_to`, the problem
that was planted and the file it relates to. The tests check that the
notebook finds every planted problem and leaves every file unchanged.

| File | Planted problem |
|---|---|
| `train/circles/not_an_image.jpg` | `unreadable`: text with an image name |
| `train/squares/s_truncated.jpg` | `unreadable`: a JPEG cut off half way |
| `train/circles/c01_copy.png` | `exact_duplicate` of `train/circles/c01.png`, same split |
| `train/squares/c05_in_wrong_folder.png` | `exact_duplicate_conflicting_label`: same bytes as `train/circles/c05.png` |
| `test/circles/c03_leak.png` | `exact_leak`: same bytes as `train/circles/c03.png` |
| `train/squares/s02_cropped_resized.png` | `near_duplicate` of `train/squares/s02.png`: 5% cropped from each side, resized to 100x75 |
| `val/squares/s04_reencoded.jpg` | `near_leak` of `train/squares/s04.png`: resized to 112x84, JPEG quality 70 |
| `val/circles/c_tiny.png` | `tiny`: 20x15 pixels |
| `train/circles/c_blurry.png` | `blurry`: Gaussian blur, radius 6 |
| `train/squares/s_dark.png` | `dark`: pixel values scaled to 6% |

## Rebuild

```
python notebooks/fixtures/quality/build_fixture.py --check   # compare a fresh build with manifest.csv
```

To regenerate, delete `images/` and run the script without `--check`, then
update `FIXTURE_MANIFEST_SHA256` in notebook 05 (CI fails while it is stale).
PNG and JPEG encoders can differ between Pillow versions, so a rebuild may
produce different bytes; the committed files are the reference. Built with
numpy 2.2.6 and Pillow 11.3.0.
