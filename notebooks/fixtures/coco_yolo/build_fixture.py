"""Build the generated COCO -> YOLO test fixture used by notebook 07.

Run from the repository root:

    python notebooks/fixtures/coco_yolo/build_fixture.py

It writes:

* ``data/images/{train,val}/*.png``: small code-drawn images (gray background,
  coloured circles, squares and triangles). Generated test fixtures, not real
  photos and not images.cv data.
* ``data/annotations/instances_{train,val}.json``: COCO detection files with
  non-contiguous category IDs, several boxes per image, negative images, a box
  partly outside its image, invalid entries, a crowd region, polygon and RLE
  segmentations. Written as one line each so a CRLF checkout cannot change
  their bytes.
* ``data/manifest.csv``: one row per data file with SHA-256, split, role,
  license and attribution.
* ``expected/``: the YOLO output a correct converter must produce. These
  values are written out by hand below (worked out from the boxes with
  pencil-and-paper arithmetic), not computed by the notebook's converter, so
  the tests compare the notebook against an independent answer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPECTED = ROOT / "expected"

BG = (200, 200, 200)
COLORS = {"circle": (220, 60, 60), "square": (60, 90, 220), "triangle": (40, 160, 60)}
LICENSE = "Generated test fixture: code-drawn shapes, no third-party content (repository terms)"
ATTRIBUTION = "images.cv notebook library; drawn by notebooks/fixtures/coco_yolo/build_fixture.py"
DATA_TYPE = "generated test fixture (not a real photo, not images.cv data)"

# Categories are listed out of order on purpose; IDs are non-contiguous and
# category 20 ("star") has no annotations.
CATEGORIES = [
    {"id": 12, "name": "triangle", "supercategory": "shape"},
    {"id": 3, "name": "circle", "supercategory": "shape"},
    {"id": 20, "name": "star", "supercategory": "shape"},
    {"id": 7, "name": "square", "supercategory": "shape"},
]
CAT_NAME = {c["id"]: c["name"] for c in CATEGORIES}

IMAGES = {
    "train": [
        {"id": 11, "file_name": "shapes_001.png", "width": 160, "height": 120},
        {"id": 12, "file_name": "shapes_002.png", "width": 200, "height": 100},
        {"id": 13, "file_name": "empty_003.png", "width": 120, "height": 120},
        {"id": 14, "file_name": "crowd_004.png", "width": 160, "height": 120},
    ],
    "val": [
        {"id": 21, "file_name": "shapes_005.png", "width": 128, "height": 96},
        {"id": 22, "file_name": "empty_006.png", "width": 96, "height": 96},
        {"id": 23, "file_name": "only_invalid_007.png", "width": 100, "height": 80},
    ],
}


def ellipse_polygon(x, y, w, h, n=16):
    cx, cy = x + w / 2, y + h / 2
    pts = []
    for k in range(n):
        a = 2 * np.pi * k / n
        pts += [round(cx + w / 2 * np.cos(a), 2), round(cy + h / 2 * np.sin(a), 2)]
    return [pts]


def triangle_points(x, y, w, h):
    return [(x, y + h), (x + w, y + h), (x + w / 2, y)]


def rle_uncompressed(mask: np.ndarray) -> dict:
    """COCO uncompressed RLE: run lengths over the column-major flattened mask, starting with 0s."""
    flat = mask.astype(np.uint8).flatten(order="F")
    counts, current, run = [], 0, 0
    for v in flat:
        if v == current:
            run += 1
        else:
            counts.append(run)
            current, run = v, 1
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def ann(aid, image_id, category_id, bbox, iscrowd=0, segmentation=None):
    area = float(bbox[2] * bbox[3]) if len(bbox) == 4 else 0.0
    return {"id": aid, "image_id": image_id, "category_id": category_id, "bbox": bbox,
            "area": area, "iscrowd": iscrowd, "segmentation": segmentation if segmentation is not None else []}


def draw_shape(draw, kind, x, y, w, h, color=None):
    color = color or COLORS[kind]
    if kind == "circle":
        draw.ellipse([x, y, x + w - 1, y + h - 1], fill=color)
    elif kind == "square":
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=color)
    elif kind == "triangle":
        draw.polygon(triangle_points(x, y, w - 1, h - 1), fill=color)


def build():
    images_out = {}
    annotations = {"train": [], "val": []}

    # train/shapes_001.png 160x120: three objects of three categories.
    im = Image.new("RGB", (160, 120), BG)
    d = ImageDraw.Draw(im)
    draw_shape(d, "circle", 20, 30, 40, 60)
    draw_shape(d, "square", 96, 24, 48, 48)
    draw_shape(d, "triangle", 80, 84, 32, 24)
    images_out[("train", "shapes_001.png")] = im
    annotations["train"] += [
        ann(101, 11, 3, [20, 30, 40, 60], segmentation=ellipse_polygon(20, 30, 40, 60)),
        ann(102, 11, 7, [96, 24, 48, 48]),
        ann(103, 11, 12, [80, 84, 32, 24], segmentation=[[80, 108, 112, 108, 96, 84]]),
    ]

    # train/shapes_002.png 200x100: one box runs past the right edge (x 170..230).
    im = Image.new("RGB", (200, 100), BG)
    d = ImageDraw.Draw(im)
    draw_shape(d, "square", 10, 10, 40, 40)
    draw_shape(d, "circle", 170, 50, 60, 40)  # PIL clips the part outside the image
    images_out[("train", "shapes_002.png")] = im
    annotations["train"] += [
        ann(104, 12, 7, [10, 10, 40, 40]),
        ann(105, 12, 3, [170, 50, 60, 40]),
    ]

    # train/empty_003.png 120x120: a real negative (no objects, no annotations).
    im = Image.new("RGB", (120, 120), BG)
    ImageDraw.Draw(im).line([(0, 60), (119, 60)], fill=(170, 170, 170), width=2)
    images_out[("train", "empty_003.png")] = im

    # train/crowd_004.png 160x120: one triangle plus a crowd region (many small
    # circles) marked iscrowd=1 with an RLE mask.
    im = Image.new("RGB", (160, 120), BG)
    d = ImageDraw.Draw(im)
    draw_shape(d, "triangle", 40.5, 20.25, 80, 80)
    crowd_mask = Image.new("L", (160, 120), 0)
    dm = ImageDraw.Draw(crowd_mask)
    for k in range(10):
        box = [4 + 16 * k, 104, 4 + 16 * k + 10, 114]
        d.ellipse(box, fill=(230, 140, 40))
        dm.ellipse(box, fill=1)
    images_out[("train", "crowd_004.png")] = im
    annotations["train"] += [
        ann(106, 14, 12, [40.5, 20.25, 80, 80],
            segmentation=[[40.5, 100.25, 120.5, 100.25, 80.5, 20.25]]),
        ann(107, 14, 3, [0, 100, 160, 20], iscrowd=1,
            segmentation=rle_uncompressed(np.array(crowd_mask) > 0)),
    ]

    # val/shapes_005.png 128x96: two good boxes (one with an RLE mask and
    # iscrowd=0, like many real exports) and four broken entries.
    im = Image.new("RGB", (128, 96), BG)
    d = ImageDraw.Draw(im)
    draw_shape(d, "square", 16, 24, 32, 48)
    draw_shape(d, "circle", 64, 48, 48, 32)
    circle_mask = Image.new("L", (128, 96), 0)
    ImageDraw.Draw(circle_mask).ellipse([64, 48, 64 + 47, 48 + 31], fill=1)
    images_out[("val", "shapes_005.png")] = im
    annotations["val"] += [
        ann(201, 21, 7, [16.0, 24.0, 32.0, 48.0]),
        ann(202, 21, 3, [64, 48, 48, 32], segmentation=rle_uncompressed(np.array(circle_mask) > 0)),
        ann(203, 21, 7, [50, 10, -20, 30]),        # negative width
        ann(204, 21, 99, [10, 10, 10, 10]),        # category 99 is not defined
        ann(205, 21, 12, [200, 10, 20, 20]),       # entirely right of a 128 px wide image
        ann(206, 999, 7, [5, 5, 10, 10]),          # image 999 does not exist
    ]

    # val/empty_006.png 96x96: a real negative.
    images_out[("val", "empty_006.png")] = Image.new("RGB", (96, 96), BG)

    # val/only_invalid_007.png 100x80: contains a square, but its only
    # annotation is malformed (3 numbers). It must not become a "negative".
    im = Image.new("RGB", (100, 80), BG)
    draw_shape(ImageDraw.Draw(im), "square", 10, 10, 20, 20)
    images_out[("val", "only_invalid_007.png")] = im
    annotations["val"] += [ann(207, 23, 7, [10, 10, 20])]

    # Write images
    manifest = []
    for (split, name), im in sorted(images_out.items()):
        path = DATA / "images" / split / name
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, format="PNG", optimize=False)
        objects = sorted({CAT_NAME.get(a["category_id"], f"undefined({a['category_id']})")
                          for a in annotations[split]
                          if a["image_id"] == next(i["id"] for i in IMAGES[split] if i["file_name"] == name)})
        manifest.append({"path": f"images/{split}/{name}", "class": ";".join(objects) or "background",
                         "split": split, "role": "conversion-input", "width": im.width, "height": im.height})

    for split in ("train", "val"):
        coco = {
            "info": {"description": f"Generated COCO -> YOLO test fixture ({split})", "version": "1.0",
                     "contributor": "images.cv notebook library (generated, not real data)"},
            "licenses": [],
            "images": IMAGES[split],
            "annotations": annotations[split],
            "categories": CATEGORIES,
        }
        path = DATA / "annotations" / f"instances_{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        # One line, no trailing newline: CRLF conversion cannot change the bytes.
        path.write_bytes(json.dumps(coco, separators=(",", ":")).encode("utf-8"))
        manifest.append({"path": f"annotations/instances_{split}.json", "class": "annotations",
                         "split": split, "role": "conversion-input", "width": "", "height": ""})

    rows = []
    for m in manifest:
        p = DATA / m["path"]
        rows.append({"path": m["path"], "class": m["class"], "split": m["split"], "role": m["role"],
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size,
                     "width": m["width"], "height": m["height"], "source": "build_fixture.py",
                     "license": LICENSE, "attribution": ATTRIBUTION, "data_type": DATA_TYPE})
    with open(DATA / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    write_expected()


# ---------------------------------------------------------------------------
# Expected output, worked out by hand (YOLO: class cx cy w h, normalised, 6 dp)
# Class map: COCO ids sorted ascending -> 3 circle=0, 7 square=1, 12 triangle=2, 20 star=3
# ---------------------------------------------------------------------------
EXPECTED_LABELS = {
    # Default settings (KEEP_PARTIALLY_LABELED = False, ON_ALL_SKIPPED = "exclude").
    # shapes_001 160x120: [20,30,40,60] -> (40/160, 60/120, 40/160, 60/120)
    #                     [96,24,48,48] -> (120/160, 48/120, 48/160, 48/120)
    #                     [80,84,32,24] -> (96/160, 96/120, 32/160, 24/120)
    "train/shapes_001.txt": "0 0.250000 0.500000 0.250000 0.500000\n"
                            "1 0.750000 0.400000 0.300000 0.400000\n"
                            "2 0.600000 0.800000 0.200000 0.200000\n",
    # shapes_002 200x100: [10,10,40,40] -> (30/200, 30/100, 40/200, 40/100)
    #                     [170,50,60,40] clipped to x 170..200 -> (185/200, 70/100, 30/200, 40/100)
    "train/shapes_002.txt": "1 0.150000 0.300000 0.200000 0.400000\n"
                            "0 0.925000 0.700000 0.150000 0.400000\n",
    "train/empty_003.txt": "",
    # crowd_004: its crowd region 107 is skipped, so the image is partially labeled -> excluded.
    # shapes_005: 203, 204 and 205 are skipped, so it is partially labeled -> excluded.
    "val/empty_006.txt": "",
    # only_invalid_007: excluded (its only annotation is malformed), so no label file.
}

# With KEEP_PARTIALLY_LABELED = True the two partially labeled images are written as well.
EXPECTED_LABELS_KEEP_PARTIAL = {
    # crowd_004 160x120: [40.5,20.25,80,80] -> (80.5/160, 60.25/120, 80/160, 80/120); crowd 107 skipped
    "train/crowd_004.txt": "2 0.503125 0.502083 0.500000 0.666667\n",
    # shapes_005 128x96: [16,24,32,48] -> (32/128, 48/96, 32/128, 48/96)
    #                    [64,48,48,32] -> (88/128, 64/96, 48/128, 32/96)
    "val/shapes_005.txt": "1 0.250000 0.500000 0.250000 0.500000\n"
                          "0 0.687500 0.666667 0.375000 0.333333\n",
}

EXPECTED_DATA_YAML_NAMES = ["circle", "square", "triangle", "star"]

EXPECTED_REPORT = {
    "class_map": [{"coco_id": 3, "yolo_id": 0, "name": "circle"},
                  {"coco_id": 7, "yolo_id": 1, "name": "square"},
                  {"coco_id": 12, "yolo_id": 2, "name": "triangle"},
                  {"coco_id": 20, "yolo_id": 3, "name": "star"}],
    # 106 (crowd_004) and 201, 202 (shapes_005) converted fine, but their images are left out.
    "skipped_annotations": {"106": "image_excluded", "107": "crowd", "201": "image_excluded",
                            "202": "image_excluded", "203": "non_positive_size", "204": "unknown_category_id",
                            "205": "outside_image", "206": "unknown_image_id", "207": "bad_bbox"},
    "clipped_annotations": [105],
    "segmentation_not_converted": {"101": "polygon", "103": "polygon"},
    "excluded_images": {"train/crowd_004.png": "partially_labeled", "val/shapes_005.png": "partially_labeled",
                        "val/only_invalid_007.png": "all_annotations_skipped"},
    "partially_labeled_images": ["train/crowd_004.png", "val/shapes_005.png"],
    "negative_images": ["train/empty_003.png", "val/empty_006.png"],
    "images_written": {"train": 3, "val": 1},
    "boxes_written": {"train": 5, "val": 0},
    "keep_partially_labeled": {
        "labels": EXPECTED_LABELS_KEEP_PARTIAL,
        "skipped_annotations": {"107": "crowd", "203": "non_positive_size", "204": "unknown_category_id",
                                "205": "outside_image", "206": "unknown_image_id", "207": "bad_bbox"},
        "segmentation_not_converted": {"101": "polygon", "103": "polygon", "106": "polygon", "202": "rle"},
        "images_written": {"train": 4, "val": 2},
        "boxes_written": {"train": 6, "val": 2},
    },
}


def write_expected():
    if (EXPECTED / "labels").exists():
        shutil.rmtree(EXPECTED / "labels")  # stale label files from an older expectation must go
    for rel, text in EXPECTED_LABELS.items():
        path = EXPECTED / "labels" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    (EXPECTED / "expected_report.json").write_text(
        json.dumps({"data_yaml_names": EXPECTED_DATA_YAML_NAMES, **EXPECTED_REPORT}, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    build()
    print(f"Wrote fixture to {DATA} and expected output to {EXPECTED}")
