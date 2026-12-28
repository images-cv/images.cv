"""Notebook 07 (COCO -> YOLO): offline fixture execution plus unit tests of the converter.

The execution test runs the whole notebook on the generated fixture in
notebooks/fixtures/coco_yolo/data with the network blocked and compares the
YOLO output exactly with the hand-written expected files in
notebooks/fixtures/coco_yolo/expected.

The unit tests load the notebook's converter cell (tagged ``coco2yolo-lib``)
and test those exact functions, so the notebook and the tests cannot drift.
"""
import csv
import json
import os
import random
import textwrap
import zipfile
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("PIL")
pytest.importorskip("numpy")

from PIL import Image  # noqa: E402

import imagescv_nb  # noqa: E402  (tests/conftest.py puts notebooks/_shared on sys.path)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "07_convert_coco_to_yolo.ipynb"
FIXTURE = REPO_ROOT / "notebooks" / "fixtures" / "coco_yolo"
EXPECTED = FIXTURE / "expected"


# ---------------------------------------------------------------------------
# Offline kernel environment (same guard as tests/test_notebook05_offline.py;
# a candidate to move into tests/conftest.py)
# ---------------------------------------------------------------------------
NETBLOCK = textwrap.dedent('''
    """Offline test guard: refuse any network connection that is not loopback."""
    import socket

    _LOCAL = {"127.0.0.1", "::1", "localhost", "0.0.0.0", None, ""}
    _connect = socket.socket.connect
    _connect_ex = socket.socket.connect_ex
    _getaddrinfo = socket.getaddrinfo


    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL:
            raise OSError(f"offline test: network access to {address[0]!r} is blocked")


    def connect(self, address):
        _check(self, address)
        return _connect(self, address)


    def connect_ex(self, address):
        _check(self, address)
        return _connect_ex(self, address)


    def getaddrinfo(host, *args, **kwargs):
        if host not in _LOCAL:
            raise socket.gaierror(f"offline test: DNS lookup of {host!r} is blocked")
        return _getaddrinfo(host, *args, **kwargs)


    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
''')


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    guard_dir = tmp_path / "netblock"
    guard_dir.mkdir()
    (guard_dir / "sitecustomize.py").write_text(NETBLOCK, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(guard_dir)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("IMAGESCV_NB_REPO_ROOT", str(REPO_ROOT))
    monkeypatch.chdir(tmp_path)  # .imagescv_nb_cache and friends land in the temp folder
    return tmp_path


def load_lib():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if "coco2yolo-lib" in c.metadata.get("tags", [])]
    assert len(cells) == 1, "the notebook must have exactly one cell tagged coco2yolo-lib"
    ns = {"nbh": imagescv_nb, "Image": Image, "__name__": "nb07_lib"}
    exec("import json, math, shutil, zipfile\n"
         "from collections import Counter\n"
         "from pathlib import Path, PurePosixPath\n", ns)
    exec(cells[0].source, ns)
    return ns


@pytest.fixture(scope="module")
def lib():
    return load_lib()


# ---------------------------------------------------------------------------
# Unit tests: conversion math
# ---------------------------------------------------------------------------


def test_convert_box_known_values(lib):
    r = lib["convert_box"]([20, 30, 40, 60], 160, 120)
    assert r["ok"] and not r["clipped"]
    assert r["yolo"] == pytest.approx((0.25, 0.5, 0.25, 0.5))
    r = lib["convert_box"]([40.5, 20.25, 80, 80], 160, 120)
    assert lib["format_yolo_row"](2, r["yolo"]) == "2 0.503125 0.502083 0.500000 0.666667"


def test_convert_box_clips_partly_outside(lib):
    r = lib["convert_box"]([170, 50, 60, 40], 200, 100)
    assert r["ok"] and r["clipped"]
    assert r["box_px"] == (170.0, 50.0, 200.0, 90.0)
    assert r["original_px"] == (170.0, 50.0, 230.0, 90.0)
    assert r["yolo"] == pytest.approx((0.925, 0.7, 0.15, 0.4))
    r = lib["convert_box"]([-10, -5, 30, 25], 100, 100)  # top-left corner outside
    assert r["clipped"] and r["box_px"] == (0.0, 0.0, 20.0, 20.0)


@pytest.mark.parametrize("bbox, reason", [
    ([10, 10, 20], "bad_bbox"),
    (None, "bad_bbox"),
    ([10, 10, "20", 20], "bad_bbox"),
    ([10, 10, float("nan"), 20], "bad_bbox"),
    ([10, 10, True, 20], "bad_bbox"),
    ([50, 10, -20, 30], "non_positive_size"),
    ([50, 10, 20, 0], "non_positive_size"),
    ([200, 10, 20, 20], "outside_image"),
    ([-30, 10, 20, 20], "outside_image"),
    ([127.5, 10, 20, 20], "too_small"),  # only 0.5 px left inside a 128 px wide image
])
def test_convert_box_rejects(lib, bbox, reason):
    r = lib["convert_box"](bbox, 128, 96, 1.0)
    assert not r["ok"] and r["reason"] == reason


def test_roundtrip_random_boxes(lib):
    rng = random.Random(7)
    worst = 0.0
    for _ in range(2000):
        W, H = rng.randint(20, 4000), rng.randint(20, 4000)
        x, y = rng.uniform(0, W - 2), rng.uniform(0, H - 2)
        w, h = rng.uniform(1, W - x), rng.uniform(1, H - y)
        r = lib["convert_box"]([x, y, w, h], W, H, 0.0)
        assert r["ok"]
        row = lib["format_yolo_row"](0, r["yolo"], 6)
        vals = [float(v) for v in row.split()[1:]]
        rebuilt = lib["yolo_to_box_px"](*vals, W, H)
        err = max(abs(a - b) for a, b in zip(rebuilt, r["box_px"]))
        # 6 decimals: center and size each off by <= 5e-7, so an edge by <= 1e-6 x side
        assert err <= 1e-6 * max(W, H) + 1e-9
        worst = max(worst, err)
    assert worst < 0.005


def test_parse_yolo_labels_reports_problems(lib, tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("0 0.5 0.5 0.2 0.2\n1 0.5 0.5\n2 a b c d\n-1 0.5 0.5 0.1 0.1\n0 1.2 0.5 0.1 0.1\n0 0.5 0.5 0 0.1\n\n")
    rows, problems = lib["parse_yolo_labels"](p)
    assert rows == [(0, 0.5, 0.5, 0.2, 0.2)]
    assert len(problems) == 5


# ---------------------------------------------------------------------------
# Unit tests: class map
# ---------------------------------------------------------------------------


def test_class_map_sorted_by_id_regardless_of_listing_order(lib):
    cats = [{"id": 12, "name": "triangle"}, {"id": 3, "name": "circle"}, {"id": 20, "name": "star"},
            {"id": 7, "name": "square"}]
    cmap, warnings = lib["build_class_map"]([cats])
    assert [(c["coco_id"], c["yolo_id"], c["name"]) for c in cmap] == [
        (3, 0, "circle"), (7, 1, "square"), (12, 2, "triangle"), (20, 3, "star")]
    assert warnings == []
    cmap2, _ = lib["build_class_map"]([list(reversed(cats))])
    assert cmap2 == cmap


def test_class_map_never_merges(lib):
    cmap, warnings = lib["build_class_map"]([[{"id": 1, "name": "cat"}, {"id": 5, "name": "cat"}]])
    assert [c["name"] for c in cmap] == ["cat_id1", "cat_id5"]
    assert len(warnings) == 2
    with pytest.raises(ValueError, match="listed twice"):
        lib["build_class_map"]([[{"id": 1, "name": "a"}, {"id": 1, "name": "a"}]])
    with pytest.raises(ValueError, match="in another"):
        lib["build_class_map"]([[{"id": 1, "name": "cat"}], [{"id": 1, "name": "dog"}]])
    with pytest.raises(ValueError):
        lib["build_class_map"]([[{"id": "1", "name": "cat"}]])
    cmap, warnings = lib["build_class_map"]([[{"id": 1, "name": "cat"}], [{"id": 2, "name": "dog"}]])
    assert [c["name"] for c in cmap] == ["cat", "dog"] and "union" in warnings[0]


# ---------------------------------------------------------------------------
# Unit tests: planning (negatives, invalid entries, images)
# ---------------------------------------------------------------------------


def make_images(folder, specs):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (w, h) in specs.items():
        Image.new("RGB", (w, h), (128, 128, 128)).save(folder / name)


CMAP = [{"coco_id": 3, "yolo_id": 0, "name": "a"}, {"coco_id": 9, "yolo_id": 1, "name": "b"}]


def plan(lib, coco, folder, **kw):
    images, issues = lib["plan_split"](coco, "train", CMAP, folder, **kw)
    return {im["file_name"]: im for im in images}, issues


def test_negatives_versus_all_skipped(lib, tmp_path):
    make_images(tmp_path, {"neg.png": (50, 40), "bad.png": (50, 40), "ok.png": (50, 40)})
    coco = {"images": [{"id": 1, "file_name": "neg.png", "width": 50, "height": 40},
                       {"id": 2, "file_name": "bad.png", "width": 50, "height": 40},
                       {"id": 3, "file_name": "ok.png", "width": 50, "height": 40}],
            "annotations": [{"id": 10, "image_id": 2, "category_id": 3, "bbox": [1, 1, 1]},
                            {"id": 11, "image_id": 3, "category_id": 9, "bbox": [0, 0, 25, 20]},
                            {"id": 12, "image_id": 3, "category_id": 3, "bbox": [0, 0, 5, 5], "iscrowd": 1}]}
    ims, issues = plan(lib, coco, tmp_path)
    assert ims["neg.png"]["status"] == "negative"
    assert ims["bad.png"]["status"] == "excluded" and ims["bad.png"]["reason"] == "all_annotations_skipped"
    # ok.png lost its crowd annotation, so by default it is left out (partially labeled), not
    # written with one object silently unlabeled; its converted box is reported as skipped.
    assert ims["ok.png"]["status"] == "excluded" and ims["ok.png"]["reason"] == "partially_labeled"
    assert ims["ok.png"]["rows"] == []
    reasons = {(i["annotation_id"], i["reason"]) for i in issues}
    assert (10, "bad_bbox") in reasons and (12, "crowd") in reasons and (11, "image_excluded") in reasons
    assert any(i["reason"] == "partially_labeled" and i["kind"] == "excluded_image" and i["image_id"] == 3
               for i in issues)
    assert not any(i["reason"] == "image_has_skipped_objects" for i in issues)

    ims, issues = plan(lib, coco, tmp_path, keep_partially_labeled=True)  # explicit opt-in
    assert ims["ok.png"]["status"] == "labeled" and len(ims["ok.png"]["rows"]) == 1
    assert any(i["reason"] == "image_has_skipped_objects" and i["image_id"] == 3 for i in issues)

    ims, issues = plan(lib, coco, tmp_path, on_all_skipped="keep_empty")
    assert ims["bad.png"]["status"] == "negative"
    assert any(i["reason"] == "kept_empty_after_skips" for i in issues)


def test_every_skip_is_reported(lib, tmp_path):
    make_images(tmp_path, {"a.png": (100, 80)})
    anns = [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "segmentation": [[0, 0, 10, 0, 10, 10]]},
            {"id": 2, "image_id": 1, "category_id": 4, "bbox": [0, 0, 10, 10]},
            {"id": 3, "image_id": 77, "category_id": 3, "bbox": [0, 0, 10, 10]},
            {"id": 4, "image_id": 1, "category_id": 3, "bbox": [0, 0, 0, 10]},
            {"id": 5, "image_id": 1, "category_id": 3, "bbox": [500, 0, 10, 10]},
            {"id": 6, "image_id": 1, "category_id": 9, "bbox": [90, 70, 20, 20],
             "segmentation": {"size": [80, 100], "counts": [0, 5]}},
            "not a dict"]
    coco = {"images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 80}], "annotations": anns}
    # Default: a.png has skipped annotations, so it is left out and its converted boxes are reported.
    ims, issues = plan(lib, coco, tmp_path)
    assert ims["a.png"]["reason"] == "partially_labeled"
    skipped = {i["annotation_id"]: i["reason"] for i in issues if i["kind"] == "skipped_annotation"}
    assert skipped == {1: "image_excluded", 2: "unknown_category_id", 3: "unknown_image_id",
                       4: "non_positive_size", 5: "outside_image", 6: "image_excluded", "": "bad_annotation"}
    assert not [i for i in issues if i["kind"] == "converted_with_note"]

    ims, issues = plan(lib, coco, tmp_path, keep_partially_labeled=True)
    skipped = {i["annotation_id"]: i["reason"] for i in issues if i["kind"] == "skipped_annotation"}
    assert skipped == {2: "unknown_category_id", 3: "unknown_image_id", 4: "non_positive_size",
                       5: "outside_image", "": "bad_annotation"}
    notes = {(i["annotation_id"], i["reason"]) for i in issues if i["kind"] == "converted_with_note"}
    assert notes == {(1, "segmentation_not_converted"), (6, "clipped"), (6, "segmentation_not_converted")}
    assert [r[5] for r in ims["a.png"]["rows"]] == [1, 6]


def test_image_level_problems(lib, tmp_path):
    make_images(tmp_path, {"same_aspect.png": (50, 40), "other_aspect.png": (50, 50), "x.png": (20, 20),
                           "x.jpg": (20, 20), "nosize.png": (30, 30)})
    (tmp_path / "broken.png").write_bytes(b"not an image")
    coco = {"images": [
        {"id": 1, "file_name": "same_aspect.png", "width": 100, "height": 80},
        {"id": 2, "file_name": "other_aspect.png", "width": 100, "height": 80},
        {"id": 3, "file_name": "missing.png", "width": 10, "height": 10},
        {"id": 4, "file_name": "../escape.png", "width": 10, "height": 10},
        {"id": 5, "file_name": "x.png", "width": 20, "height": 20},
        {"id": 6, "file_name": "x.jpg", "width": 20, "height": 20},
        {"id": 7, "file_name": "broken.png", "width": 10, "height": 10},
        {"id": 8, "file_name": "nosize.png"},
        {"id": "nine", "file_name": "z.png"},
    ], "annotations": [{"id": 1, "image_id": 3, "category_id": 3, "bbox": [0, 0, 5, 5]},
                       {"id": 2, "image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20]}]}
    ims, issues = plan(lib, coco, tmp_path)
    assert ims["same_aspect.png"]["status"] == "labeled"
    assert (ims["same_aspect.png"]["width"], ims["same_aspect.png"]["height"]) == (100.0, 80.0)
    assert ims["other_aspect.png"]["reason"] == "size_mismatch"
    assert ims["missing.png"]["reason"] == "image_file_missing"
    assert ims["../escape.png"]["reason"] == "unsafe_file_name"
    assert ims["x.png"]["status"] == "negative" and ims["x.jpg"]["reason"] == "label_name_collision"
    assert ims["broken.png"]["reason"] == "unreadable_image"
    assert ims["nosize.png"]["status"] == "negative"
    reasons = {i["reason"] for i in issues}
    assert {"size_differs_same_aspect", "size_missing_in_json", "bad_image_entry", "image_excluded"} <= reasons
    with pytest.raises(ValueError, match="listed twice"):
        lib["plan_split"]({"images": [{"id": 1, "file_name": "a"}, {"id": 1, "file_name": "b"}]},
                          "train", CMAP, tmp_path)


def test_write_split_and_roundtrip(lib, tmp_path):
    make_images(tmp_path / "src", {"a.png": (100, 80), "n.png": (10, 10)})
    coco = {"images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 80},
                       {"id": 2, "file_name": "n.png", "width": 10, "height": 10}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 9, "bbox": [10, 20, 30, 40]}]}
    images, _ = lib["plan_split"](coco, "val", CMAP, tmp_path / "src")
    out = tmp_path / "out"
    written = lib["write_split"](images, out, "val")
    assert (out / "labels/val/a.txt").read_text() == "1 0.250000 0.500000 0.300000 0.500000\n"
    assert (out / "labels/val/n.txt").read_bytes() == b""
    assert (out / "images/val/a.png").read_bytes() == (tmp_path / "src/a.png").read_bytes()
    rt = lib["roundtrip_check"](written, 0.5)
    assert rt["boxes_checked"] == 1 and rt["problems"] == [] and rt["max_error_px"] < 1e-4
    # A corrupted label file must be caught
    (out / "labels/val/a.txt").write_text("0 0.250000 0.500000 0.300000 0.500000\n")
    assert lib["roundtrip_check"](written, 0.5)["problems"]
    (out / "labels/val/a.txt").write_text("1 0.260000 0.500000 0.300000 0.500000\n")
    assert any("off by" in p for p in lib["roundtrip_check"](written, 0.5)["problems"])


def test_compare_with_reference(lib, tmp_path):
    make_images(tmp_path / "src", {"a.png": (200, 100)})
    coco = {"images": [{"id": 1, "file_name": "a.png", "width": 200, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [10, 10, 50, 50]},
                            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [100, 20, 40, 60]}]}
    images, _ = lib["plan_split"](coco, "all", CMAP, tmp_path / "src")
    written = lib["write_split"](images, tmp_path / "out", "all")
    ref = tmp_path / "ref"
    ref.mkdir()
    # Same boxes, other order, 4-decimal rounding: must still match within 0.5 px
    (ref / "a.txt").write_text("0 0.6000 0.5000 0.2000 0.6000\n0 0.1750 0.3500 0.2500 0.5000")
    stats = lib["compare_with_reference"](written, ref, 0.5)
    assert stats["matched"] == 2 and stats["problems"] == []
    (ref / "a.txt").write_text("0 0.6100 0.5000 0.2000 0.6000\n")
    stats = lib["compare_with_reference"](written, ref, 0.5)
    assert stats["matched"] == 0 and len(stats["problems"]) == 2


def test_data_yaml_and_zip_determinism(lib, tmp_path):
    cmap = [{"coco_id": 1, "yolo_id": 0, "name": "cat"}, {"coco_id": 4, "yolo_id": 1, "name": 'odd: "name"'}]
    single = lib["data_yaml_text"](["all"], cmap)
    assert "train: images/all\n" in single and "val: images/all  #" in single
    assert '  1: "odd: \\"name\\""' in single
    multi = lib["data_yaml_text"](["train", "val", "test"], cmap)
    assert "val: images/val\n" in multi and "test: images/test\n" in multi and "nc: 2\n" in multi
    src = tmp_path / "ds"
    (src / "labels").mkdir(parents=True)
    (src / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (src / "labels" / "train.cache").write_text("cache")
    (src / ".imagescv_nb_owned").write_text("nb07\n")
    z1, n = lib["write_zip"](src, tmp_path / "1.zip", skip_names=(".imagescv_nb_owned",))
    z2, _ = lib["write_zip"](src, tmp_path / "2.zip", skip_names=(".imagescv_nb_owned",))
    assert n == 1 and z1.read_bytes() == z2.read_bytes()
    assert zipfile.ZipFile(z1).namelist() == ["ds/labels/a.txt"]


# ---------------------------------------------------------------------------
# Fixture integrity and the full offline notebook run
# ---------------------------------------------------------------------------


def test_fixture_manifest_matches_files():
    rows = imagescv_nb.read_manifest_csv(FIXTURE / "data" / "manifest.csv")
    assert imagescv_nb.verify_manifest(rows, FIXTURE / "data") == []
    assert all("generated test fixture" in r["data_type"] for r in rows)


def read_text_lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def test_notebook07_fixture_offline(offline_env):
    work = offline_env / "work"
    stdout = run_nb07(offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), "ULTRALYTICS_CHECK": "off"})
    assert "2. Round trip OK" in stdout
    assert "Originals untouched" in stdout
    out = work / "outputs" / "yolo_dataset"
    expected = json.loads((EXPECTED / "expected_report.json").read_text(encoding="utf-8"))

    # Labels: exactly the hand-written files, no more, no fewer.
    got = {p.relative_to(out / "labels").as_posix(): read_text_lf(p) for p in (out / "labels").rglob("*.txt")}
    want = {p.relative_to(EXPECTED / "labels").as_posix(): read_text_lf(p)
            for p in (EXPECTED / "labels").rglob("*.txt")}
    assert got == want
    images = sorted(p.relative_to(out / "images").as_posix() for p in (out / "images").rglob("*.png"))
    assert images == sorted(k.replace(".txt", ".png") for k in want)
    for rel in images:  # copies are byte-identical to the originals
        assert (out / "images" / rel).read_bytes() == (FIXTURE / "data" / "images" / rel).read_bytes()

    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train\n" in yaml and "val: images/val\n" in yaml
    assert yaml.rstrip().endswith("\n".join(f'  {i}: "{n}"' for i, n in enumerate(expected["data_yaml_names"])))

    report = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert report["class_map"] == expected["class_map"]
    assert {str(i["annotation_id"]): i["reason"] for i in report["skipped_annotations"]} == expected["skipped_annotations"]
    assert {f"{i['split']}/{i['file_name']}": i["reason"] for i in report["excluded_images"]} == expected["excluded_images"]
    assert sorted(report["negative_images"]) == expected["negative_images"]
    assert report["partially_labeled_images"] == {"policy": "excluded",
                                                  "images": expected["partially_labeled_images"]}
    assert {s: v["images_written"] for s, v in report["summary"].items()} == expected["images_written"]
    assert {s: v["boxes_written"] for s, v in report["summary"].items()} == expected["boxes_written"]
    assert report["checks"]["roundtrip"]["boxes_checked"] == sum(expected["boxes_written"].values())
    assert "created_utc" not in report  # no run time in the archived report (identical ZIP bytes)
    assert report["checks"]["roundtrip"]["max_error_px"] < 0.01

    with open(out / "conversion_issues.csv", encoding="utf-8") as fh:
        issues = list(csv.DictReader(fh))
    clipped = [int(i["annotation_id"]) for i in issues if i["reason"] == "clipped"]
    seg = {i["annotation_id"]: i["detail"].split()[0] for i in issues if i["reason"] == "segmentation_not_converted"}
    assert clipped == expected["clipped_annotations"]
    assert seg == expected["segmentation_not_converted"]

    with open(out / "class_map.csv", encoding="utf-8") as fh:
        assert [(r["yolo_id"], r["coco_id"], r["name"]) for r in csv.DictReader(fh)] == [
            (str(c["yolo_id"]), str(c["coco_id"]), c["name"]) for c in expected["class_map"]]

    names = zipfile.ZipFile(work / "outputs" / "yolo_dataset.zip").namelist()
    assert "yolo_dataset/data.yaml" in names and "yolo_dataset/conversion_report.json" in names
    assert sum(n.startswith("yolo_dataset/labels/") for n in names) == len(want)
    assert not any(n.endswith(".cache") or ".imagescv_nb_owned" in n for n in names)
    assert (work / "outputs" / "overlay_check.png").is_file()


def run_nb07(workdir, params):
    """Execute notebook 07 with injected parameters (same mechanism as the notebook 05 test)."""
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    injected = nbformat.v4.new_code_cell("# Injected by tests/test_notebook07_offline.py\n"
                                         + "\n".join(f"{k} = {v!r}" for k, v in params.items()))
    injected.metadata["tags"] = ["injected-parameters"]
    nb.cells.insert(index + 1, injected)
    run_dir = workdir / "run"
    run_dir.mkdir(exist_ok=True)
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3",
                                     resources={"metadata": {"path": str(run_dir)}})
    client.execute()
    nbformat.write(nb, workdir / "executed07.ipynb")
    text = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                text.append(output.get("text", ""))
    return "".join(text)


def test_notebook07_user_coco_zip_offline(offline_env):
    """user_coco from one ZIP: the fixture files repackaged the way a user would upload them."""
    data = FIXTURE / "data"
    user_zip = offline_env / "my_coco.zip"
    with zipfile.ZipFile(user_zip, "w") as zf:
        for p in sorted(data.rglob("*")):
            if p.is_file() and p.name != "manifest.csv":
                zf.write(p, f"my_coco/{p.relative_to(data).as_posix()}")
    work = offline_env / "work"
    stdout = run_nb07(offline_env, {
        "DATA_SOURCE": "user_coco", "USER_ZIP": str(user_zip),
        "USER_COCO_JSON": {"train": "my_coco/annotations/instances_train.json",
                           "val": "my_coco/annotations/instances_val.json"},
        "USER_IMAGE_DIR": {"train": "my_coco/images/train", "val": "my_coco/images/val"},
        "ON_ALL_SKIPPED": "keep_empty", "KEEP_PARTIALLY_LABELED": True,
        "WORK_DIR": str(work), "ULTRALYTICS_CHECK": "off"})
    assert "Round trip OK" in stdout
    out = work / "outputs" / "yolo_dataset"
    expected = json.loads((EXPECTED / "expected_report.json").read_text(encoding="utf-8"))["keep_partially_labeled"]
    # keep_empty: the image whose only annotation is malformed is kept with an empty label file
    assert (out / "labels" / "val" / "only_invalid_007.txt").read_bytes() == b""
    # KEEP_PARTIALLY_LABELED: the two partially labeled images are written with their valid boxes
    for rel, text in expected["labels"].items():
        assert read_text_lf(out / "labels" / rel) == text, rel
    report = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["train"]["images_written"] == expected["images_written"]["train"]
    assert report["summary"]["val"]["images_written"] == 3 and report["summary"]["val"]["negatives"] == 2
    assert {s: v["boxes_written"] for s, v in report["summary"].items()} == expected["boxes_written"]
    assert {str(i["annotation_id"]): i["reason"] for i in report["skipped_annotations"]} == expected["skipped_annotations"]
    assert report["partially_labeled_images"] == {"policy": "kept",
                                                  "images": ["train/crowd_004.png", "val/shapes_005.png"]}
    with open(out / "conversion_issues.csv", encoding="utf-8") as fh:
        seg = {i["annotation_id"]: i["detail"].split()[0] for i in csv.DictReader(fh)
               if i["reason"] == "segmentation_not_converted"}
    assert seg == expected["segmentation_not_converted"]
    assert report["provenance"]["user_zip"]["name"] == "my_coco.zip"


def test_notebook07_same_input_gives_identical_zip_bytes(offline_env):
    """Two runs on the same input in the same folder produce byte-identical export ZIPs."""
    import hashlib

    work = offline_env / "work"
    params = {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), "ULTRALYTICS_CHECK": "off"}
    run_nb07(offline_env, params)
    first = hashlib.sha256((work / "outputs" / "yolo_dataset.zip").read_bytes()).hexdigest()
    run_nb07(offline_env, params)
    assert hashlib.sha256((work / "outputs" / "yolo_dataset.zip").read_bytes()).hexdigest() == first


def test_notebook07_never_empties_a_folder_it_did_not_create(offline_env):
    """An existing, non-empty user_data folder without the ownership marker is left alone."""
    nbclient = pytest.importorskip("nbclient")
    data = FIXTURE / "data"
    user_zip = offline_env / "my_coco.zip"
    with zipfile.ZipFile(user_zip, "w") as zf:
        for p in sorted(data.rglob("*.json")):
            zf.write(p, f"my_coco/{p.relative_to(data).as_posix()}")
    work = offline_env / "work"
    mine = work / "user_data" / "my_notes.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("not the notebook's", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_nb07(offline_env, {"DATA_SOURCE": "user_coco", "USER_ZIP": str(user_zip),
                               "USER_COCO_JSON": {"train": "my_coco/annotations/instances_train.json"},
                               "USER_IMAGE_DIR": "my_coco/images/train", "WORK_DIR": str(work),
                               "ULTRALYTICS_CHECK": "off"})
    assert "was not created by this notebook" in str(err.value)
    assert mine.read_text(encoding="utf-8") == "not the notebook's"


def test_notebook07_refuses_a_folder_owned_by_another_notebook(offline_env):
    """outputs/yolo_dataset was created and marked by notebook 05 (shared WORK_DIR): stop, delete nothing."""
    nbclient = pytest.importorskip("nbclient")
    work = offline_env / "work"
    folder = work / "outputs" / "yolo_dataset"
    folder.mkdir(parents=True)
    (folder / ".imagescv_nb_owned").write_text("nb05\n", encoding="utf-8")
    (folder / "nb05_result.txt").write_text("notebook 05's output", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_nb07(offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), "ULTRALYTICS_CHECK": "off"})
    assert "this folder belongs to notebook 05" in str(err.value) and "choose another WORK_DIR" in str(err.value)
    assert (folder / "nb05_result.txt").read_text(encoding="utf-8") == "notebook 05's output"
    assert (folder / ".imagescv_nb_owned").read_text(encoding="utf-8") == "nb05\n"


def test_notebook07_fixture_ultralytics_load(tmp_path, monkeypatch):
    """Optional: the official Ultralytics loader reads the fixture output (skipped without ultralytics).

    Not network-blocked: Ultralytics may fetch its plotting font on first use.
    """
    pytest.importorskip("ultralytics")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("IMAGESCV_NB_REPO_ROOT", str(REPO_ROOT))
    monkeypatch.chdir(tmp_path)
    stdout = run_nb07(tmp_path, {"DATA_SOURCE": "fixture", "WORK_DIR": str(tmp_path / "work"),
                                 "ULTRALYTICS_CHECK": "auto"})
    assert "Ultralytics dataset-load check OK" in stdout
    assert "[train] Ultralytics" in stdout and "'backgrounds': 1}" in stdout
    report = json.loads((tmp_path / "work/outputs/yolo_dataset/conversion_report.json").read_text(encoding="utf-8"))
    assert report["checks"]["ultralytics"]["splits"] == {
        "train": {"images": 3, "boxes": 5, "backgrounds": 1}, "val": {"images": 1, "boxes": 0, "backgrounds": 1}}


INSTALL_MOCK = textwrap.dedent('''
    # Injected by tests/test_notebook07_offline.py: pretend ultralytics is missing until the notebook runs
    # "pip install"; the pip call itself is recorded instead of executed (no install in the test venv).
    import importlib.util as _ilu
    import subprocess as _sp

    _real_find_spec, _real_run = _ilu.find_spec, _sp.run
    PIP_CALLS = []


    def _find_spec(name, *args, **kwargs):
        if name == "ultralytics" and not PIP_CALLS:
            return None
        return _real_find_spec(name, *args, **kwargs)


    def _run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and list(cmd[1:4]) == ["-m", "pip", "install"]:
            PIP_CALLS.append(list(cmd[1:]))
            return _sp.CompletedProcess(cmd, 0)
        return _real_run(cmd, *args, **kwargs)


    _ilu.find_spec, _sp.run = _find_spec, _run
''')


def test_notebook07_ultralytics_check_install_path(tmp_path, monkeypatch):
    """ULTRALYTICS_CHECK = "install" in a runtime without ultralytics: the notebook pip-installs the
    tested version, then runs the loader check. The pip call is mocked (recorded, not executed); the
    already-installed ultralytics plays the freshly installed one. Skipped without ultralytics."""
    pytest.importorskip("ultralytics")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("IMAGESCV_NB_REPO_ROOT", str(REPO_ROOT))
    monkeypatch.chdir(tmp_path)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    params = {"DATA_SOURCE": "fixture", "WORK_DIR": str(tmp_path / "work"), "ULTRALYTICS_CHECK": "install"}
    injected = nbformat.v4.new_code_cell("\n".join(f"{k} = {v!r}" for k, v in params.items()) + "\n" + INSTALL_MOCK)
    nb.cells.insert(index + 1, injected)
    nb.cells.append(nbformat.v4.new_code_cell('print("PIP_CALLS:", PIP_CALLS)'))
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3",
                                     resources={"metadata": {"path": str(tmp_path)}})
    client.execute()
    stdout = "".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", [])
                     if o.get("output_type") == "stream")
    version = next(line for line in nb.cells[index + 2].source.splitlines() if line.startswith("ULTRALYTICS_VERSION"))
    pinned = version.split('"')[1]
    assert f"Installing ultralytics=={pinned} into this runtime" in stdout
    assert f"PIP_CALLS: [['-m', 'pip', 'install', '-q', 'ultralytics=={pinned}']]" in stdout
    assert "Ultralytics dataset-load check OK" in stdout
    report = json.loads((tmp_path / "work/outputs/yolo_dataset/conversion_report.json").read_text(encoding="utf-8"))
    assert report["checks"]["ultralytics"]["status"] == "ran"
