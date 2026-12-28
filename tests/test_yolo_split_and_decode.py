"""Regression tests for the split and image-decoding rules of notebooks 02 and 03.

Unit tests run the notebooks' shared ``yolo-label-lib`` cell (loaded from each
notebook, so both copies are tested) on small YOLO folders built here:

* train + test without val: val is taken from train only, test stays test;
* train / val / test: every folder is kept;
* images inside and outside split folders: refused, nothing is guessed;
* the same image in train and test: the test copy is kept whatever the file names,
  copies with different labels are all left out;
* a JPEG whose header is readable but whose data is cut off, and a corrupt file,
  are 'invalid' with a reason (the old header-only size check accepted the first);
* the pixel limit is applied before decoding and EXIF orientation is applied.

Two bounded offline executions per notebook (user ZIP with train + test, no val,
a truncated JPEG, a corrupt image and a train/test duplicate) check the same rules
end to end: non-strict mode leaves the bad images out and lists them, strict mode
stops, and no supplied test image reaches train or val.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("nbformat")
np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("yaml")

from PIL import Image, ImageFile  # noqa: E402

from yolo_nb_testutil import NB02, NB03, load_fixture_module, load_label_lib  # noqa: E402

BOX = "0 0.500000 0.500000 0.400000 0.400000\n"
POLY = "0 0.300000 0.300000 0.700000 0.300000 0.700000 0.700000 0.300000 0.700000\n"


@pytest.fixture(scope="module", params=[NB02, NB03], ids=["nb02", "nb03"])
def lib(request):
    return load_label_lib(request.param)


def jpeg_bytes(seed: int, size=(100, 100), exif_orientation=None) -> bytes:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    buf = io.BytesIO()
    kwargs = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif.tobytes()
    image.save(buf, format="JPEG", quality=90, **kwargs)
    return buf.getvalue()


def truncated_jpeg(seed: int = 99) -> bytes:
    """A 100x100 JPEG with its last 60 bytes removed (a reproduction of a truncated upload)."""
    return jpeg_bytes(seed)[:-60]


def build(root: Path, layout: dict[str, list[str]], *, label=BOX, data=None) -> Path:
    """layout: {"train": [...stems], "test": [...], "": [...] (no split folder)}."""
    data = data or {}
    seed = 0
    for split, stems in layout.items():
        for stem in stems:
            seed += 1
            img_dir = root / "images" / split if split else root / "images"
            lbl_dir = root / "labels" / split if split else root / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / f"{stem}.jpg").write_bytes(data.get(stem, jpeg_bytes(seed)))
            (lbl_dir / f"{stem}.txt").write_text(label, encoding="utf-8")
    (root / "data.yaml").write_text("names:\n  0: thing\n", encoding="utf-8")
    return root


def usable_records(lib, root: Path, task="detect"):
    index = lib["index_yolo_dataset"](root, task, ["labels"])
    usable, report = lib["resolve_duplicates"](
        [r for r in index["records"] if r["status"] in ("labeled", "negative")])
    return index, usable, report


def split_of(records) -> dict[str, str]:
    return {r["relpath"]: r["split"] for r in records}


# --- split rules --------------------------------------------------------------

def test_train_and_test_without_val_keeps_test_and_takes_val_from_train(lib, tmp_path):
    """8 images in images/train, 2 in images/test, no val (the reproduced case)."""
    root = build(tmp_path, {"train": [str(i) for i in range(8)], "test": ["8", "9"]})
    _, usable, _ = usable_records(lib, root)
    method = lib["plan_split"](usable, 20)
    splits = split_of(usable)
    assert splits["images/test/8.jpg"] == "test" and splits["images/test/9.jpg"] == "test"
    test_ids = {p for p, s in splits.items() if p.startswith("images/test/")}
    assert {p for p, s in splits.items() if s in ("train", "val")}.isdisjoint(test_ids)
    assert {p for p, s in splits.items() if s == "val"} and all(
        p.startswith("images/train/") for p, s in splits.items() if s == "val")
    assert "kept the test folder untouched" in method and "val was taken from the train folder only" in method
    assert "not stratified by class" in method


def test_train_val_test_folders_are_kept(lib, tmp_path):
    root = build(tmp_path, {"train": ["a", "b", "c"], "val": ["d"], "test": ["e", "f"]})
    _, usable, _ = usable_records(lib, root)
    assert lib["plan_split"](usable, 20) == "kept the train/val/test folders of the source"
    assert all(r["split"] == r["split_hint"] for r in usable)


@pytest.mark.parametrize("alias", ["holdout", "testing"])
def test_holdout_folder_counts_as_test(lib, tmp_path, alias):
    root = build(tmp_path, {"train": ["a", "b", "c", "d", "e"], alias: ["h"]})
    _, usable, _ = usable_records(lib, root)
    lib["plan_split"](usable, 20)
    assert split_of(usable)[f"images/{alias}/h.jpg"] == "test"


def test_mixed_known_and_unknown_folders_are_refused(lib, tmp_path):
    root = build(tmp_path, {"train": ["a", "b", "c"], "test": ["d"], "": ["loose1", "loose2"]})
    _, usable, _ = usable_records(lib, root)
    with pytest.raises(ValueError, match="Mixed layout") as err:
        lib["plan_split"](usable, 20)
    assert "images/loose1.jpg" in str(err.value) and "will not guess" in str(err.value)


def test_split_folders_without_train_are_refused(lib, tmp_path):
    root = build(tmp_path, {"val": ["a", "b"], "test": ["c"]})
    _, usable, _ = usable_records(lib, root)
    with pytest.raises(ValueError, match="no train folder"):
        lib["plan_split"](usable, 20)


def test_too_few_train_images_to_take_val_from_is_a_clear_error(lib, tmp_path):
    root = build(tmp_path, {"train": ["a"], "test": ["t1", "t2"]})
    _, usable, _ = usable_records(lib, root)
    with pytest.raises(ValueError, match="no val folder") as err:
        lib["plan_split"](usable, 20)
    assert "images/val" in str(err.value)


def test_no_split_folders_uses_the_deterministic_hash_split(lib, tmp_path):
    root = build(tmp_path, {"": [f"x{i}" for i in range(10)]})
    _, usable, _ = usable_records(lib, root)
    method = lib["plan_split"](usable, 20)
    assert method.startswith("no split folders") and "not stratified by class" in method
    first = split_of(usable)
    assert set(first.values()) == {"train", "val"}
    _, again, _ = usable_records(lib, root)
    lib["plan_split"](again, 20)
    assert split_of(again) == first  # deterministic


def test_train_only_takes_val_from_train(lib, tmp_path):
    root = build(tmp_path, {"train": [f"t{i}" for i in range(10)]})
    _, usable, _ = usable_records(lib, root)
    method = lib["plan_split"](usable, 20)
    assert set(split_of(usable).values()) == {"train", "val"} and "kept the test" not in method


@pytest.mark.parametrize("train_name, test_name", [("aaa", "zzz"), ("zzz", "aaa")])
def test_same_image_in_train_and_test_keeps_the_test_copy_whatever_the_names(lib, tmp_path, train_name, test_name):
    shared = jpeg_bytes(1234)
    root = build(tmp_path, {"train": ["t1", "t2", "t3", "t4", train_name], "test": [test_name, "u"]},
                 data={train_name: shared, test_name: shared})
    _, usable, report = usable_records(lib, root)
    assert len(report) == 1
    assert report[0]["kept"] == f"images/test/{test_name}.jpg"
    assert report[0]["removed"] == [f"images/train/{train_name}.jpg"]
    assert "same image in test and train" in report[0]["reason"]
    lib["plan_split"](usable, 20)
    assert split_of(usable)[f"images/test/{test_name}.jpg"] == "test"
    assert f"images/train/{train_name}.jpg" not in split_of(usable)


def test_duplicate_with_different_labels_is_left_out_everywhere(lib, tmp_path):
    shared = jpeg_bytes(4321)
    root = build(tmp_path, {"train": ["a", "b", "c", "dup"], "test": ["dup2"]},
                 data={"dup": shared, "dup2": shared})
    (root / "labels" / "test" / "dup2.txt").write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")
    _, usable, report = usable_records(lib, root)
    assert report[0]["kept"] is None and len(report[0]["removed"]) == 2
    assert "different labels" in report[0]["reason"]
    assert not any("dup" in r["relpath"] for r in usable)


def test_class_coverage_reports_classes_missing_from_a_split(lib, tmp_path):
    root = build(tmp_path, {"train": ["a", "b"], "val": ["c"]})
    (root / "labels" / "train" / "b.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text("names:\n  0: cat\n  1: dog\n", encoding="utf-8")
    _, usable, _ = usable_records(lib, root)
    lib["plan_split"](usable, 20)
    assert lib["class_coverage"](usable, ["cat", "dog"], ["train", "val"]) == {"train": [], "val": ["dog"]}


# --- full decode before an image counts as usable ----------------------------------

def test_truncated_jpeg_with_readable_header_is_invalid(lib, tmp_path):
    root = build(tmp_path, {"train": ["ok", "cut"]}, data={"cut": truncated_jpeg()})
    cut = root / "images" / "train" / "cut.jpg"
    assert lib["oriented_size"](cut) == (100, 100)  # the header alone looks fine ...
    index = lib["index_yolo_dataset"](root, "detect", ["labels"])
    rec = {r["relpath"]: r for r in index["records"]}["images/train/cut.jpg"]
    assert rec["status"] == "invalid"  # ... but the image is not accepted as labeled
    assert "cannot be decoded" in rec["image_problem"] and "truncated" in rec["image_problem"]
    assert {r["relpath"]: r["status"] for r in index["records"]}["images/train/ok.jpg"] == "labeled"
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False  # never switched on globally


@pytest.mark.parametrize("content", [b"not an image at all", b"\xff\xd8\xff\xe0" + b"\x00" * 40, b""])
def test_corrupt_image_is_invalid_with_a_reason(lib, tmp_path, content):
    root = build(tmp_path, {"train": ["ok", "bad"]}, data={"bad": content})
    index = lib["index_yolo_dataset"](root, "detect", ["labels"])
    rec = {r["relpath"]: r for r in index["records"]}["images/train/bad.jpg"]
    assert rec["status"] == "invalid" and "cannot be decoded" in rec["image_problem"]


def test_truncated_png_is_invalid(lib, tmp_path):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(5).integers(0, 255, (80, 80, 3), dtype=np.uint8)).save(buf, "PNG")
    image = tmp_path / "images" / "a.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(buf.getvalue()[:-200])
    size, problem = lib["inspect_image"](image)
    assert size is None and "cannot be decoded" in problem


def test_pixel_limit_is_checked_before_decoding(lib, tmp_path, monkeypatch):
    root = build(tmp_path, {"train": ["big"]}, data={"big": jpeg_bytes(7, size=(300, 200))})
    decoded = []
    real_load = ImageFile.ImageFile.load
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: decoded.append(1) or real_load(self))
    index = lib["index_yolo_dataset"](root, "detect", ["labels"], max_pixels=300 * 200 - 1)
    rec = index["records"][0]
    assert rec["status"] == "invalid" and "MAX_IMAGE_PIXELS" in rec["image_problem"]
    assert decoded == []  # rejected from the header, no pixel data decoded


def test_exif_orientation_is_applied_after_decoding(lib, tmp_path):
    root = build(tmp_path, {"train": ["rot"]}, data={"rot": jpeg_bytes(3, size=(120, 60), exif_orientation=6)})
    index = lib["index_yolo_dataset"](root, "detect", ["labels"])
    assert (index["records"][0]["width"], index["records"][0]["height"]) == (60, 120)
    assert index["records"][0]["status"] == "labeled"


# --- end to end: user ZIP, train + test without val, bad images, a cross-split copy ----------

def bad_split_zip(path: Path, tmp: Path, task: str) -> dict:
    """Fixture shapes as a user ZIP: train and test folders, no val; plus a truncated JPEG and a
    corrupt image (with valid labels) in train, and a byte-identical copy of a test image in train."""
    src = tmp / "fixture_src"
    load_fixture_module().build_fixture(src)
    label_folder = "labels" if task == "detect" else "yolo_segments"
    ids = sorted(p.stem for p in (src / "images").glob("*.png"))
    test_ids = ["geo_03", "geo_04", "geo_09", "geo_14"]  # geo_14 is a negative
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("my_dataset/data.yaml", "names:\n  0: rectangle\n  1: ellipse\n  2: triangle\n")
        for image_id in ids:
            split = "test" if image_id in test_ids else "train"
            zf.write(src / "images" / f"{image_id}.png", f"my_dataset/images/{split}/{image_id}.png")
            zf.write(src / label_folder / f"{image_id}.txt", f"my_dataset/labels/{split}/{image_id}.txt")
        a_label = (src / label_folder / "geo_04.txt").read_bytes()
        zf.writestr("my_dataset/images/train/cut_off.jpg", truncated_jpeg())
        zf.writestr("my_dataset/labels/train/cut_off.txt", BOX if task == "detect" else POLY)
        zf.writestr("my_dataset/images/train/corrupt.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
        zf.writestr("my_dataset/labels/train/corrupt.txt", BOX if task == "detect" else POLY)
        # The same photo as test/geo_04, under a name that sorts first, in train.
        zf.write(src / "images" / "geo_04.png", "my_dataset/images/train/aaa_copy_of_geo_04.png")
        zf.writestr("my_dataset/labels/train/aaa_copy_of_geo_04.txt", a_label)
    return {"test_ids": test_ids}


E2E = [(NB02, "detect"), (NB03, "segment")]


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    pytest.importorskip("nbclient")
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from yolo_nb_testutil import offline_environment

    return offline_environment(tmp_path, monkeypatch)


FAST = {"PRETRAINED": False, "EPOCHS": 1, "IMGSZ": 64, "WORKERS": 0, "DEVICE": "cpu", "VAL_PCT": 25}


@pytest.mark.parametrize("notebook, task", E2E, ids=["nb02", "nb03"])
def test_notebook_keeps_supplied_test_split_and_leaves_out_undecodable_images(offline_env, notebook, task):
    from yolo_nb_testutil import run_notebook

    user_zip = offline_env / "train_test_no_val.zip"
    info = bad_split_zip(user_zip, offline_env, task)
    work = offline_env / "work"
    stdout, _ = run_notebook(notebook, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                                     "STRICT_LABELS": False, "WORK_DIR": str(work), **FAST})
    assert "Checkpoint reload OK" in stdout
    metrics = json.loads((work / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    data = metrics["data"]
    assert "kept the test folder untouched" in data["split_method"]
    assert "not stratified by class" in data["split_method"]

    manifest = list(csv.DictReader(io.StringIO((work / "outputs" / "data_manifest.csv").read_text(encoding="utf-8"))))
    by_split = {s: {r["image_id"] for r in manifest if r["split"] == s} for s in ("train", "val", "test")}
    assert by_split["test"] == set(info["test_ids"])  # every supplied test image, and only those
    assert not (by_split["train"] | by_split["val"]) & set(info["test_ids"])
    assert by_split["val"] and "aaa_copy_of_geo_04" not in by_split["train"] | by_split["val"]
    assert metrics["test"] is not None  # the held-out split is scored at the end

    # The cross-split copy: the test copy is kept, the train copy is left out.
    dup = data["duplicates"]
    assert len(dup) == 1 and dup[0]["kept"].endswith("images/test/geo_04.png")
    assert dup[0]["removed"][0].endswith("images/train/aaa_copy_of_geo_04.png")

    # Undecodable images are left out and listed with the reason.
    reasons = {Path(k).name: v for k, v in data["left_out_reasons"].items()}
    assert set(reasons) == {"cut_off.jpg", "corrupt.png"}
    assert "truncated" in reasons["cut_off.jpg"] and "cannot be decoded" in reasons["corrupt.png"]
    assert "cut_off.jpg: invalid: image cannot be decoded" in stdout


@pytest.mark.parametrize("notebook, task", E2E, ids=["nb02", "nb03"])
def test_notebook_strict_mode_stops_on_a_truncated_jpeg(offline_env, notebook, task):
    import nbclient
    from yolo_nb_testutil import run_notebook

    user_zip = offline_env / "train_test_no_val.zip"
    bad_split_zip(user_zip, offline_env, task)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(notebook, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                             "WORK_DIR": str(offline_env / "work"), **FAST})
    message = str(err.value)
    assert "2 image(s) have a missing or invalid label file, or an image that cannot be decoded" in message
    assert not (offline_env / "work" / "dataset").exists()  # stopped before anything was written for training
