"""Bounded offline CPU execution of notebook 03 (YOLO instance segmentation).

Runs the notebook on the code-generated geometry fixture (polygons, PNG masks,
4 negatives, images with two separate and two touching instances) with network
access blocked, GPUs hidden, random initial weights (no checkpoint download),
1 epoch at 64 px. This checks the pipeline wiring and the label cross-checks,
not model quality. Skips cleanly when Ultralytics is not installed.
"""
import csv
import io
import json
import zipfile

import pytest

pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("yaml")
pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_nb_testutil import NB03, load_fixture_module, offline_environment, run_notebook  # noqa: E402

FAST = {"PRETRAINED": False, "EPOCHS": 1, "IMGSZ": 64, "WORKERS": 0, "DEVICE": "cpu", "VAL_PCT": 25}


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    return offline_environment(tmp_path, monkeypatch)


def test_notebook03_fixture_offline_cpu(offline_env):
    work = offline_env / "work"
    stdout, _ = run_notebook(NB03, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "ENGINEERING TEST FIXTURE" in stdout
    assert "Label folder used: 'yolo_segments'" in stdout
    assert "Drew 18 of 18 labeled instances on 16 of 16 images" in stdout
    assert "MASK mAP50:" in stdout and "MASK mAP50-95:" in stdout
    assert "Checkpoint reload OK" in stdout
    out = work / "outputs"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    for name in ("data.yaml", "data_manifest.csv", "predictions.csv", "validated_labels.zip",
                 metrics["model"]["checkpoint"]):
        assert (out / name).is_file(), f"missing artifact {name}"
    assert metrics["task"] == "segment"
    val = metrics["val"]
    assert 0.0 <= val["mask_map50"] <= 1.0 and 0.0 <= val["mask_map50_95"] <= 1.0
    assert "box_map50" not in val  # box scores are only reported as "..._for_comparison"
    assert "box_map50_for_comparison" in val

    checks = metrics["label_checks"]
    assert checks["objects"] == 18
    assert checks["box_rows_matched"] == 18 and checks["max_box_vs_polygon_px"] < 0.01
    assert checks["png_masks_matched"] == 18 and checks["png_vs_polygon_iou_min"] > 0.98
    assert checks["check_kind"].startswith("strict") and checks["png_iou_threshold"] == 0.94
    assert checks["png_pairs_below_threshold"] == 0 and checks["png_vs_polygon_iou_quantiles"]["min"] > 0.98
    assert checks["box_tolerance_px"] == 1.5 and checks["downsampled_images"] == 0
    assert "Distribution: 0.00-0.50: 0" in stdout
    assert checks["images_with_several_objects"] == 5
    assert checks["problems"] == []

    # Polygon rows written for training are the fixture's polygons; geo_04's two touching
    # rectangles stay two rows.
    manifest = list(csv.DictReader(io.StringIO((out / "data_manifest.csv").read_text(encoding="utf-8"))))
    fixture_polys = work / "source" / "yolo_geometry_fixture" / "yolo_segments"
    with zipfile.ZipFile(out / "validated_labels.zip") as zf:
        for row in manifest:
            written = zf.read(f"labels/{row['split']}/{row['image_id']}.txt").decode()
            assert written == (fixture_polys / f"{row['image_id']}.txt").read_text(encoding="utf-8")
            assert all(len(line.split()) >= 7 for line in written.splitlines())
        geo04 = next(r for r in manifest if r["image_id"] == "geo_04")
        assert len(zf.read(f"labels/{geo04['split']}/geo_04.txt").decode().splitlines()) == 2

    from ultralytics import YOLO
    model = YOLO(str(out / metrics["model"]["checkpoint"]))
    assert model.task == "segment"


def test_notebook03_rejects_box_rows_in_a_segmentation_dataset(offline_env):
    import nbclient

    src = offline_env / "fixture_src"
    load_fixture_module().build_fixture(src)
    user_zip = offline_env / "boxes_only.zip"
    with zipfile.ZipFile(user_zip, "w") as zf:  # Ultralytics layout, but labels/ holds box rows
        for image in sorted((src / "images").glob("*.png")):
            zf.write(image, f"ds/images/train/{image.name}")
            zf.write(src / "labels" / f"{image.stem}.txt", f"ds/labels/train/{image.stem}.txt")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB03, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                         "WORK_DIR": str(offline_env / "work"), **FAST})
    assert "12 image(s) have a missing or invalid label file" in str(err.value)
    stdout_hint = "this is a box row"
    executed = (offline_env / "executed_03_train_yolo_instance_segmentation.ipynb").read_text(encoding="utf-8")
    assert stdout_hint in executed


def test_notebook03_never_empties_a_folder_it_did_not_create(offline_env):
    """The fixture's extraction folder already holds someone's files without the marker: stop, delete nothing."""
    import nbclient

    work = offline_env / "work"
    mine = work / "source" / "yolo_geometry_fixture" / "keep.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("not the notebook's", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB03, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "was not created by this notebook" in str(err.value)
    assert mine.read_text(encoding="utf-8") == "not the notebook's"
    assert sorted(p.name for p in mine.parent.iterdir()) == ["keep.txt"]


def test_notebook03_refuses_a_folder_owned_by_another_notebook(offline_env):
    """The fixture's extraction folder was created and marked by notebook 02: stop, delete nothing."""
    import nbclient

    work = offline_env / "work"
    folder = work / "source" / "yolo_geometry_fixture"
    folder.mkdir(parents=True)
    (folder / ".imagescv_nb_owned").write_text("nb02\n", encoding="utf-8")
    (folder / "nb02_result.txt").write_text("notebook 02's output", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB03, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "this folder belongs to notebook 02" in str(err.value) and "choose another WORK_DIR" in str(err.value)
    assert (folder / "nb02_result.txt").read_text(encoding="utf-8") == "notebook 02's output"
    assert (folder / ".imagescv_nb_owned").read_text(encoding="utf-8") == "nb02\n"


def notebook_copy(tmp_path, replacements):
    """A copy of notebook 03 with exact source replacements (each must hit once), for testing settings
    that live inside a cell rather than in the parameters cell."""
    import nbformat

    nb = nbformat.read(NB03, as_version=4)
    for old, new in replacements.items():
        hits = [c for c in nb.cells if old in c.source]
        assert len(hits) == 1, old
        hits[0].source = hits[0].source.replace(old, new)
    path = tmp_path / NB03.name
    nbformat.write(nb, path)
    return path


def fixture_zip_with_trimmed_masks(env, keep_fraction, only_first=False):
    """The geometry fixture as a user ZIP, with PNG masks cut to `keep_fraction` of their pixels
    (bottom rows first), so each trimmed mask has IoU of about `keep_fraction` with its polygon."""
    import numpy as np
    from PIL import Image

    src = env / "fixture_src"
    load_fixture_module().build_fixture(src)
    mask_files = sorted((src / "masks").glob("*.png"))
    for f in mask_files[:1] if only_first else mask_files:
        arr = np.asarray(Image.open(f).convert("L")) > 0
        flat = arr.ravel().copy()
        on = np.flatnonzero(flat)
        flat[on[round(keep_fraction * len(on)):]] = False
        Image.fromarray((flat.reshape(arr.shape) * 255).astype(np.uint8)).save(f)
    user_zip = env / "trimmed.zip"
    with zipfile.ZipFile(user_zip, "w") as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.parent.name in ("images", "yolo_segments", "labels", "masks"):
                zf.write(p, f"ds/{p.relative_to(src).as_posix()}")
        zf.write(src / "data.yaml", "ds/data.yaml")
    return user_zip


KNOWN = 'KNOWN_EXPORT = DATA_SOURCE in ("imagescv_cat_sample", "fixture")'


@pytest.mark.parametrize("keep, only_first, message", [
    (0.92, True, "match their polygon only at IoU 0.9"),  # one mask between 0.9 and 0.94
    (0.96, False, "median IoU between PNG masks and polygons is 0.9"),  # every mask >= 0.94, median < 0.98
])
def test_notebook03_strict_mask_check_for_known_exports(offline_env, keep, only_first, message):
    """Known exports need every PNG mask at IoU >= 0.94 and the median at >= 0.98."""
    import nbclient

    user_zip = fixture_zip_with_trimmed_masks(offline_env, keep, only_first)
    strict = notebook_copy(offline_env, {KNOWN: "KNOWN_EXPORT = True  # forced by the test"})
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(strict, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                           "WORK_DIR": str(offline_env / "work"), **FAST})
    assert message in str(err.value) or message in (
        offline_env / f"executed_{NB03.stem}.ipynb").read_text(encoding="utf-8")
    assert "disagreement(s) between the polygons and the other formats" in str(err.value)


def test_notebook03_user_data_mask_check_stays_approximate(offline_env):
    """The same trimmed masks in a user's ZIP are not an error: IoU 0.96 is above the 0.9 listing level."""
    user_zip = fixture_zip_with_trimmed_masks(offline_env, 0.96)
    work = offline_env / "work"
    stdout, _ = run_notebook(NB03, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                                 "WORK_DIR": str(work), **FAST})
    checks = json.loads((work / "outputs" / "metrics.json").read_text(encoding="utf-8"))["label_checks"]
    assert checks["check_kind"].startswith("approximate") and checks["png_iou_threshold"] == 0.9
    assert checks["png_iou_median_threshold"] is None and checks["problems"] == []
    assert 0.94 < checks["png_vs_polygon_iou_median"] < 0.98


def test_notebook03_instance_caps_are_applied_and_reported(offline_env):
    """With tiny caps the run still completes, says the cap was hit, and compares only what the caps allow."""
    capped = notebook_copy(offline_env, {
        "DIAG_MAX_INSTANCES_PER_IMAGE = 50 ": "DIAG_MAX_INSTANCES_PER_IMAGE = 1 ",
        "DIAG_MAX_INSTANCES_PER_RUN = 2_000 ": "DIAG_MAX_INSTANCES_PER_RUN = 5 "})
    work = offline_env / "work"
    stdout, _ = run_notebook(capped, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "Instance cap reached: 5 instance(s) drawn and compared, 13 not compared" in stdout
    metrics = json.loads((work / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    checks = metrics["label_checks"]
    caps = checks["instance_caps"]
    assert caps["per_image"] == 1 and caps["per_run"] == 5
    assert caps["label_check_compared"] == 5 and caps["label_check_skipped"] == 13
    assert checks["objects"] == 5 and checks["png_masks_matched"] <= 5
    assert checks["box_rows_matched"] == 18  # box rows need no masks: all still checked
    assert checks["problems"] == []
    assert caps["prediction_compared"] <= 5
    m = metrics["val"]["matching_at_conf"]
    assert m.get("labeled", 0) == m.get("matched", 0) + m.get("missed", 0)  # only images within the caps


def test_notebook03_figures_use_downscaled_images(offline_env):
    """diag_image returns at most DIAG_MAX_SIDE px on the long side, upright, with the matching scale."""
    import nbformat
    import numpy as np
    from PIL import Image

    nb = nbformat.read(NB03, as_version=4)
    cell = next(c.source for c in nb.cells if "def diag_image" in c.source)
    head = cell.split("fill_stats, box_diffs", 1)[0]  # settings and functions only
    ns = {"DATA_SOURCE": "fixture", "Image": Image, "np": np, "label_path_for": None, "rasterize_polygon": None}
    exec(compile(head, "nb03-diag", "exec"), ns)  # noqa: S102 - repo code
    big = offline_env / "big.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways: upright it is 1500 wide, 3000 high
    Image.new("RGB", (3000, 1500), (10, 20, 30)).save(big, exif=exif.tobytes())
    img, w, h, s = ns["diag_image"](big)
    assert (w, h) == (1500, 3000) and img.shape == (1024, 512, 3) and abs(s - 1024 / 3000) < 1e-9
    small = offline_env / "small.png"
    Image.new("RGB", (200, 100)).save(small)
    img, w, h, s = ns["diag_image"](small)
    assert (w, h, s) == (200, 100, 1.0) and img.shape == (100, 200, 3)
