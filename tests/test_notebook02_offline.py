"""Bounded offline CPU execution of notebook 02 (YOLO object detection).

Runs the notebook on the code-generated geometry fixture (16 drawn images, 4
negatives) with network access blocked, GPUs hidden, random initial weights
(no checkpoint download), 1 epoch at 64 px. This checks the pipeline wiring:
label parsing, split, data.yaml, overlays, training, validation, prediction,
checkpoint export and reload. It does not measure model quality.

Skips cleanly when Ultralytics is not installed.
"""
import csv
import io
import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("yaml")
pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_nb_testutil import NB02, load_fixture_module, offline_environment, run_notebook  # noqa: E402

FAST = {"PRETRAINED": False, "EPOCHS": 1, "IMGSZ": 64, "WORKERS": 0, "DEVICE": "cpu", "VAL_PCT": 25}


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    return offline_environment(tmp_path, monkeypatch)


def read_outputs(out_dir: Path) -> dict:
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for name in ("data.yaml", "data_manifest.csv", "predictions.csv", "validated_labels.zip",
                 metrics["model"]["checkpoint"]):
        assert (out_dir / name).is_file(), f"missing artifact {name}"
    return metrics


def test_notebook02_fixture_offline_cpu(offline_env):
    work = offline_env / "work"
    stdout, _ = run_notebook(NB02, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "ENGINEERING TEST FIXTURE" in stdout
    assert "Drew 18 of 18 labeled instances on 16 of 16 images" in stdout
    assert "Checkpoint reload OK" in stdout
    metrics = read_outputs(work / "outputs")
    assert metrics["task"] == "detect"
    assert metrics["data"]["class_names"] == ["rectangle", "ellipse", "triangle"]
    counts = metrics["data"]["counts"]
    assert sum(c["images"] for c in counts.values()) == 16
    assert sum(c["instances"] for c in counts.values()) == 18
    assert counts["train"]["negatives"] == 3 and counts["val"]["negatives"] == 1
    assert 0.0 <= metrics["val"]["box_map50"] <= 1.0 and 0.0 <= metrics["val"]["box_map50_95"] <= 1.0
    assert metrics["config"]["device"] == "cpu" and metrics["config"]["epochs"] == 1
    assert len(metrics["history"]) == 1
    assert len(list((work / "outputs" / "label_overlays").rglob("*.jpg"))) == 16
    assert "Near-copy audit (dHash" in stdout and "notebook 05" in stdout
    audit = metrics["data"]["near_copy_audit"]
    assert audit["max_distance_bits"] == 6 and isinstance(audit["pairs"], list)
    assert metrics["data"]["class_names_from"] == "data.yaml"

    # The manifest split and the label files written for training match the fixture exactly.
    manifest = list(csv.DictReader(io.StringIO((work / "outputs" / "data_manifest.csv").read_text(encoding="utf-8"))))
    assert len(manifest) == 16 and {r["split"] for r in manifest} == {"train", "val"}
    fixture_labels = work / "source" / "yolo_geometry_fixture" / "labels"
    with zipfile.ZipFile(work / "outputs" / "validated_labels.zip") as zf:
        assert "path: ." in zf.read("data.yaml").decode()
        for row in manifest:
            written = zf.read(f"labels/{row['split']}/{row['image_id']}.txt").decode()
            assert written == (fixture_labels / f"{row['image_id']}.txt").read_text(encoding="utf-8")
            assert len(written.splitlines()) == int(row["instances"])

    from ultralytics import YOLO
    model = YOLO(str(work / "outputs" / metrics["model"]["checkpoint"]))
    assert model.task == "detect" and list(model.names.values()) == ["rectangle", "ellipse", "triangle"]


def make_user_zip(path: Path, tmp: Path, broken: bool, with_yaml: bool = True) -> None:
    """The fixture in Ultralytics' split layout (images/train, labels/train, ...), optionally with
    one image without a label file and one label file holding polygon rows, or without data.yaml."""
    src = tmp / "fixture_src"
    load_fixture_module().build_fixture(src)
    ids = sorted(p.stem for p in (src / "images").glob("*.png"))
    val = {"geo_01", "geo_05", "geo_09", "geo_13"}
    with zipfile.ZipFile(path, "w") as zf:
        if with_yaml:
            zf.writestr("my_dataset/data.yaml", "names:\n  0: rectangle\n  1: ellipse\n  2: triangle\n")
        for image_id in ids:
            split = "val" if image_id in val else "train"
            zf.write(src / "images" / f"{image_id}.png", f"my_dataset/images/{split}/{image_id}.png")
            if broken and image_id == "geo_02":
                continue  # image without a label file
            label = src / ("yolo_segments" if broken and image_id == "geo_03" else "labels") / f"{image_id}.txt"
            zf.write(label, f"my_dataset/labels/{split}/{image_id}.txt")


def test_notebook02_user_zip_strict_stops_on_bad_labels(offline_env):
    import nbclient

    user_zip = offline_env / "broken.zip"
    make_user_zip(user_zip, offline_env, broken=True)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB02, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                         "WORK_DIR": str(offline_env / "work"), **FAST})
    message = str(err.value)
    assert "2 image(s) have a missing or invalid label file" in message
    assert "never counted as a negative" in message


def test_notebook02_user_zip_lenient_keeps_split_and_leaves_out_bad_images(offline_env):
    user_zip = offline_env / "broken.zip"
    make_user_zip(user_zip, offline_env, broken=True)
    work = offline_env / "work"
    stdout, _ = run_notebook(NB02, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                                 "STRICT_LABELS": False, "WORK_DIR": str(work), **FAST})
    assert "geo_02.png: missing" in stdout
    assert "looks like a polygon row" in stdout
    assert "Checkpoint reload OK" in stdout
    metrics = read_outputs(work / "outputs")
    assert metrics["data"]["split_method"].startswith("kept the train/val")
    assert sorted(Path(p).name for p in metrics["data"]["left_out"]) == ["geo_02.png", "geo_03.png"]
    assert metrics["data"]["counts"]["val"]["images"] == 4
    assert metrics["data"]["counts"]["train"]["images"] == 10


def test_notebook02_user_zip_without_data_yaml_needs_class_names(offline_env):
    """No data.yaml and no CLASS_NAMES: stop with a clear message instead of inventing class_0, class_1, ..."""
    import nbclient

    user_zip = offline_env / "no_yaml.zip"
    make_user_zip(user_zip, offline_env, broken=False, with_yaml=False)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB02, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                         "WORK_DIR": str(offline_env / "work"), **FAST})
    message = str(err.value)
    assert "CLASS_NAMES is not set" in message and "ids 0 to 2" in message
    assert "class_0" not in message


def test_notebook02_user_zip_without_data_yaml_uses_class_names(offline_env):
    user_zip = offline_env / "no_yaml.zip"
    make_user_zip(user_zip, offline_env, broken=False, with_yaml=False)
    work = offline_env / "work"
    stdout, _ = run_notebook(NB02, offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATH": str(user_zip),
                                                 "CLASS_NAMES": ["rectangle", "ellipse", "triangle"],
                                                 "WORK_DIR": str(work), **FAST})
    assert "class names from: CLASS_NAMES setting" in stdout and "Checkpoint reload OK" in stdout
    metrics = read_outputs(work / "outputs")
    assert metrics["data"]["class_names"] == ["rectangle", "ellipse", "triangle"]
    assert metrics["data"]["class_names_from"] == "CLASS_NAMES setting"


def test_notebook02_never_empties_a_folder_it_did_not_create(offline_env):
    """WORK_DIR/dataset already holds someone's files and has no ownership marker: stop, delete nothing."""
    import nbclient

    work = offline_env / "work"
    mine = work / "dataset" / "my_notes.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("not the notebook's", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB02, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "was not created by this notebook" in str(err.value)
    assert mine.read_text(encoding="utf-8") == "not the notebook's"
    assert sorted(p.name for p in mine.parent.iterdir()) == ["my_notes.txt"]


def test_notebook02_refuses_a_folder_owned_by_another_notebook(offline_env):
    """WORK_DIR/dataset was created and marked by notebook 03 (shared WORK_DIR): stop, delete nothing."""
    import nbclient

    work = offline_env / "work"
    folder = work / "dataset"
    folder.mkdir(parents=True)
    (folder / ".imagescv_nb_owned").write_text("nb03\n", encoding="utf-8")
    (folder / "nb03_result.txt").write_text("notebook 03's output", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as err:
        run_notebook(NB02, offline_env, {"DATA_SOURCE": "fixture", "WORK_DIR": str(work), **FAST})
    assert "this folder belongs to notebook 03" in str(err.value) and "choose another WORK_DIR" in str(err.value)
    assert (folder / "nb03_result.txt").read_text(encoding="utf-8") == "notebook 03's output"
    assert (folder / ".imagescv_nb_owned").read_text(encoding="utf-8") == "nb03\n"
