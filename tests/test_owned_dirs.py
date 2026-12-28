"""The folder-ownership guard shared (as identical code) by notebooks 02, 03, 05 and 07.

Every folder a notebook may empty or delete must have been created by it and carry the
marker file; an existing non-empty folder without the marker must never be touched.
"""
import shutil
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["02_train_yolo_object_detection", "03_train_yolo_instance_segmentation",
             "05_find_bad_images_and_dataset_leakage", "07_convert_coco_to_yolo"]


def owned_dirs_source(name):
    nb = nbformat.read(REPO_ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    cells = [c.source for c in nb.cells if "owned-dirs" in c.metadata.get("tags", [])]
    assert len(cells) == 1, f"{name}: expected one cell tagged owned-dirs"
    return cells[0]


def test_all_four_notebooks_use_the_same_code():
    sources = {name: owned_dirs_source(name) for name in NOTEBOOKS}
    assert len(set(sources.values())) == 1, "the owned-dirs cells differ between notebooks"


@pytest.fixture
def guard():
    ns = {"Path": Path, "shutil": shutil, "NOTEBOOK_ID": "nbXX"}
    exec(compile(owned_dirs_source(NOTEBOOKS[0]), "owned-dirs", "exec"), ns)  # noqa: S102 - repo code
    return ns


def tree(folder):
    return sorted((p.relative_to(folder).as_posix(), p.read_bytes() if p.is_file() else None)
                  for p in folder.rglob("*"))


def test_existing_non_empty_unowned_folder_is_never_deleted(guard, tmp_path):
    folder = tmp_path / "dataset"
    (folder / "sub").mkdir(parents=True)
    (folder / "my_photo.jpg").write_bytes(b"precious")
    (folder / "sub" / "notes.txt").write_text("keep me")
    before = tree(folder)
    for fn in ("claim_dir", "reset_owned_dir"):
        with pytest.raises(RuntimeError, match="was not created by this notebook"):
            guard[fn](folder)
        assert tree(folder) == before  # untouched, and no marker was added
    assert not (folder / guard["OWNER_MARKER"]).exists()


def test_a_file_in_the_way_is_refused(guard, tmp_path):
    target = tmp_path / "cleaned_copy"
    target.write_text("a file, not a folder")
    with pytest.raises(RuntimeError):
        guard["reset_owned_dir"](target)
    assert target.read_text() == "a file, not a folder"


def test_new_and_empty_folders_are_claimed_and_owned_folders_are_reset(guard, tmp_path):
    new = guard["claim_dir"](tmp_path / "a" / "b")
    assert (new / guard["OWNER_MARKER"]).read_text(encoding="utf-8") == "nbXX\n"
    empty = tmp_path / "empty"
    empty.mkdir()
    guard["claim_dir"](empty)
    assert (empty / guard["OWNER_MARKER"]).is_file()
    (new / "old_output.txt").write_text("from an earlier run")
    (new / "deeper").mkdir()
    reset = guard["reset_owned_dir"](new)
    assert reset == new and sorted(p.name for p in new.iterdir()) == [guard["OWNER_MARKER"]]


NOTEBOOK_IDS = {"02_train_yolo_object_detection": "nb02", "03_train_yolo_instance_segmentation": "nb03",
                "05_find_bad_images_and_dataset_leakage": "nb05", "07_convert_coco_to_yolo": "nb07"}


def guard_for(name):
    ns = {"Path": Path, "shutil": shutil, "NOTEBOOK_ID": NOTEBOOK_IDS[name]}
    exec(compile(owned_dirs_source(name), "owned-dirs", "exec"), ns)  # noqa: S102 - repo code
    return ns


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_a_folder_owned_by_another_notebook_is_refused(name, tmp_path):
    """Two notebooks sharing one WORK_DIR: neither may reset the other's folder."""
    nb = nbformat.read(REPO_ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    assert f'NOTEBOOK_ID = "{NOTEBOOK_IDS[name]}"' in "\n".join(c.source for c in nb.cells)
    guard = guard_for(name)
    other = next(i for n, i in NOTEBOOK_IDS.items() if n != name)
    folder = tmp_path / "dataset"
    folder.mkdir()
    (folder / guard["OWNER_MARKER"]).write_text(f"{other}\n", encoding="utf-8")
    (folder / "other_notebook_output.txt").write_text("results of the other notebook")
    before = tree(folder)
    for fn in ("claim_dir", "reset_owned_dir"):
        with pytest.raises(RuntimeError, match=rf"this folder belongs to notebook {other[2:]}\b.*"
                                               r"choose another WORK_DIR"):
            guard[fn](folder)
        assert tree(folder) == before  # nothing deleted, marker not taken over
    # an empty folder marked by another notebook is refused as well
    empty = tmp_path / "empty_but_foreign"
    empty.mkdir()
    (empty / guard["OWNER_MARKER"]).write_text(f"{other}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="belongs to notebook"):
        guard["reset_owned_dir"](empty)
    assert (empty / guard["OWNER_MARKER"]).read_text(encoding="utf-8") == f"{other}\n"
    # the notebook's own folder is still reset as before
    mine = tmp_path / "mine"
    guard["claim_dir"](mine)
    (mine / "old.txt").write_text("old run")
    guard["reset_owned_dir"](mine)
    assert sorted(p.name for p in mine.iterdir()) == [guard["OWNER_MARKER"]]
    assert (mine / guard["OWNER_MARKER"]).read_text(encoding="utf-8") == f"{NOTEBOOK_IDS[name]}\n"


def test_a_marker_with_unexpected_content_is_refused(guard, tmp_path):
    folder = tmp_path / "odd"
    folder.mkdir()
    (folder / guard["OWNER_MARKER"]).write_text("", encoding="utf-8")
    (folder / "keep.txt").write_text("keep")
    with pytest.raises(RuntimeError, match="belongs to notebook"):
        guard["reset_owned_dir"](folder)
    assert (folder / "keep.txt").read_text() == "keep"
