"""The numbered notebooks fetch the shared helper from an immutable commit.

Simulates GitHub's raw file host with a mocked ``urlopen``: the pinned commit
serves the helper the notebooks were tested with, and ``main`` serves a later,
changed helper. The bootstrap cell of every numbered notebook (run in a
folder without a checkout, as in Colab) must still load its pinned helper,
which shows that an older notebook keeps working after a later helper change.
With ``HELPER_REF = "main"`` the same cell refuses the changed file.
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["02_train_yolo_object_detection.ipynb", "03_train_yolo_instance_segmentation.ipynb",
             "05_find_bad_images_and_dataset_leakage.ipynb", "07_convert_coco_to_yolo.ipynb"]
HELPER_PATH = "notebooks/_shared/imagescv_nb.py"


def bootstrap_cell(name: str) -> str:
    book = nbformat.read(REPO_ROOT / "notebooks" / name, as_version=4)
    return next(c.source for c in book.cells if c.cell_type == "code" and "HELPER_REF = " in c.source)


def pinned_ref(source: str) -> str:
    return re.search(r'^HELPER_REF = "([^"]+)"', source, flags=re.M).group(1)


def helper_at(ref: str) -> bytes:
    """The helper as committed at ``ref`` if this clone has that commit, else the working-tree copy
    (the validator guarantees both match HELPER_SHA256)."""
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{ref}:{HELPER_PATH}"],
                              capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return (REPO_ROOT / HELPER_PATH).read_bytes().replace(b"\r\n", b"\n")


def test_every_numbered_notebook_pins_the_same_full_commit_sha():
    refs = {name: pinned_ref(bootstrap_cell(name)) for name in NOTEBOOKS}
    assert all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in refs.values()), refs
    assert len(set(refs.values())) == 1, refs


class FakeRawGitHub:
    def __init__(self, files: dict[tuple[str, str], bytes]):
        self.files = files
        self.requested: list[str] = []

    def urlopen(self, url, timeout=None):
        url = getattr(url, "full_url", url)
        self.requested.append(url)
        match = re.fullmatch(r"https://raw\.githubusercontent\.com/images-cv/images\.cv/([^/]+)/(.+)", url)
        if not match or (match.group(1), match.group(2)) not in self.files:
            raise OSError(f"404 for {url}")
        return io.BytesIO(self.files[(match.group(1), match.group(2))])


def run_bootstrap(source: str, tmp_path: Path, monkeypatch, fake: FakeRawGitHub) -> dict:
    import importlib.util
    import os
    import urllib.request

    monkeypatch.delenv("IMAGESCV_NB_REPO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)  # no checkout here or in the parents searched by the cell
    monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)
    import hashlib

    # The imports the notebooks' earlier cells provide.
    ns = {"__name__": "bootstrap", "Path": Path, "os": os, "sys": sys, "importlib": importlib,
          "hashlib": hashlib, "urllib": urllib}
    exec(compile(source, "bootstrap-cell", "exec"), ns)  # noqa: S102 - trusted repo code
    return ns


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_pinned_notebook_still_loads_its_helper_after_a_later_helper_change(name, tmp_path, monkeypatch):
    source = bootstrap_cell(name)
    ref = pinned_ref(source)
    tested = helper_at(ref)
    later = tested.replace(b'__version__ = "', b'__version__ = "99.0.0-later-') + b"\n# a later change on main\n"
    fake = FakeRawGitHub({(ref, HELPER_PATH): tested, ("main", HELPER_PATH): later})
    monkeypatch.setitem(sys.modules, "imagescv_nb", sys.modules.get("imagescv_nb"))  # restored afterwards
    ns = run_bootstrap(source, tmp_path, monkeypatch, fake)
    assert "99.0.0" not in ns["nbh"].__version__  # the tested helper, not the later one
    assert fake.requested == [f"https://raw.githubusercontent.com/images-cv/images.cv/{ref}/{HELPER_PATH}"]

    # The same cell following the branch instead of the commit refuses the changed helper.
    branch_source = source.replace(f'HELPER_REF = "{ref}"', 'HELPER_REF = "main"')
    (tmp_path / "branch").mkdir()
    with pytest.raises(RuntimeError, match="does not match its pinned SHA-256"):
        run_bootstrap(branch_source, tmp_path / "branch", monkeypatch, fake)


# --- tools/validate_repo.py checks the pin ------------------------------------------

def load_validator():
    import importlib.util

    spec = importlib.util.spec_from_file_location("validate_repo_pin", REPO_ROOT / "tools" / "validate_repo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_notebook(ref: str, helper_sha: str):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell(
        f'HELPER_REF = "{ref}"\nHELPER_PATH = "{HELPER_PATH}"\nHELPER_SHA256 = "{helper_sha}"\n'))
    return nb


def validator_failures(ref: str, helper_sha: str, monkeypatch) -> list[str]:
    validator = load_validator()
    monkeypatch.setattr(validator, "is_tracked", lambda path: True)
    validator.check_pins({REPO_ROOT / "notebooks" / "pin_test.ipynb": fake_notebook(ref, helper_sha)})
    return validator.failures


def current_pin() -> tuple[str, str]:
    source = bootstrap_cell(NOTEBOOKS[0])
    return pinned_ref(source), re.search(r'^HELPER_SHA256 = "([0-9a-f]{64})"', source, flags=re.M).group(1)


@pytest.mark.parametrize("ref", ["main", "v1.0", "77be21f", "feature/notebook-library"])
def test_validator_rejects_a_helper_ref_that_is_not_a_full_commit_sha(ref, monkeypatch):
    _, helper_sha = current_pin()
    failures = validator_failures(ref, helper_sha, monkeypatch)
    assert any("full 40-character commit SHA" in f for f in failures), failures


def test_validator_accepts_the_current_pin(monkeypatch):
    ref, helper_sha = current_pin()
    validator = load_validator()
    if not validator.commit_available(ref):
        pytest.skip("pinned commit not in this clone (shallow checkout)")
    assert validator_failures(ref, helper_sha, monkeypatch) == []


def test_validator_rejects_a_commit_whose_helper_differs_from_the_pin(monkeypatch):
    ref, helper_sha = current_pin()
    validator = load_validator()
    # The parent of the last commit (up to the pin) that changed the helper has another version
    # of it. HELPER_REF~1 is not enough: the pinned commit or its parent may leave the helper alone.
    changed = subprocess.run(["git", "-C", str(REPO_ROOT), "log", "-1", "--format=%H", ref, "--",
                              "notebooks/_shared/imagescv_nb.py"], capture_output=True, text=True).stdout.strip()
    older = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", f"{changed}~1"],
                           capture_output=True, text=True).stdout.strip() if changed else ""
    if not older or not validator.commit_available(older):
        pytest.skip("parent of the commit that last changed the helper not in this clone (shallow checkout)")
    failures = validator_failures(older, helper_sha, monkeypatch)
    assert any("does not match its pinned SHA-256" in f for f in failures), failures
