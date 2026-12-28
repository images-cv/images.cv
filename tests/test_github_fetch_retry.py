"""The helper bootstrap cell retries a busy GitHub before giving up (02, 03, 05, 07)."""

import hashlib
import io
import json
import urllib.error
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["02_train_yolo_object_detection.ipynb", "03_train_yolo_instance_segmentation.ipynb",
             "05_find_bad_images_and_dataset_leakage.ipynb", "07_convert_coco_to_yolo.ipynb"]
PAYLOAD = b"print('helper')\n"
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def load_fetch(name, tmp_path, monkeypatch):
    nb = json.loads((REPO_ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "def fetch_repo_file" in "".join(c["source"]))
    code = cell[: cell.index("_helper_file = fetch_repo_file")]
    monkeypatch.delenv("IMAGESCV_NB_REPO_ROOT", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)  # no checkout above this folder holds the test path
    namespace = {}
    # The imports live in an earlier cell of each notebook
    code = "import hashlib, importlib.util, os, sys, urllib.request\nfrom pathlib import Path\n" + code
    exec(compile(code, name, "exec"), namespace)
    namespace["REPO_CACHE"] = tmp_path / "cache"
    return namespace


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(code):
    return urllib.error.HTTPError("https://raw.githubusercontent.com/x", code, "busy", {}, None)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda seconds: None)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_busy_github_is_retried_then_succeeds(name, tmp_path, monkeypatch):
    ns = load_fetch(name, tmp_path, monkeypatch)
    answers = [http_error(503), urllib.error.URLError("timed out"), FakeResponse(PAYLOAD)]
    calls = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(ns["urllib"].request, "urlopen", fake_urlopen)
    path = ns["fetch_repo_file"]("notebooks/_test/retry_probe.py", PAYLOAD_SHA)
    assert Path(path).read_bytes() == PAYLOAD
    assert len(calls) == 3


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_missing_file_is_not_retried(name, tmp_path, monkeypatch):
    ns = load_fetch(name, tmp_path, monkeypatch)
    calls = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        raise http_error(404)

    monkeypatch.setattr(ns["urllib"].request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="run this cell again"):
        ns["fetch_repo_file"]("notebooks/_test/retry_probe.py", PAYLOAD_SHA)
    assert len(calls) == 1


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_github_still_busy_gives_a_plain_message(name, tmp_path, monkeypatch):
    ns = load_fetch(name, tmp_path, monkeypatch)
    calls = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        raise http_error(503)

    monkeypatch.setattr(ns["urllib"].request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="GitHub may be busy"):
        ns["fetch_repo_file"]("notebooks/_test/retry_probe.py", PAYLOAD_SHA)
    assert len(calls) == 4
