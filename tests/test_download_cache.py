"""ZIP download and cache validation (notebooks/_shared/imagescv_nb.py and the Cat sample cells).

A small HTTP server on 127.0.0.1 plays the role of the sample host, so these
tests use the real urllib download path without any outside network access:

* an HTTP 200 HTML page (error, sign-in or bot-check page) is never saved as a ZIP;
* a truncated, short (fewer bytes than Content-Length) or CRC-corrupted ZIP is
  rejected before it is promoted from its ``.part`` file;
* a cached file that is not a valid ZIP is removed (only that file) and
  downloaded again, with a bounded number of attempts;
* a valid cached ZIP is reused without any request;
* the Cat sample cells of notebooks 02, 03 and 07 (executed in-process with the
  sample URL pointed at the local server) recover from a poisoned cache and stop
  with clear guidance when the server keeps answering with HTML;
* notebook 05 checks its package ZIP with the shared validator instead of
  reading the whole file to look at two bytes.
"""
from __future__ import annotations

import http.server
import io
import re
import threading
import zipfile
from pathlib import Path

import pytest

import imagescv_nb as nb

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO_ROOT / "notebooks"
CAT_URL = "https://images.cv/samples/cat-boxes-masks-sample.zip"
HTML_PAGE = (b"<!DOCTYPE html><html><head><title>Just a moment...</title></head>"
             b"<body>Checking your browser</body></html>")


def make_zip_bytes(entries: dict[str, bytes], compression=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


GOOD_ZIP = make_zip_bytes({"pkg/a.txt": b"a" * 2000, "pkg/b.txt": b"b" * 3000})


class Server:
    """Serves a queue of responses per path: (status, content_type, body, declared_length)."""

    def __init__(self):
        self.routes: dict[str, list] = {}
        self.hits: dict[str, int] = {}
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server API
                server.hits[self.path] = server.hits.get(self.path, 0) + 1
                queue = server.routes.get(self.path)
                if not queue:
                    self.send_error(404)
                    return
                status, ctype, body, declared = queue[0] if len(queue) == 1 else queue.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body) if declared is None else declared))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"

    def serve(self, path: str, *responses):
        self.routes[path] = list(responses)
        self.hits[path] = 0

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    srv = Server()
    yield srv
    srv.close()


def ok_zip(body=GOOD_ZIP, declared=None):
    return (200, "application/zip", body, declared)


def html_200():
    return (200, "text/html; charset=UTF-8", HTML_PAGE, None)


def no_leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


# ---------------------------------------------------------------------------
# zip_archive_problem
# ---------------------------------------------------------------------------

def test_zip_archive_problem_accepts_a_good_archive(tmp_path):
    path = tmp_path / "ok.zip"
    path.write_bytes(GOOD_ZIP)
    assert nb.zip_archive_problem(path) is None


@pytest.mark.parametrize("body, fragment", [
    (b"", "empty"),
    (HTML_PAGE, "HTML"),
    (b"\n\n  <html><body>Access denied</body></html>", "HTML"),
    (b'{"error": "rate limited"}', "JSON"),
    (b"Forbidden", "ZIP signature"),
    (GOOD_ZIP[:-40], "incomplete or corrupted"),
    (GOOD_ZIP[: len(GOOD_ZIP) // 2], "incomplete or corrupted"),
])
def test_zip_archive_problem_rejects_non_zip_and_partial_files(tmp_path, body, fragment):
    path = tmp_path / "bad.zip"
    path.write_bytes(body)
    problem = nb.zip_archive_problem(path)
    assert problem is not None and fragment in problem, problem


def test_zip_archive_problem_detects_crc_corruption(tmp_path):
    data = bytearray(make_zip_bytes({"pkg/a.txt": b"abcdefgh" * 64}, compression=zipfile.ZIP_STORED))
    data[data.index(b"abcdefgh") + 3] ^= 0xFF  # damage the stored file data, leave the directory intact
    path = tmp_path / "crc.zip"
    path.write_bytes(bytes(data))
    assert zipfile.is_zipfile(path)  # the structure still looks fine ...
    problem = nb.zip_archive_problem(path)
    assert problem is not None and "CRC" in problem  # ... but the content is not
    assert nb.zip_archive_problem(path, check_crc=False) is None


def test_zip_archive_problem_missing_file(tmp_path):
    assert "does not exist" in nb.zip_archive_problem(tmp_path / "nope.zip")


# ---------------------------------------------------------------------------
# download_file / download_zip
# ---------------------------------------------------------------------------

def test_download_zip_rejects_an_html_200_page(server, tmp_path):
    server.serve("/sample.zip", html_200())
    dest = tmp_path / "dl" / "sample.zip"
    with pytest.raises(RuntimeError) as err:
        nb.download_zip(server.url("/sample.zip"), dest, attempts=1, label="sample.zip")
    message = str(err.value)
    assert "HTML" in message and "sample.zip" in message
    assert "run the cell again" in message  # retry guidance
    assert no_leftovers(dest.parent) == []  # neither the ZIP nor a .part file


def test_download_zip_rejects_a_truncated_archive(server, tmp_path):
    server.serve("/sample.zip", ok_zip(GOOD_ZIP[:-60]))
    dest = tmp_path / "sample.zip"
    with pytest.raises(RuntimeError, match="incomplete or corrupted"):
        nb.download_zip(server.url("/sample.zip"), dest, attempts=1, label="sample.zip")
    assert not dest.exists() and not dest.with_name("sample.zip.part").exists()


def test_download_file_rejects_a_body_shorter_than_content_length(server, tmp_path):
    server.serve("/sample.zip", ok_zip(GOOD_ZIP, declared=len(GOOD_ZIP) + 5000))
    dest = tmp_path / "sample.zip"
    with pytest.raises(RuntimeError, match="(?i)incomplete|interrupted"):
        nb.download_file(server.url("/sample.zip"), dest, label="sample.zip")
    assert no_leftovers(tmp_path) == []


def test_download_file_reports_http_errors_with_guidance(server, tmp_path):
    server.serve("/sample.zip", (403, "text/html", HTML_PAGE, None))
    with pytest.raises(RuntimeError) as err:
        nb.download_file(server.url("/sample.zip"), tmp_path / "sample.zip", label="sample.zip")
    assert "HTTP 403" in str(err.value) and "run the cell again" in str(err.value)
    assert no_leftovers(tmp_path) == []


def test_download_zip_accepts_a_good_archive(server, tmp_path):
    server.serve("/sample.zip", ok_zip())
    dest = nb.download_zip(server.url("/sample.zip"), tmp_path / "sample.zip", label="sample.zip")
    assert dest.read_bytes() == GOOD_ZIP
    assert no_leftovers(tmp_path) == ["sample.zip"]


def test_download_zip_checks_sha256_when_given(server, tmp_path):
    server.serve("/sample.zip", ok_zip())
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        nb.download_zip(server.url("/sample.zip"), tmp_path / "sample.zip", "0" * 64, attempts=1)
    assert no_leftovers(tmp_path) == []


def test_download_zip_retries_a_bounded_number_of_times(server, tmp_path, monkeypatch):
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    server.serve("/flaky.zip", html_200(), ok_zip())
    dest = nb.download_zip(server.url("/flaky.zip"), tmp_path / "flaky.zip", attempts=2, label="flaky.zip")
    assert nb.zip_archive_problem(dest) is None and server.hits["/flaky.zip"] == 2

    server.serve("/always_html.zip", html_200())
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        nb.download_zip(server.url("/always_html.zip"), tmp_path / "x.zip", attempts=3, label="x.zip")
    assert server.hits["/always_html.zip"] == 3  # bounded: exactly `attempts` requests, no more
    with pytest.raises(ValueError):
        nb.download_zip(server.url("/always_html.zip"), tmp_path / "x.zip", attempts=0)


# ---------------------------------------------------------------------------
# cached_zip
# ---------------------------------------------------------------------------

def test_cached_zip_reuses_a_valid_cache_without_a_request(server, tmp_path):
    server.serve("/sample.zip", ok_zip())
    dest = tmp_path / "sample.zip"
    dest.write_bytes(GOOD_ZIP)
    path, how = nb.cached_zip(server.url("/sample.zip"), dest, label="sample.zip")
    assert (path, how) == (dest, "reused") and server.hits["/sample.zip"] == 0


@pytest.mark.parametrize("poison", [HTML_PAGE, GOOD_ZIP[:-60], b""])
def test_cached_zip_replaces_only_the_invalid_cache_file(server, tmp_path, poison, capsys):
    server.serve("/sample.zip", ok_zip())
    dest = tmp_path / "sample.zip"
    dest.write_bytes(poison)
    neighbor = tmp_path / "my_notes.txt"
    neighbor.write_text("keep me", encoding="utf-8")
    path, how = nb.cached_zip(server.url("/sample.zip"), dest, label="sample.zip")
    assert how == "replaced" and path.read_bytes() == GOOD_ZIP
    assert "not a usable ZIP" in capsys.readouterr().out
    assert neighbor.read_text(encoding="utf-8") == "keep me"
    assert no_leftovers(tmp_path) == ["my_notes.txt", "sample.zip"]


def test_cached_zip_gives_up_after_bounded_attempts_and_leaves_no_file(server, tmp_path, monkeypatch):
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    server.serve("/sample.zip", html_200())
    dest = tmp_path / "sample.zip"
    dest.write_bytes(HTML_PAGE)
    with pytest.raises(RuntimeError) as err:
        nb.cached_zip(server.url("/sample.zip"), dest, label="sample.zip", attempts=2,
                      help_hint="Or download it in a browser from https://images.cv/annotated-datasets/cat.")
    assert "after 2 attempts" in str(err.value) and "annotated-datasets/cat" in str(err.value)
    assert server.hits["/sample.zip"] == 2
    assert no_leftovers(tmp_path) == []


def test_cached_zip_refuses_to_replace_something_that_is_not_a_file(server, tmp_path):
    server.serve("/sample.zip", ok_zip())
    dest = tmp_path / "sample.zip"
    (dest / "inside").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="not a regular file"):
        nb.cached_zip(server.url("/sample.zip"), dest, label="sample.zip")
    assert (dest / "inside").is_dir() and server.hits["/sample.zip"] == 0


# ---------------------------------------------------------------------------
# The Cat sample cells of notebooks 02, 03 and 07, executed in-process
# ---------------------------------------------------------------------------

def cat_sample_zip() -> bytes:
    """A tiny stand-in for the Cat sample with the same top-level layout."""
    from PIL import Image

    img = io.BytesIO()
    Image.new("RGB", (40, 30), (120, 90, 60)).save(img, format="JPEG")
    coco = ('{"images": [{"id": 1, "file_name": "cat_1.jpg", "width": 40, "height": 30}], '
            '"annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 20, 15], '
            '"area": 300, "iscrowd": 0}], "categories": [{"id": 1, "name": "cat"}]}')
    return make_zip_bytes({
        "cat_sample/meta.json": b'{"dataset": "cat", "images": 1, "instances": 1, "classes": ["cat"]}',
        "cat_sample/data.yaml": b"names:\n  0: cat\n",
        "cat_sample/images/cat_1.jpg": img.getvalue(),
        "cat_sample/labels/cat_1.txt": b"0 0.375000 0.416667 0.500000 0.500000\n",
        "cat_sample/coco/instances.json": coco.encode(),
    })


def notebook_cells(name: str) -> dict[str, str]:
    import nbformat

    book = nbformat.read(NOTEBOOKS / name, as_version=4)
    return {c.get("id"): c.source for c in book.cells if c.cell_type == "code"}


def run_cells(sources: list[str], namespace: dict) -> dict:
    for src in sources:
        exec(compile(src, "notebook-cell", "exec"), namespace)  # noqa: S102 - trusted repo code
    return namespace


def yolo_namespace(tmp_path: Path, notebook_id: str) -> dict:
    import importlib.util
    import json
    import shutil

    return {"__name__": "nbcell", "Path": Path, "json": json, "zipfile": zipfile, "shutil": shutil,
            "importlib": importlib, "nbh": nb, "NOTEBOOK_ID": notebook_id,
            "DATA_SOURCE": "imagescv_cat_sample", "USER_ZIP_PATH": "", "WORK_DIR": str(tmp_path / "work")}


CAT_CELLS = {
    "02_train_yolo_object_detection.ipynb": ("nb02", ["nb02-07b", "nb02-11"]),
    "03_train_yolo_instance_segmentation.ipynb": ("nb03", ["nb03-07b", "nb03-11"]),
}


@pytest.mark.parametrize("notebook", sorted(CAT_CELLS))
def test_yolo_notebook_cat_cell_replaces_a_poisoned_cache(notebook, server, tmp_path, capsys):
    pytest.importorskip("nbformat")
    notebook_id, cell_ids = CAT_CELLS[notebook]
    cells = notebook_cells(notebook)
    assert CAT_URL in cells[cell_ids[1]]
    server.serve("/cat.zip", ok_zip(cat_sample_zip()))
    cached = tmp_path / "work" / "downloads" / "cat-boxes-masks-sample.zip"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(HTML_PAGE)  # an earlier run saved an error page under the ZIP's name
    ns = run_cells([cells[cell_ids[0]], cells[cell_ids[1]].replace(CAT_URL, server.url("/cat.zip"))],
                   yolo_namespace(tmp_path, notebook_id))
    out = capsys.readouterr().out
    assert "not a usable ZIP" in out
    assert "not the exact file the notebook was tested with" in out  # version-change warning is kept
    assert nb.zip_archive_problem(cached) is None and server.hits["/cat.zip"] == 1
    assert (ns["source_root"] / "cat_sample" / "labels" / "cat_1.txt").is_file()

    # A second run reuses the now-valid cache without a request.
    run_cells([cells[cell_ids[1]].replace(CAT_URL, server.url("/cat.zip"))], ns)
    assert "Reusing" in capsys.readouterr().out and server.hits["/cat.zip"] == 1


@pytest.mark.parametrize("notebook", sorted(CAT_CELLS))
def test_yolo_notebook_cat_cell_stops_with_guidance_on_html(notebook, server, tmp_path, monkeypatch):
    pytest.importorskip("nbformat")
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    notebook_id, cell_ids = CAT_CELLS[notebook]
    cells = notebook_cells(notebook)
    server.serve("/cat.zip", html_200())
    with pytest.raises(RuntimeError) as err:
        run_cells([cells[cell_ids[0]], cells[cell_ids[1]].replace(CAT_URL, server.url("/cat.zip"))],
                  yolo_namespace(tmp_path, notebook_id))
    message = str(err.value)
    assert "HTML" in message and "annotated-datasets/cat" in message
    assert 1 < server.hits["/cat.zip"] <= 3  # retried, but a bounded number of times
    assert no_leftovers(tmp_path / "work" / "downloads") == []  # nothing poisoned is left behind


def test_notebook07_cat_cell_replaces_a_poisoned_cache(server, tmp_path, capsys):
    pytest.importorskip("nbformat")
    import json
    import shutil
    from pathlib import PurePosixPath

    cells = notebook_cells("07_convert_coco_to_yolo.ipynb")
    ownership = next(src for src in cells.values() if "def reset_owned_dir" in src)
    cat_cell = next(src for src in cells.values() if src.startswith("CAT_SAMPLE_URL"))
    server.serve("/cat.zip", ok_zip(cat_sample_zip()))
    cached = tmp_path / "work" / "downloads" / "cat-boxes-masks-sample.zip"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(cat_sample_zip()[:-50])  # an interrupted earlier download
    ns = {"__name__": "nbcell", "Path": Path, "PurePosixPath": PurePosixPath, "json": json, "shutil": shutil,
          "zipfile": zipfile, "nbh": nb, "NOTEBOOK_ID": "nb07", "DATA_SOURCE": "imagescv_cat_sample",
          "WORK_DIR": str(tmp_path / "work")}
    run_cells([ownership, cat_cell.replace(CAT_URL, server.url("/cat.zip"))], ns)
    out = capsys.readouterr().out
    assert "not a usable ZIP" in out and "differs from the tested version" in out
    assert nb.zip_archive_problem(cached) is None and server.hits["/cat.zip"] == 1
    assert ns["sources"][0]["coco_json"].is_file()


def test_notebook05_validates_package_zips_without_reading_them_whole():
    pytest.importorskip("nbformat")
    cells = notebook_cells("05_find_bad_images_and_dataset_leakage.ipynb")
    fetch = next(src for src in cells.values() if "def fetch_imagescv_package" in src)
    assert not re.search(r"read_bytes\(\)\s*\[", fetch)
    # Examples go through cached_zip with a pinned SHA-256, other datasets through download_zip;
    # both live in nbh.get_dataset_zip, which validates every ZIP with zip_archive_problem.
    assert "nbh.get_dataset_zip(" in fetch
