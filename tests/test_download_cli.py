"""examples/download_dataset.py: option-keyed verified cache, API key handling and redaction.

Offline: ``requests.get`` and ``requests.post`` (or the script's ``_post``) are
replaced by fakes, and the key is a synthetic sentinel. Covers:

* an older ``<output>/<dataset>.zip`` with other options is never reused;
* a valid ZIP with the wrong bytes in the cache is replaced by the pinned
  example (and a wrong download is never kept or called a success);
* every option set has its own cache folder; puffin with another size or split
  needs a key and makes no request without one;
* a replaced archive is not trusted, and an extraction from another ZIP is redone;
* --force, bounded retries, verified reuse without any request, and folders
  the script did not create (or symbolic links) are refused, never changed;
* the key goes only to https://api.images.cv, redirects are not followed, the
  ZIP download never carries the key, and error text never shows the key,
  a key-like token or a signed link.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("requests")

REPO_ROOT = Path(__file__).resolve().parents[1]
GOOG_SIG = "X-Goog-" + "Signature"  # split so the secret scan does not flag test data
SENTINEL = "icv_SENTINEL_" + "q" * 28  # synthetic, never a real key
UNKNOWN_MESSAGE = ("No images were found for 'puffin-image-classification-dataset'. Use the Copy for Colab "
                   "button on the dataset page to get the exact key, e.g. puffin.")


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def package(label="puffin", size="size_128", color="color", split=(70, 15, 15), marker=b"a") -> bytes:
    meta = {"labels": [label], "image_size": size, "image_color_mode": color, "amount_of_images": 1,
            "split_ratio": dict(zip(("train", "val", "test"), split)), "split": {"train": 1, "val": 0, "test": 0}}
    return make_zip({"images.cv_x/meta.json": json.dumps(meta).encode(),
                     f"images.cv_x/data/train/{label}/a.jpg": b"\xff\xd8" + marker * 400})


PUFFIN = package()
PUFFIN_OTHER = package(marker=b"b")  # right options, other bytes
WRONG = package(label="cockatoo", size="size_64", color="gray", split=(80, 10, 10))


@pytest.fixture
def cli(monkeypatch):
    spec = importlib.util.spec_from_file_location("download_dataset", REPO_ROOT / "examples" / "download_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    entry = module.DEMO_DATASETS["puffin"]["packages"][0]
    monkeypatch.setitem(entry, "sha256", hashlib.sha256(PUFFIN).hexdigest())  # the pinned example = PUFFIN
    return module


class Response:
    def __init__(self, body: bytes = b"", status=200, content_type="application/zip", data=None):
        if data is not None:
            body, content_type = json.dumps(data).encode(), "application/json"
        self.body = self.content = body
        self.status_code = status
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.text = body.decode("latin-1")

    def iter_content(self, chunk_size):
        yield self.body

    def json(self):
        return json.loads(self.body)


class Net:
    """Fake requests.get/post. ``zips`` is the queue of ZIP bodies served by GET; POSTs answer per path."""

    def __init__(self, cli, monkeypatch, zips=(), count=123, preview=None):
        self.gets, self.posts, self.zips, self.count = [], [], list(zips), count
        self.preview = preview  # a Response for /get_items_image_category instead of the count
        monkeypatch.setattr(cli.requests, "get", self.get)
        monkeypatch.setattr(cli.requests, "post", self.post)

    def get(self, url, **kwargs):
        self.gets.append({"url": url, "headers": dict(kwargs.get("headers") or {})})
        body = self.zips.pop(0) if len(self.zips) > 1 else self.zips[0]
        return body if isinstance(body, Response) else Response(body)

    def post(self, url, json=None, headers=None, **kwargs):
        self.posts.append({"url": url, "headers": dict(headers or {}), "kwargs": kwargs, "body": json})
        path = "/" + url.split("/", 3)[3]
        if path == "/get_items_image_category" and self.preview is not None:
            return self.preview
        if path == "/get_items_image_category":
            return Response(data={"isError": False, "data": {"sumCounter": self.count, "categories": []}})
        if path == "/download_images":
            return Response(data={"isError": False, "data": {"link_id": "job-1"}})
        if path == "/get_link":
            return Response(data={"isError": False, "data": {
                "public_url": f"https://storage.example/pkg.zip?{GOOG_SIG}=abc123&X-Goog-Credential=x"}})
        raise AssertionError(f"unexpected POST {url}")


def run(cli, monkeypatch, capsys, *args):
    monkeypatch.setattr("sys.argv", ["download_dataset.py", *args])
    code = cli.main()
    out = capsys.readouterr()
    return code, out.out, out.err


def cache_dirs(out: Path) -> list[Path]:
    return sorted(p for p in out.iterdir() if p.is_dir()) if out.is_dir() else []


def files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------
# P1: stale or wrong cache
# ---------------------------------------------------------------------------


def test_an_older_zip_with_other_options_is_never_reused(cli, monkeypatch, capsys, tmp_path):
    """The reproduction: <output>/puffin.zip holds another dataset and options. It is ignored."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "puffin.zip").write_bytes(WRONG)
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--size", "size_128", "--output", str(out))
    assert code == 0, err
    assert (out / "puffin.zip").read_bytes() == WRONG  # not read, not changed
    [cache] = cache_dirs(out)
    assert (cache / "package.zip").read_bytes() == PUFFIN
    assert "images.cv_x/data/train/puffin/a.jpg" in files(cache / "package")
    assert not any("cockatoo" in f for f in files(cache))
    assert [g["url"] for g in net.gets] == ["https://images.cv/samples/notebooks/puffin-size_128-color-70-15-15.zip"]
    assert net.posts == []  # an example needs no API request


def test_a_valid_zip_with_the_wrong_hash_in_the_cache_is_replaced(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    [cache] = cache_dirs(out)
    (cache / "package.zip").write_bytes(WRONG)  # structurally valid, wrong dataset and options
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 0, err
    assert "not the pinned example package" in stdout
    assert (cache / "package.zip").read_bytes() == PUFFIN and len(net.gets) == 1
    assert not any("cockatoo" in f for f in files(cache / "package"))


def test_a_wrong_example_download_is_never_kept_or_called_a_success(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    net = Net(cli, monkeypatch, zips=[WRONG])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 1 and "SHA-256" in err and "Nothing was saved" in err
    assert len(net.gets) == cli.DOWNLOAD_ATTEMPTS  # bounded retries
    [cache] = cache_dirs(out)
    assert not (cache / "package.zip").exists() and not (cache / "package").exists()


@pytest.mark.parametrize("extra", [["--size", "size_64"], ["--split", "0.8,0.1,0.1"], ["--color", "gray"]])
def test_puffin_with_other_options_needs_a_key_and_sends_nothing(cli, monkeypatch, capsys, tmp_path, extra):
    out = tmp_path / "out"
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out), *extra)
    assert code == 1
    assert "'puffin' is an example dataset, but its free example package only comes as" in err
    assert "https://images.cv/dashboard/api-keys" in err and "IMAGESCV_API_KEY" in err
    assert net.gets == [] and net.posts == [] and not out.exists()


def test_every_option_set_has_its_own_verified_cache(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    net = Net(cli, monkeypatch, zips=[package(size="size_64")])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--size", "size_64", "--output", str(out))
    assert code == 0, err
    first, second = cache_dirs(out)
    assert first.name != second.name and all(p.name.startswith("puffin-") for p in (first, second))
    assert [p["url"].rsplit("/", 1)[1] for p in net.posts] == ["get_items_image_category", "download_images",
                                                               "get_link"]
    assert json.loads((second / "request.json").read_text())["options"]["output_size"] == "size_64"
    assert SENTINEL not in (second / "request.json").read_text() + (second / "download.json").read_text()


def test_a_verified_cache_is_reused_without_any_request(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    net = Net(cli, monkeypatch, zips=[WRONG])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 0 and "Reusing" in stdout and "extracted from this exact ZIP" in stdout
    assert net.gets == [] and net.posts == []


def test_a_replaced_archive_is_not_trusted_and_stale_extraction_is_redone(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    out = tmp_path / "out"
    first = package(label="golden_pheasant")
    Net(cli, monkeypatch, zips=[first])
    assert run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(out))[0] == 0
    [cache] = cache_dirs(out)
    # Someone drops another (valid, right options) ZIP in place; the old extraction is still there.
    (cache / "package.zip").write_bytes(package(label="golden_pheasant", marker=b"z"))
    (cache / "package" / "stale.txt").write_text("left over")
    fresh = package(label="golden_pheasant", marker=b"f")
    net = Net(cli, monkeypatch, zips=[fresh])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(out))
    assert code == 0, err
    assert "not the ZIP this script downloaded" in stdout
    assert (cache / "package.zip").read_bytes() == fresh
    assert "stale.txt" not in files(cache / "package")
    assert (cache / ".extract-complete").read_text().strip() == hashlib.sha256(fresh).hexdigest()
    assert len([p for p in net.posts if p["url"].endswith("/download_images")]) == 1


def test_an_extraction_from_another_zip_is_redone(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    [cache] = cache_dirs(out)
    (cache / ".extract-complete").write_text("0" * 64 + "\n")
    (cache / "package" / "stale.txt").write_text("from another ZIP")
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    assert "stale.txt" not in files(cache / "package") and net.gets == []


def test_force_downloads_again_and_only_touches_the_owned_cache(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "my_notes.txt").write_text("keep me")
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out), "--force")[0] == 0
    assert len(net.gets) == 1 and (out / "my_notes.txt").read_text() == "keep me"


def test_a_failed_attempt_is_retried_once(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    net = Net(cli, monkeypatch, zips=[Response(b"<html>busy</html>", content_type="text/html"), PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 0 and len(net.gets) == 2 and "trying again" in err


def test_a_folder_the_script_did_not_create_is_refused(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    options = {"api": cli.API_BASE_URL, "output_size": "size_128", "color_type": "color", "split_pct": [70, 15, 15],
               "augmentations": [], "augmentation_percent": 30, "request_type": "CALL_FROM_SEARCH"}
    taken = out / f"puffin-{cli.download_cache_key('puffin', options)}"
    taken.mkdir(parents=True)
    (taken / "package.zip").write_bytes(b"my own file")
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 1 and "was not created by this script" in err
    assert (taken / "package.zip").read_bytes() == b"my own file" and net.gets == []


def test_a_symbolic_link_in_the_cache_is_refused(cli, monkeypatch, capsys, tmp_path):
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[PUFFIN])
    assert run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))[0] == 0
    [cache] = cache_dirs(out)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "important.txt").write_text("not the script's")
    import shutil
    shutil.rmtree(cache / "package")
    (cache / ".extract-complete").unlink()
    try:
        os.symlink(outside, cache / "package", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating symbolic links is not permitted here")
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(out))
    assert code == 1 and "symbolic link" in err
    assert (outside / "important.txt").read_text() == "not the script's"


def test_a_downloaded_package_with_other_options_is_not_kept(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    out = tmp_path / "out"
    Net(cli, monkeypatch, zips=[package(label="golden_pheasant", size="size_256")])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(out))
    assert code == 1 and "does not match the requested options" in err and "Nothing was kept" in err
    [cache] = cache_dirs(out)
    assert not (cache / "package.zip").exists() and not (cache / "package").exists()


# ---------------------------------------------------------------------------
# P2: key onboarding without depending on anonymous metadata
# ---------------------------------------------------------------------------


def test_another_dataset_without_a_key_stops_before_any_request(cli, monkeypatch, capsys, tmp_path):
    net = Net(cli, monkeypatch, zips=[PUFFIN])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"))
    assert code == 1 and "'golden_pheasant' is not one of the example datasets" in err
    assert "--ask-api-key" in err and net.posts == [] and net.gets == []
    assert not (tmp_path / "o").exists()


def test_with_a_key_an_unknown_dataset_key_stops_before_any_download(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    net = Net(cli, monkeypatch, zips=[PUFFIN], count=0)
    out = tmp_path / "out"
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin-image-classification-dataset",
                            "--output", str(out))
    assert code == 1 and UNKNOWN_MESSAGE in err
    assert [p["url"] for p in net.posts] == ["https://api.images.cv/get_items_image_category"]
    assert net.posts[0]["headers"]["X-API-Key"] == SENTINEL and net.gets == [] and not out.exists()


def test_metadata_only_needs_no_key(cli, monkeypatch, capsys, tmp_path):
    net = Net(cli, monkeypatch, zips=[PUFFIN], count=0)
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "puffin-image-classification-dataset",
                            "--metadata-only")
    assert code == 1 and UNKNOWN_MESSAGE in err and "X-API-Key" not in net.posts[0]["headers"]
    net = Net(cli, monkeypatch, zips=[PUFFIN], count=123)
    assert run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--metadata-only")[0] == 0


def test_keyed_download_sends_the_key_only_to_the_api_and_never_on_the_zip(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    net = Net(cli, monkeypatch, zips=[package(label="golden_pheasant")])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"))
    assert code == 0, err
    for post in net.posts:
        assert post["url"].startswith("https://api.images.cv/")
        assert post["headers"]["X-API-Key"] == SENTINEL and post["kwargs"]["allow_redirects"] is False
        assert post["headers"]["User-Agent"].startswith("imagescv-notebooks/")
        assert not any(h in post["headers"] for h in ("Origin", "Referer"))
    [get] = net.gets
    assert get["url"].startswith("https://storage.example/") and "X-API-Key" not in get["headers"]
    assert set(get["headers"]) == {"User-Agent"}
    assert SENTINEL not in stdout + err and GOOG_SIG not in stdout + err and "job-1" not in stdout


# ---------------------------------------------------------------------------
# P2: credentials never in messages; key only to https://api.images.cv; no redirects
# ---------------------------------------------------------------------------


def test_server_errors_are_bounded_and_redacted(cli, monkeypatch):
    monkeypatch.setattr(cli, "API_KEY", SENTINEL)
    echo = {"isError": True, "message": f"bad request for key {SENTINEL} " + "x" * 2000,
            "headers": {"X-API-Key": SENTINEL}}
    monkeypatch.setattr(cli.requests, "post", lambda *a, **k: Response(data=echo, status=500))
    with pytest.raises(cli.DownloadError) as info:
        cli._post("/download_images", {})
    message = str(info.value)
    assert SENTINEL not in message and "headers" not in message and len(message) < 500


def test_a_blocked_html_answer_is_a_plain_message(cli, monkeypatch):
    page = f"<!DOCTYPE html><html><body>Blocked. Ray {SENTINEL}</body></html>".encode()
    monkeypatch.setattr(cli.requests, "post", lambda *a, **k: Response(page, status=403, content_type="text/html"))
    with pytest.raises(cli.DownloadError) as info:
        cli._post("/get_items_image_category", {})
    assert "automated-traffic protection" in str(info.value) and "<html" not in str(info.value)
    assert SENTINEL not in str(info.value)


def test_network_errors_never_show_the_key_or_a_signed_link(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "API_KEY", SENTINEL)

    def boom(*a, **k):
        raise cli.requests.exceptions.ConnectionError(
            f"Max retries exceeded with url: /pkg.zip?{GOOG_SIG}=deadbeef (key {SENTINEL})")

    monkeypatch.setattr(cli.requests, "post", boom)
    with pytest.raises(cli.DownloadError) as info:
        cli._post("/get_link", {}, retries=0)
    assert SENTINEL not in str(info.value) and "deadbeef" not in str(info.value)
    monkeypatch.setattr(cli.requests, "get", boom)
    with pytest.raises(cli.DownloadError) as info:
        cli.stream_download(f"https://storage.example/pkg.zip?{GOOG_SIG}=deadbeef", tmp_path / "p.zip",
                            attempts=1)
    assert SENTINEL not in str(info.value) and "deadbeef" not in str(info.value)


def test_redirects_are_not_followed_on_keyed_calls(cli, monkeypatch):
    monkeypatch.setattr(cli, "API_KEY", SENTINEL)
    seen = []

    def post(url, **kwargs):
        seen.append(kwargs)
        r = Response(b"", status=302, content_type="text/html")
        r.headers["Location"] = "https://elsewhere.example/steal"
        return r

    monkeypatch.setattr(cli.requests, "post", post)
    with pytest.raises(cli.DownloadError, match="redirect"):
        cli._post("/download_images", {})
    assert len(seen) == 1 and seen[0]["allow_redirects"] is False


def test_the_key_is_only_sent_to_https_api_images_cv(cli, monkeypatch):
    monkeypatch.setattr(cli, "API_KEY", SENTINEL)
    monkeypatch.setattr(cli, "API_BASE_URL", "http://api.images.cv")
    monkeypatch.setattr(cli.requests, "post", lambda *a, **k: pytest.fail("no request may be sent"))
    with pytest.raises(cli.DownloadError) as info:
        cli._post("/download_images", {})
    assert "only ever sent to https://api.images.cv" in str(info.value) and SENTINEL not in str(info.value)


def test_a_non_https_package_link_is_refused(cli, monkeypatch):
    monkeypatch.setattr(cli, "_post", lambda path, body: {"data": {"public_url": "file:///etc/passwd"}})
    with pytest.raises(cli.DownloadError, match="not https"):
        cli.wait_for_download_url("job-1", timeout_seconds=5)


def test_api_key_on_the_command_line_warns_and_is_never_printed(cli, monkeypatch, capsys, tmp_path):
    net = Net(cli, monkeypatch, zips=[package(label="golden_pheasant")])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"),
                            "--api-key", SENTINEL)
    assert code == 0 and "shell history" in err and "IMAGESCV_API_KEY" in err
    assert SENTINEL not in stdout + err and net.posts[0]["headers"]["X-API-Key"] == SENTINEL


def test_ask_api_key_reads_a_hidden_prompt(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: SENTINEL)
    net = Net(cli, monkeypatch, zips=[package(label="golden_pheasant")])
    code, stdout, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"),
                            "--ask-api-key")
    assert code == 0 and net.posts[0]["headers"]["X-API-Key"] == SENTINEL and SENTINEL not in stdout + err


@pytest.mark.parametrize("body", [b"PK\x03\x04 cut off", b"<html>error</html>", PUFFIN[:-30]])
def test_a_bad_package_is_never_saved(cli, monkeypatch, tmp_path, body):
    monkeypatch.setattr(cli.requests, "get", lambda *a, **k: Response(body))
    with pytest.raises(cli.DownloadError, match="not usable"):
        cli.stream_download("https://example.test/p.zip", tmp_path / "p.zip")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Odd dataset preview answers: clear messages, never a traceback, never before the key steps
# ---------------------------------------------------------------------------

HTML_PAGE = b"<!DOCTYPE html><html><body>Just a moment... " + SENTINEL.encode() + b"</body></html>"
ODD_PREVIEWS = [
    ("200 empty JSON body", Response(b"", content_type="application/json"), "returned an empty answer (HTTP 200)"),
    ("200 empty body", Response(b"", content_type="text/plain"), "returned an empty answer (HTTP 200)"),
    ("200 invalid JSON", Response(b"{not json " + SENTINEL.encode(), content_type="application/json"),
     "not valid JSON"),
    ("200 HTML page", Response(HTML_PAGE, content_type="text/html"), "web page or other non-JSON answer (HTTP 200)"),
    ("200 data is a list of items", Response(data={"isError": False, "data": [1, 2]}),
     "cannot read (the dataset preview is not a JSON object)"),
    ("200 count is not a number", Response(data={"isError": False, "data": {"sumCounter": "many"}}),
     "cannot read (the image count is not a number)"),
    ("403 HTML page", Response(HTML_PAGE, status=403, content_type="text/html"), "automated-traffic protection"),
    ("429 JSON", Response(data={"error": "Too many requests. Please slow down."}, status=429),
     "Too many requests. Please slow down."),
    ("503 JSON", Response(data={"error": "maintenance"}, status=503), "failed (HTTP 503): maintenance"),
    ("503 HTML page", Response(HTML_PAGE, status=503, content_type="text/html"),
     "web page or other non-JSON answer (HTTP 503)"),
]
EMPTY_PREVIEWS = [{"isError": False, "data": []}, {"isError": False, "data": {}}, {"isError": False},
                  {"isError": False, "data": {"sumCounter": 0}}, {"isError": False, "data": {"sumCounter": "0"}}]


def fix_status(response: Response, status: int) -> Response:
    response.status_code = status
    return response


@pytest.mark.parametrize("label, preview, expected", ODD_PREVIEWS, ids=[o[0] for o in ODD_PREVIEWS])
def test_cli_odd_preview_answers_with_a_key_are_clear_errors(cli, monkeypatch, capsys, tmp_path,
                                                             label, preview, expected):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    net = Net(cli, monkeypatch, preview=preview)
    code, out, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"))
    assert code == 1 and expected in err, err
    assert "Traceback" not in err and SENTINEL not in out + err and "<html" not in (out + err).lower()
    assert [p["url"] for p in net.posts] == ["https://api.images.cv/get_items_image_category"]
    assert net.gets == [] and not (tmp_path / "o").exists()


@pytest.mark.parametrize("label, preview, expected", ODD_PREVIEWS, ids=[o[0] for o in ODD_PREVIEWS])
def test_cli_odd_preview_answers_never_hide_the_key_steps(cli, monkeypatch, capsys, tmp_path,
                                                          label, preview, expected):
    net = Net(cli, monkeypatch, preview=preview)
    code, out, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--output", str(tmp_path / "o"))
    assert code == 1 and "needs a free images.cv API key" in err and "IMAGESCV_API_KEY" in err
    assert net.posts == [] and net.gets == []


@pytest.mark.parametrize("label, preview, expected", ODD_PREVIEWS, ids=[o[0] for o in ODD_PREVIEWS])
def test_cli_metadata_only_reports_odd_answers_clearly(cli, monkeypatch, capsys, label, preview, expected):
    Net(cli, monkeypatch, preview=preview)
    code, out, err = run(cli, monkeypatch, capsys, "--dataset", "golden_pheasant", "--metadata-only")
    assert code == 1 and expected in err and "Traceback" not in err and SENTINEL not in out + err


@pytest.mark.parametrize("data", EMPTY_PREVIEWS)
def test_cli_empty_previews_are_the_unknown_dataset_message(cli, monkeypatch, capsys, tmp_path, data):
    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL)
    net = Net(cli, monkeypatch, preview=Response(data=data))
    code, out, err = run(cli, monkeypatch, capsys, "--dataset", "puffin-image-classification-dataset",
                         "--output", str(tmp_path / "o"))
    assert code == 1 and UNKNOWN_MESSAGE in err and net.gets == []
    assert [p["url"].rsplit("/", 1)[1] for p in net.posts] == ["get_items_image_category"]


def test_cli_example_never_asks_the_catalog_even_when_it_would_fail(cli, monkeypatch, capsys, tmp_path):
    net = Net(cli, monkeypatch, zips=[package()],
              preview=Response(HTML_PAGE, status=403, content_type="text/html"))
    run(cli, monkeypatch, capsys, "--dataset", "puffin", "--output", str(tmp_path / "o"))
    assert net.posts == []
