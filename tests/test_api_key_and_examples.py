"""Example datasets (no key) and the free API key (notebooks/_shared/imagescv_nb.py).

Offline: every images.cv API call goes to a mocked ``urlopen``, example files
come from a small HTTP server on 127.0.0.1, and Colab Secrets is a fake
``google.colab.userdata`` module. Covers:

* an example slug with its example options maps to the fixed file under
  https://images.cv/samples/notebooks/ (overridable for tests) and downloads
  without any API call or key; other options or slugs are not examples;
* a SHA-256 mismatch of an example file is a clear error and nothing is kept;
* another slug without a key stops before any request with a friendly
  message that links to the API keys page and explains Colab Secrets;
* with a key every API request carries X-API-Key and the notebooks' own
  User-Agent, and no browser-like headers;
* 401, 403, 429 (daily limit and short-term), 404 and 503 answers become
  plain messages;
* the key is read from Colab Secrets (missing, access not granted, empty)
  or the environment, and never appears in a message;
* the starter's preset dataset and notebook 05's defaults are examples, and
  notebook 05 stops with the key message (no network) for another slug.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import types
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

import imagescv_nb as nb

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_KEY = "icv_test_" + "x" * 32
BROWSER_HEADERS = ("Origin", "Referer")


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


EXAMPLE_ZIP = make_zip({"images.cv_x/meta.json": b'{"labels": ["puffin"]}',
                        "images.cv_x/data/train/puffin/a.jpg": b"\xff\xd8" + b"a" * 500})


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, body: bytes, content_type="application/json", status=200):
        self._body, self.status = body, status
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}

    def read(self, *args):
        body, self._body = self._body, b""
        return body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(url, code, body: bytes, content_type="application/json", retry_after=None):
    headers = {"Content-Type": content_type}
    if retry_after:
        headers["Retry-After"] = retry_after
    import email.message
    msg = email.message.Message()
    for k, v in headers.items():
        msg[k] = v
    return urllib.error.HTTPError(url, code, "error", msg, io.BytesIO(body))


class FakeApi:
    """Records every request; answers by path from a dict of callables or (status, body)."""

    def __init__(self, routes: dict):
        self.routes = routes
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request, timeout=None):
        url = request.full_url if isinstance(request, urllib.request.Request) else request
        self.requests.append(request)
        path = "/" + url.split("/", 3)[3] if url.count("/") >= 3 else url
        answer = self.routes.get(path)
        if answer is None:
            raise AssertionError(f"unexpected request to {url}")
        if callable(answer):
            answer = answer(request)
        status, body = answer[0], answer[1]
        content_type = answer[2] if len(answer) > 2 else "application/json"
        if status >= 400:
            raise http_error(url, status, body, content_type, answer[3] if len(answer) > 3 else None)
        return FakeResponse(body, content_type, status)


def no_network(request, timeout=None):
    raise AssertionError(f"no request expected, got {getattr(request, 'full_url', request)}")


@pytest.fixture
def no_colab(monkeypatch):
    """Not in Colab and no key in the environment."""
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.delenv(nb.API_KEY_NAME, raising=False)
    monkeypatch.delenv(nb.DEMO_BASE_URL_ENV, raising=False)


def fake_colab(monkeypatch, get):
    """Install a fake google.colab.userdata whose get() runs ``get``."""
    class SecretNotFoundError(Exception):
        pass

    class NotebookAccessError(Exception):
        pass

    userdata = types.ModuleType("google.colab.userdata")
    userdata.SecretNotFoundError = SecretNotFoundError
    userdata.NotebookAccessError = NotebookAccessError
    userdata.get = lambda name: get(name, userdata)
    colab = types.ModuleType("google.colab")
    colab.userdata = userdata
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata)
    monkeypatch.delenv(nb.API_KEY_NAME, raising=False)
    return userdata


# ---------------------------------------------------------------------------
# The example list
# ---------------------------------------------------------------------------


def test_example_slugs_map_to_fixed_files_with_their_exact_options(no_colab):
    pkg = nb.demo_package("puffin", output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    assert pkg["url"] == "https://images.cv/samples/notebooks/puffin-size_128-color-70-15-15.zip"
    assert re.fullmatch(r"[0-9a-f]{64}", pkg["sha256"]) and pkg["images"] == 130
    assert "CC0" in pkg["license"] and pkg["page"].startswith("https://images.cv/dataset/")
    assert nb.demo_package(" cockatoo ", output_size="nochange", color_type="color",
                           split_pct=[70, 15, 15])["file"] == "cockatoo-nochange-color-70-15-15.zip"
    # Other options, other slugs and odd input are not examples.
    assert nb.demo_package("puffin", output_size="size_64", color_type="color", split_pct=(70, 15, 15)) is None
    assert nb.demo_package("puffin", output_size="size_128", color_type="gray", split_pct=(70, 15, 15)) is None
    assert nb.demo_package("puffin", output_size="size_128", color_type="color", split_pct=(80, 10, 10)) is None
    assert nb.demo_package("golden_pheasant", output_size="size_128", color_type="color",
                           split_pct=(70, 15, 15)) is None
    assert nb.demo_package(None, output_size="size_128", color_type="color", split_pct=(70, 15, 15)) is None


def test_example_base_url_can_be_pointed_elsewhere_for_tests(no_colab, monkeypatch):
    monkeypatch.setenv(nb.DEMO_BASE_URL_ENV, "http://127.0.0.1:8123/samples/notebooks/")
    pkg = nb.demo_package("puffin", output_size="nochange", color_type="color", split_pct=(70, 15, 15))
    assert pkg["url"] == "http://127.0.0.1:8123/samples/notebooks/puffin-nochange-color-70-15-15.zip"


def test_every_example_entry_is_complete():
    for slug, dataset in nb.DEMO_DATASETS.items():
        assert dataset["page"].startswith("https://images.cv/dataset/") and dataset["license"]
        for pkg in dataset["packages"]:
            assert pkg["file"].startswith(slug) and pkg["file"].endswith(".zip")
            assert re.fullmatch(r"[0-9a-f]{64}", pkg["sha256"])
            assert pkg["images"] > 0 and pkg["bytes"] > 0 and sum(pkg["split_pct"]) == 100


def test_the_user_agent_is_honest_and_versioned():
    assert nb.NOTEBOOK_USER_AGENT == f"imagescv-notebooks/{nb.__version__} (+https://github.com/images-cv/images.cv)"
    # The library's prefix ("imagescv/") makes the server require a key on every call.
    assert not nb.NOTEBOOK_USER_AGENT.startswith("imagescv/")
    assert "python" not in nb.NOTEBOOK_USER_AGENT.lower() and "Mozilla" not in nb.NOTEBOOK_USER_AGENT


# ---------------------------------------------------------------------------
# Example downloads: fixed file, SHA-256 pinned, no API call, no key
# ---------------------------------------------------------------------------


@pytest.fixture
def example_server(monkeypatch, no_colab):
    """Serve EXAMPLE_ZIP as the puffin size_128 example and pin its SHA-256."""
    import http.server
    import threading

    seen = []
    body = {"value": EXAMPLE_ZIP}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append({"path": self.path, "headers": dict(self.headers)})
            data = body["value"]
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv(nb.DEMO_BASE_URL_ENV, f"http://127.0.0.1:{httpd.server_address[1]}/samples/notebooks")
    entry = nb.DEMO_DATASETS["puffin"]["packages"][0]
    monkeypatch.setitem(entry, "sha256", hashlib.sha256(EXAMPLE_ZIP).hexdigest())
    monkeypatch.setattr(nb, "api_post", lambda *a, **k: pytest.fail("an example must not call the API"))
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    yield {"seen": seen, "body": body, "entry": entry}
    httpd.shutdown()
    httpd.server_close()


def test_example_downloads_from_its_fixed_file_without_key_or_api(example_server, tmp_path):
    dest = tmp_path / "package.zip"
    got = nb.get_dataset_zip("puffin", dest, output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    assert got["source"] == "example" and got["how"] == "downloaded"
    assert got["url"].endswith("/samples/notebooks/puffin-size_128-color-70-15-15.zip")
    assert dest.read_bytes() == EXAMPLE_ZIP
    request = example_server["seen"][0]
    assert request["path"] == "/samples/notebooks/puffin-size_128-color-70-15-15.zip"
    assert request["headers"]["User-Agent"] == nb.NOTEBOOK_USER_AGENT
    assert not any(h in request["headers"] for h in BROWSER_HEADERS + ("X-API-Key",))
    # A second run reuses the verified file without a request.
    again = nb.get_dataset_zip("puffin", dest, output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    assert again["how"] == "reused" and len(example_server["seen"]) == 1


def test_example_sha256_mismatch_is_a_clear_error_and_nothing_is_kept(example_server, tmp_path):
    example_server["body"]["value"] = make_zip({"images.cv_x/meta.json": b"{}"})  # a valid ZIP, wrong bytes
    dest = tmp_path / "package.zip"
    with pytest.raises(RuntimeError) as info:
        nb.get_dataset_zip("puffin", dest, output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    message = str(info.value)
    assert "SHA-256 mismatch" in message and "puffin example package" in message
    assert "Nothing was saved" in message
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_cached_example_with_other_bytes_is_replaced(example_server, tmp_path):
    dest = tmp_path / "package.zip"
    dest.write_bytes(make_zip({"other.txt": b"older package"}))
    got = nb.get_dataset_zip("puffin", dest, output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    assert got["how"] == "replaced" and dest.read_bytes() == EXAMPLE_ZIP


# ---------------------------------------------------------------------------
# Another dataset without a key: friendly stop before any request
# ---------------------------------------------------------------------------


def test_other_dataset_without_key_stops_with_link_and_colab_steps(no_colab, monkeypatch, tmp_path):
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        nb.get_dataset_zip("golden_pheasant", tmp_path / "p.zip", output_size="size_128", color_type="color",
                           split_pct=(70, 15, 15))
    message = str(info.value)
    assert "'golden_pheasant' is not one of the example datasets" in message
    assert nb.FREE_USE_SENTENCE in message
    assert "https://images.cv/dashboard/api-keys" in message
    assert "IMAGESCV_API_KEY" in message and "Secrets" in message and "Notebook access" in message
    assert "25 dataset downloads per day" in message
    assert not (tmp_path / "p.zip").exists()


def test_example_with_other_options_explains_the_free_options(no_colab):
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        nb.require_api_key("cockatoo")
    message = str(info.value)
    assert "'cockatoo' is an example dataset" in message
    assert "nochange, color, split 70/15/15" in message and "api-keys" in message


def test_require_api_key_message_for_each_colab_secret_state(monkeypatch):
    def missing(name, mod):
        raise mod.SecretNotFoundError(name)

    def denied(name, mod):
        raise mod.NotebookAccessError(name)

    fake_colab(monkeypatch, missing)
    assert nb.read_api_key() == (None, "colab_secret_missing")
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        nb.require_api_key("golden_pheasant")
    assert "Add new secret" in str(info.value)

    fake_colab(monkeypatch, denied)
    assert nb.read_api_key() == (None, "colab_access_not_granted")
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        nb.require_api_key("golden_pheasant")
    assert "was not given access" in str(info.value) and "Notebook access" in str(info.value)

    fake_colab(monkeypatch, lambda name, mod: "   ")
    assert nb.read_api_key() == (None, "colab_secret_empty")
    assert "is empty" in nb.api_key_help("golden_pheasant", "colab_secret_empty")

    fake_colab(monkeypatch, lambda name, mod: (_ for _ in ()).throw(TimeoutError("no answer")))
    assert nb.read_api_key() == (None, "colab_secret_error")
    assert "could not be read" in nb.api_key_help("golden_pheasant", "colab_secret_error")


def test_api_key_comes_from_colab_secrets_then_the_environment(monkeypatch):
    fake_colab(monkeypatch, lambda name, mod: f"  {FAKE_KEY}  ")
    assert nb.read_api_key() == (FAKE_KEY, "colab_secret")

    def missing(name, mod):
        raise mod.SecretNotFoundError(name)

    fake_colab(monkeypatch, missing)
    monkeypatch.setenv(nb.API_KEY_NAME, FAKE_KEY)
    assert nb.read_api_key() == (FAKE_KEY, "environment")
    assert nb.require_api_key("golden_pheasant") == FAKE_KEY


def test_outside_colab_the_environment_variable_is_used(no_colab, monkeypatch):
    assert nb.read_api_key() == (None, "not_set")
    assert "environment variable IMAGESCV_API_KEY" in nb.api_key_help("golden_pheasant", "not_set")
    monkeypatch.setenv(nb.API_KEY_NAME, FAKE_KEY)
    assert nb.read_api_key() == (FAKE_KEY, "environment")


# ---------------------------------------------------------------------------
# With a key: the library's route, honest headers
# ---------------------------------------------------------------------------


def test_keyed_download_sends_the_key_and_honest_headers_only(no_colab, monkeypatch, tmp_path):
    bodies = []

    def download_images(request):
        bodies.append(json.loads(request.data))
        return 200, json.dumps({"isError": False, "data": {"link_id": "job123"}}).encode()

    polls = iter([{"public_url": ""}, {"public_url": "https://storage.example/pkg.zip"}])
    api = FakeApi({"/download_images": download_images,
                   "/get_link": lambda r: (200, json.dumps({"isError": False, "data": next(polls)}).encode())})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    fetched = []
    monkeypatch.setattr(nb, "download_zip", lambda url, dest, **kw: (fetched.append(url), Path(dest).write_bytes(EXAMPLE_ZIP)))

    got = nb.get_dataset_zip("golden_pheasant", tmp_path / "p.zip", output_size="size_64", color_type="gray",
                             split_pct=(80, 10, 10), api_key=FAKE_KEY)
    assert got == {"source": "api", "how": "downloaded"} and FAKE_KEY not in json.dumps(got)
    assert fetched == ["https://storage.example/pkg.zip"]
    assert [r.full_url for r in api.requests] == ["https://api.images.cv/download_images",
                                                  "https://api.images.cv/get_link", "https://api.images.cv/get_link"]
    for request in api.requests:
        headers = {k.lower(): v for k, v in request.header_items()}
        assert headers["x-api-key"] == FAKE_KEY
        assert headers["user-agent"] == nb.NOTEBOOK_USER_AGENT
        assert not any(h.lower() in headers for h in BROWSER_HEADERS)
    body = bodies[0]
    assert body["categories"] == ["golden_pheasant"] and body["output_size"] == "size_64"
    assert body["color_type"] == "gray" and body["split_set"] == [0.8, 0.1, 0.1]
    assert body["request_type"] == "CALL_FROM_SEARCH" and re.fullmatch(r"[0-9a-f]{40}", body["link_id"])
    # A complete ZIP from an earlier run is reused without spending a download.
    api.requests.clear()
    assert nb.get_dataset_zip("golden_pheasant", tmp_path / "p.zip", output_size="size_64", color_type="gray",
                              split_pct=(80, 10, 10), api_key=FAKE_KEY)["how"] == "reused"
    assert api.requests == []


def test_anonymous_metadata_call_has_no_key_header(no_colab, monkeypatch):
    api = FakeApi({"/get_items_image_category": (200, b'{"isError": false, "data": {"sumCounter": 130}}')})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    assert nb.api_post("/get_items_image_category", {"category": "puffin"})["data"]["sumCounter"] == 130
    headers = {k.lower(): v for k, v in api.requests[0].header_items()}
    assert "x-api-key" not in headers and headers["user-agent"] == nb.NOTEBOOK_USER_AGENT


def test_request_package_url_refuses_to_run_without_a_key(no_colab, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    with pytest.raises(nb.ApiKeyRequiredError):
        nb.request_package_url("golden_pheasant", output_size="size_128", color_type="color",
                               split_pct=(70, 15, 15), api_key=None)


# ---------------------------------------------------------------------------
# Error answers -> plain messages
# ---------------------------------------------------------------------------

CLOUDFLARE_PAGE = b"<!DOCTYPE html>\n<html><head><title>Attention Required!</title></head></html>"


@pytest.mark.parametrize("status, body, ctype, retry, expected", [
    (401, b'{"error": "A valid API key is required. Create one at https://images.cv/dashboard/api-keys"}',
     "application/json", None, ["API key was not accepted", "mistyped, revoked or deleted",
                                "https://images.cv/dashboard/api-keys", "IMAGESCV_API_KEY"]),
    (403, CLOUDFLARE_PAGE, "text/html; charset=UTF-8", None,
     ["refused this request before it reached the API", "HTTP 403", "Wait a few minutes"]),
    (429, b'{"error": "Daily download limit reached (25 per user across all API keys). It resets at 00:00 UTC."}',
     "application/json", "3600", ["Daily download limit reached (25 per user", "00:00 UTC",
                                  "shared by all your API keys", "example datasets still work without a key"]),
    (429, b'{"error": "Too many download requests. Please try again in 120 seconds."}',
     "application/json", "120", ["limiting requests", "Too many download requests", "Wait about 120 seconds"]),
    (429, b'{"error": "You already have a download being prepared. Please wait for it to finish before '
          b'starting another."}', "application/json", "30", ["already have a download being prepared"]),
    (404, b"{\"error\": \"No dataset named 'golden_pheasnt' in the catalog. Use imagescv.search() to find the "
          b"exact name.\"}", "application/json", None, ["No dataset named 'golden_pheasnt'", "Copy for Colab"]),
    (503, b'{"error": "The packaging queue is at capacity right now. Please try again shortly."}',
     "application/json", "60", ["busy", "packaging queue is at capacity"]),
])
def test_http_errors_become_plain_messages(no_colab, monkeypatch, status, body, ctype, retry, expected):
    api = FakeApi({"/download_images": (status, body, ctype, retry)})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/download_images", {"categories": ["x"]}, api_key=FAKE_KEY)
    message = str(info.value)
    assert info.value.status == status
    for fragment in expected:
        assert fragment in message, (fragment, message)
    assert FAKE_KEY not in message and "imagescv.search()" not in message
    assert len(api.requests) == 1  # HTTP errors are not retried


def test_html_page_with_http_200_is_reported_as_blocked(no_colab, monkeypatch):
    api = FakeApi({"/get_link": (200, CLOUDFLARE_PAGE, "text/html")})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/get_link", {"link_id": "x"})
    assert "web page instead of JSON" in str(info.value)


def test_network_errors_are_retried_then_explained(no_colab, monkeypatch):
    calls = []

    def flaky(request, timeout=None):
        calls.append(1)
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/get_link", {"link_id": "x"}, retries=2)
    assert len(calls) == 3 and "Network error calling /get_link" in str(info.value)


# ---------------------------------------------------------------------------
# Notebook defaults
# ---------------------------------------------------------------------------


def notebook_code(name: str) -> list[str]:
    book = json.loads((REPO_ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in book["cells"] if c["cell_type"] == "code"]


def test_starter_preset_is_an_example_with_its_default_options(no_colab):
    config = next(src for src in notebook_code("images_cv_starter.ipynb") if "DATASET_SLUG = " in src)
    value = lambda name: re.search(rf'^{name} = ("[^"]*"|\d+)', config, flags=re.M).group(1).strip('"')
    train, val = int(value("SPLIT_TRAIN_PCT")), int(value("SPLIT_VAL_PCT"))
    assert value("DATASET_SLUG") == "puffin"
    assert nb.demo_package(value("DATASET_SLUG"), output_size=value("OUTPUT_SIZE"), color_type=value("COLOR_MODE"),
                           split_pct=(train, val, 100 - train - val)) is not None


def test_notebook05_defaults_are_examples(no_colab):
    config = next(src for src in notebook_code("05_find_bad_images_and_dataset_leakage.ipynb")
                  if "DATASET_SLUGS = " in src)
    slugs = json.loads(re.search(r"^DATASET_SLUGS = (\[[^\]]*\])", config, flags=re.M).group(1))
    size = re.search(r'^OUTPUT_SIZE = "([^"]+)"', config, flags=re.M).group(1)
    train = int(re.search(r"^SPLIT_TRAIN_PCT = (\d+)", config, flags=re.M).group(1))
    val = int(re.search(r"^SPLIT_VAL_PCT = (\d+)", config, flags=re.M).group(1))
    assert slugs == ["puffin", "cockatoo"]
    for slug in slugs:
        assert nb.demo_package(slug, output_size=size, color_type="color",
                               split_pct=(train, val, 100 - train - val)) is not None, slug


def test_no_notebook_sends_browser_like_headers():
    sources = {name: "\n".join(notebook_code(name)) for name in
               ("images_cv_starter.ipynb", "05_find_bad_images_and_dataset_leakage.ipynb")}
    sources["imagescv_nb.py"] = (REPO_ROOT / "notebooks" / "_shared" / "imagescv_nb.py").read_text(encoding="utf-8")
    sources["download_dataset.py"] = (REPO_ROOT / "examples" / "download_dataset.py").read_text(encoding="utf-8")
    for name, text in sources.items():
        assert "Mozilla/5.0" not in text, name
        assert not re.search(r"[\"'](Origin|Referer)[\"']\s*:", text), name


# ---------------------------------------------------------------------------
# Unknown dataset keys (for example the end of a page address)
# ---------------------------------------------------------------------------

UNKNOWN_MESSAGE = ("No images were found for 'puffin-image-classification-dataset'. Use the Copy for Colab "
                   "button on the dataset page to get the exact key, e.g. puffin.")


def test_unknown_dataset_key_stops_with_the_copy_for_colab_message(no_colab, monkeypatch):
    api = FakeApi({"/get_items_image_category": (200, b'{"isError": false, "data": {"sumCounter": 0}}')})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    with pytest.raises(nb.UnknownDatasetError) as info:
        nb.get_dataset_metadata("puffin-image-classification-dataset")
    assert str(info.value) == UNKNOWN_MESSAGE
    assert "x-api-key" not in {k.lower() for k, _ in api.requests[0].header_items()}  # no key needed


def test_known_dataset_key_returns_its_metadata(no_colab, monkeypatch):
    api = FakeApi({"/get_items_image_category": (200, b'{"isError": false, "data": {"sumCounter": 123}}')})
    monkeypatch.setattr(urllib.request, "urlopen", api)
    assert nb.get_dataset_metadata("golden_pheasant")["sumCounter"] == 123


def starter_cell(marker: str) -> str:
    cells = [src for src in notebook_code("images_cv_starter.ipynb") if marker in src]
    assert len(cells) == 1, marker
    return cells[0]


def run_starter_key_check(monkeypatch, slug: str, image_count: int) -> dict:
    """Run the end of the starter's section 2 (example / metadata / key decision) with a stubbed API."""
    source = starter_cell("DATASET_METADATA = None")
    source = source[source.index("DEMO_PACKAGE = demo_package("):]
    calls = []

    def fake_api_post(path, body, **kwargs):
        calls.append(path)
        return {"isError": False, "data": {"sumCounter": image_count}}

    monkeypatch.setattr(nb, "api_post", fake_api_post)
    namespace = {name: getattr(nb, name) for name in ("demo_package", "get_dataset_metadata", "require_api_key")}
    namespace.update(DATASET_SLUG=slug, OUTPUT_SIZE="size_128", COLOR_MODE="color", SPLIT_TRAIN_PCT=70,
                     SPLIT_VAL_PCT=15, SPLIT_TEST_PCT=15, calls=calls)
    exec(source, namespace)  # noqa: S102 - repository code
    return namespace


def test_starter_stops_on_an_unknown_key_before_asking_for_an_api_key(no_colab, monkeypatch):
    with pytest.raises(nb.UnknownDatasetError) as info:
        run_starter_key_check(monkeypatch, "puffin-image-classification-dataset", image_count=0)
    assert str(info.value) == UNKNOWN_MESSAGE


def test_starter_asks_for_the_key_for_a_real_dataset_and_not_for_the_example(no_colab, monkeypatch):
    with pytest.raises(nb.ApiKeyRequiredError):
        run_starter_key_check(monkeypatch, "golden_pheasant", image_count=123)
    ns = run_starter_key_check(monkeypatch, "puffin", image_count=130)
    assert ns["API_KEY"] is None and ns["DATASET_METADATA"] is None and ns["calls"] == []
    monkeypatch.setenv(nb.API_KEY_NAME, FAKE_KEY)
    ns = run_starter_key_check(monkeypatch, "golden_pheasant", image_count=123)
    assert ns["API_KEY"] == FAKE_KEY and ns["DATASET_METADATA"]["sumCounter"] == 123


def test_starter_decodes_every_image_and_downloads_through_the_validated_helper():
    text = "\n".join(notebook_code("images_cv_starter.ipynb"))
    assert "LOAD_TRUNCATED_IMAGES" not in text
    assert "img.load()" in starter_cell("def build_image_index")
    download = starter_cell("download_record = get_dataset_zip(")
    assert "requests" not in download and "open(" not in download  # no unvalidated writes


@pytest.mark.parametrize("name", ["02_train_yolo_object_detection.ipynb", "03_train_yolo_instance_segmentation.ipynb"])
def test_no_stray_path_output_after_the_checkpoint_export(name):
    cell = next(src for src in notebook_code(name) if 'output_dir / "data.yaml"' in src and "copy2" in src)
    last = [line for line in cell.splitlines() if line.strip()][-1]
    assert not last.startswith("shutil.copy2("), last


def test_demo_comment_is_identical_next_to_every_default_dataset():
    keyed = ("# Demo dataset: runs free without a key. For any other images.cv dataset, add your free API key\n"
             "# as IMAGESCV_API_KEY in Colab Secrets (get one at https://images.cv/dashboard/api-keys).\n")
    # 02, 03 and 07 only use the free Cat sample (no keyed download of their own): they point to the starter
    cat = ("# Demo dataset: the free Cat sample runs without a key. For other images.cv datasets, download them\n"
           "# with the starter notebook and your free API key (https://images.cv/dashboard/api-keys).\n")
    for name, (variable, comment) in {"images_cv_starter.ipynb": ("DATASET_SLUG", keyed),
                                      "02_train_yolo_object_detection.ipynb": ("DATA_SOURCE", cat),
                                      "03_train_yolo_instance_segmentation.ipynb": ("DATA_SOURCE", cat),
                                      "05_find_bad_images_and_dataset_leakage.ipynb": ("DATASET_SLUGS", keyed),
                                      "07_convert_coco_to_yolo.ipynb": ("DATA_SOURCE", cat)}.items():
        cell = next(src for src in notebook_code(name) if re.search(rf"^{variable} = ", src, flags=re.M))
        assert comment + f"{variable} = " in cell, name


# ---------------------------------------------------------------------------
# examples/download_dataset.py
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch):
    pytest.importorskip("requests")
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_dataset", REPO_ROOT / "examples" / "download_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv(nb.API_KEY_NAME, raising=False)
    return module


class CliResponse:
    status_code = 200

    def __init__(self, body, content_type="application/zip"):
        self.body, self.headers = body, {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.text = body.decode("latin-1")

    def iter_content(self, chunk_size):
        yield self.body


def cli_metadata(count):
    return lambda path, body, **k: {"data": {"sumCounter": count, "categories": [], "mainCategory": []}}


@pytest.mark.parametrize("extra", [["--metadata-only"], []])
def test_cli_stops_on_an_unknown_key(cli, monkeypatch, capsys, tmp_path, extra):
    monkeypatch.setattr(cli, "_post", cli_metadata(0))
    monkeypatch.setattr("sys.argv", ["x", "--dataset", "puffin-image-classification-dataset",
                                     "--output", str(tmp_path / "out"), *extra])
    assert cli.main() == 1
    assert UNKNOWN_MESSAGE in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("body", [b"PK\x03\x04 cut off", b"<html>error</html>", EXAMPLE_ZIP[:-30]])
def test_cli_never_saves_a_bad_package(cli, monkeypatch, tmp_path, body):
    monkeypatch.setattr(cli.requests, "get", lambda *a, **k: CliResponse(body))
    with pytest.raises(cli.DownloadError, match="not usable"):
        cli.stream_download("https://example.test/p.zip", tmp_path / "p.zip")
    assert list(tmp_path.iterdir()) == []


def test_cli_rejects_a_demo_package_with_the_wrong_sha256(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(cli.requests, "get", lambda *a, **k: CliResponse(EXAMPLE_ZIP))
    with pytest.raises(cli.DownloadError, match="SHA-256"):
        cli.stream_download("https://example.test/p.zip", tmp_path / "p.zip", expected_sha256="0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_cli_refuses_a_damaged_cached_package(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "_post", cli_metadata(130))
    out = tmp_path / "out"
    out.mkdir()
    (out / "puffin.zip").write_bytes(b"<html>error page saved earlier</html>")
    monkeypatch.setattr("sys.argv", ["x", "--dataset", "puffin", "--output", str(out)])
    assert cli.main() == 1
    assert "cannot be used" in capsys.readouterr().err


def test_cli_downloads_the_demo_without_a_key(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_post", cli_metadata(130))
    entry = cli.DEMO_DATASETS["puffin"]["packages"][0]
    monkeypatch.setitem(entry, "sha256", hashlib.sha256(EXAMPLE_ZIP).hexdigest())
    seen = []

    def fake_get(url, **kwargs):
        seen.append((url, kwargs.get("headers") or {}))
        return CliResponse(EXAMPLE_ZIP)

    monkeypatch.setattr(cli.requests, "get", fake_get)
    monkeypatch.setattr(cli, "submit_download_job", lambda *a, **k: pytest.fail("the demo must not use the API job"))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--dataset", "puffin", "--output", str(out)])
    assert cli.main() == 0
    assert seen[0][0] == "https://images.cv/samples/notebooks/puffin-size_128-color-70-15-15.zip"
    assert seen[0][1]["User-Agent"].startswith("imagescv-notebooks/") and "X-API-Key" not in seen[0][1]
    assert (out / "puffin.zip").read_bytes() == EXAMPLE_ZIP


def test_cli_needs_a_key_for_other_datasets_and_sends_it(cli, monkeypatch, capsys, tmp_path):
    real_post = cli._post
    monkeypatch.setattr("sys.argv", ["x", "--dataset", "golden_pheasant", "--output", str(tmp_path / "o")])
    monkeypatch.setattr(cli, "_post", cli_metadata(123))
    assert cli.main() == 1
    err = capsys.readouterr().err
    assert "https://images.cv/dashboard/api-keys" in err and "IMAGESCV_API_KEY" in err

    sent = []

    class Resp:
        status_code = 200
        headers = {"Content-Type": "application/json"}

        @staticmethod
        def json():
            return {"isError": False, "data": {"sumCounter": 123}}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append(headers)
        return Resp()

    monkeypatch.setattr(cli.requests, "post", fake_post)
    monkeypatch.setattr(cli, "API_KEY", FAKE_KEY)
    real_post("/get_items_image_category", {"category": "golden_pheasant", "start_after": 0})
    assert sent[0]["X-API-Key"] == FAKE_KEY and sent[0]["User-Agent"].startswith("imagescv-notebooks/")
    assert not any(h in sent[0] for h in BROWSER_HEADERS)
