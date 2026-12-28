"""Credential redaction, key destination and the key-first order (notebooks/_shared/imagescv_nb.py, starter).

Offline: API answers come from fakes or small HTTP servers on 127.0.0.1, and
the key is a synthetic sentinel. Covers:

* ``redact_secrets`` removes the exact key, X-API-Key values, Bearer and
  ``icv_`` tokens and signed link query strings, and bounds the length;
* API error text (``isError`` answers, HTTP errors, HTML pages, network
  errors) never contains the key or raw JSON/HTML;
* the key is only sent to https://api.images.cv, a redirect on an API call
  is not followed (the redirect target never sees a request), and the package
  ZIP download never carries the key; a non-https package link is refused;
* the starter: an example with its example options makes no API request at
  all and shows its pinned image count even if the live catalog would answer
  "unknown"; any other choice asks for the key first, even when the
  anonymous preview is blocked, and checks the dataset key only with the key.
"""
from __future__ import annotations

import http.server
import io
import json
import re
import sys
import threading
import types
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

import imagescv_nb as nb

REPO_ROOT = Path(__file__).resolve().parents[1]
GOOG_SIG = "X-Goog-" + "Signature"  # split so the secret scan does not flag test data
AMZ_SIG = "X-Amz-" + "Signature"
SENTINEL = "icv_SENTINEL_" + "k" * 28  # synthetic, never a real key


@pytest.fixture(autouse=True)
def no_colab(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.delenv(nb.API_KEY_NAME, raising=False)
    monkeypatch.delenv(nb.DEMO_BASE_URL_ENV, raising=False)
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)


class FakeResponse:
    def __init__(self, body: bytes, content_type="application/json", status=200):
        self._body, self.status = body, status
        self.headers = {"Content-Type": content_type}

    def read(self, *args):
        body, self._body = self._body, b""
        return body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def answer(body: bytes, content_type="application/json", status=200):
    def opener(request, timeout=None):
        if status >= 400:
            import email.message
            msg = email.message.Message()
            msg["Content-Type"] = content_type
            raise urllib.error.HTTPError(request.full_url, status, "error", msg, io.BytesIO(body))
        return FakeResponse(body, content_type, status)
    return opener


# ---------------------------------------------------------------------------
# redact_secrets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, gone", [
    (f"echo {SENTINEL} back", SENTINEL),
    ('{"X-API-Key": "abc-secret-123"}', "abc-secret-123"),
    ("{'x-api-key': 'abc-secret-123'}", "abc-secret-123"),
    ("X-API-Key: abc-secret-123", "abc-secret-123"),
    ("api_key=abc-secret-123&x=1", "abc-secret-123"),
    ("Authorization: Bearer eyJhbGciOi.payload.sig", "eyJhbGciOi"),
    ("sent bearer abcdefghijklmnop", "abcdefghijklmnop"),
    ("icv_abcdefghijkl in a log line", "icv_abcdefghijkl"),
    (f"https://storage.googleapis.com/b/p.zip?{GOOG_SIG}=f00d&X-Goog-Credential=c", "f00d"),
    (f"url: /b/p.zip?{AMZ_SIG}=f00d&X-Amz-Credential=c", "f00d"),
])
def test_redact_secrets_removes_credentials(text, gone):
    cleaned = nb.redact_secrets(text)
    assert gone not in cleaned and nb.REDACTED in cleaned


def test_redact_secrets_exact_value_limit_and_plain_text():
    assert nb.redact_secrets("value MYKEY-9876 here", ["MYKEY-9876"]) == "value [redacted] here"
    assert nb.redact_secrets("x" * 1000, limit=50) == "x" * 50 + " ..."
    plain = "No dataset named 'golden_pheasnt' in the catalog. Please try again in 120 seconds."
    assert nb.redact_secrets(plain) == plain
    assert nb.redact_secrets(None) == ""


# ---------------------------------------------------------------------------
# API error text never carries the key or raw bodies
# ---------------------------------------------------------------------------


def test_an_is_error_answer_echoing_the_key_is_redacted_and_bounded(monkeypatch):
    """The reproduction: an isError answer that contains the key used to be printed whole."""
    body = json.dumps({"isError": True, "message": "Bad request " + "y" * 1000,
                       "echo": {"X-API-Key": SENTINEL}}).encode()
    monkeypatch.setattr(nb, "_api_open", answer(body))
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/download_images", {}, api_key=SENTINEL)
    message = str(info.value)
    assert SENTINEL not in message and "echo" not in message and "{" not in message
    assert message.startswith("/download_images returned an error: Bad request") and len(message) < 420


def test_an_is_error_answer_with_the_key_in_its_message_is_redacted(monkeypatch):
    body = json.dumps({"isError": True, "message": f"key {SENTINEL} is not allowed here"}).encode()
    monkeypatch.setattr(nb, "_api_open", answer(body))
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/download_images", {}, api_key=SENTINEL)
    assert SENTINEL not in str(info.value) and "is not allowed here" in str(info.value)


@pytest.mark.parametrize("status, body, ctype", [
    (400, json.dumps({"error": f"Bad key {SENTINEL} " + "z" * 3000}).encode(), "application/json"),
    (500, f"<!DOCTYPE html><html><body>Traceback key={SENTINEL}</body></html>".encode(), "text/html"),
    (502, f"upstream said X-API-Key: {SENTINEL}".encode(), "text/plain"),
])
def test_http_error_bodies_are_redacted_and_bounded(monkeypatch, status, body, ctype):
    monkeypatch.setattr(nb, "_api_open", answer(body, ctype, status))
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/download_images", {}, api_key=SENTINEL)
    message = str(info.value)
    assert SENTINEL not in message and "<html" not in message.lower() and len(message) < 500
    assert info.value.status == status


def test_network_errors_are_redacted(monkeypatch):
    def fail(request, timeout=None):
        raise urllib.error.URLError(f"proxy refused https://api.images.cv/x?api_key={SENTINEL} for {SENTINEL}")

    monkeypatch.setattr(nb, "_api_open", fail)
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/get_link", {}, api_key=SENTINEL, retries=1)
    assert SENTINEL not in str(info.value) and "Network error calling /get_link" in str(info.value)


def test_invalid_json_is_a_plain_message(monkeypatch):
    monkeypatch.setattr(nb, "_api_open", answer(b"{not json " + SENTINEL.encode()))
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.api_post("/get_link", {})
    assert "not valid JSON" in str(info.value) and SENTINEL not in str(info.value)


def test_zip_download_errors_never_show_a_signed_link(monkeypatch, tmp_path):
    def fail(request, timeout=None):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError) as info:
        nb.download_zip(f"https://storage.example/p.zip?{GOOG_SIG}=f00dcafe", tmp_path / "p.zip", attempts=1)
    assert "f00dcafe" not in str(info.value) and "https://storage.example/p.zip" in str(info.value)


# ---------------------------------------------------------------------------
# Where the key goes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("url, ok", [
    ("https://api.images.cv/download_images", True),
    ("https://API.images.cv/get_link", True),
    ("http://api.images.cv/download_images", False),
    ("https://api.images.cv.example.com/x", False),
    ("https://user:pw@api.images.cv/x", False),
    ("https://api.images.cv:8443/x", False),
    ("https://images.cv/x", False),
    ("ftp://api.images.cv/x", False),
])
def test_the_key_is_only_for_https_api_images_cv(url, ok):
    assert nb.api_key_allowed_for(url) is ok


def test_a_key_is_never_sent_to_another_host(monkeypatch):
    monkeypatch.setattr(nb, "_api_open", lambda *a, **k: pytest.fail("no request may be sent"))
    with pytest.raises(ValueError, match="only ever sent to https://api.images.cv"):
        nb.api_post("/download_images", {}, api_key=SENTINEL, base_url="http://127.0.0.1:9")
    # Without a key another base URL is fine (for example a local test server).
    monkeypatch.setattr(nb, "_api_open", answer(b'{"isError": false, "data": {}}'))
    assert nb.api_post("/x", {}, base_url="http://127.0.0.1:9") == {"isError": False, "data": {}}


def serve(handler_factory):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_factory)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_a_redirect_on_a_keyed_call_is_not_followed(monkeypatch):
    """A cross-origin redirect never reaches its target, so the key cannot be forwarded there."""
    target_hits = []

    class Target(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            target_hits.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

        def log_message(self, *a):
            pass

    target = serve(Target)
    api_hits = []

    class Api(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            api_hits.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_address[1]}/collect")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    api = serve(Api)
    try:
        monkeypatch.setattr(nb, "api_key_allowed_for", lambda url: True)  # let the key go to the local fake API
        with pytest.raises(nb.ImagesCvApiError) as info:
            nb.api_post("/download_images", {}, api_key=SENTINEL, retries=0,
                        base_url=f"http://127.0.0.1:{api.server_address[1]}")
        assert info.value.status == 302 and "redirect" in str(info.value) and SENTINEL not in str(info.value)
        assert api_hits and api_hits[0].get("x-api-key") == SENTINEL
        assert target_hits == []
    finally:
        for server in (api, target):
            server.shutdown()
            server.server_close()


def test_the_package_zip_is_downloaded_without_the_key(monkeypatch, tmp_path):
    seen = []
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as zf:
        zf.writestr("images.cv_x/data/train/g/a.jpg", b"\xff\xd8" + b"g" * 300)
    data = body.getvalue()

    class Storage(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    storage = serve(Storage)
    link = f"http://127.0.0.1:{storage.server_address[1]}/pkg.zip?{GOOG_SIG}=f00dcafe"
    routes = {"/download_images": {"isError": False, "data": {"link_id": "job"}},
              "/get_link": {"isError": False, "data": {"public_url": link}}}
    monkeypatch.setattr(nb, "api_post", lambda path, body, **kw: routes[path])
    monkeypatch.setattr(nb, "PACKAGE_URL_SCHEMES", ("https", "http"))  # the local server speaks http
    try:
        got = nb.get_dataset_zip("golden_pheasant", tmp_path / "p.zip", output_size="size_128", color_type="color",
                                 split_pct=(70, 15, 15), api_key=SENTINEL)
    finally:
        storage.shutdown()
        storage.server_close()
    assert got == {"source": "api", "how": "downloaded"} and (tmp_path / "p.zip").read_bytes() == data
    assert len(seen) == 1 and "x-api-key" not in seen[0] and "authorization" not in seen[0]
    assert seen[0]["user-agent"] == nb.NOTEBOOK_USER_AGENT


def test_a_non_https_package_link_is_refused(monkeypatch):
    routes = {"/download_images": {"isError": False, "data": {"link_id": "job"}},
              "/get_link": {"isError": False, "data": {"public_url": "file:///etc/passwd"}}}
    monkeypatch.setattr(nb, "api_post", lambda path, body, **kw: routes[path])
    with pytest.raises(nb.ImagesCvApiError, match="not https"):
        nb.request_package_url("golden_pheasant", output_size="size_128", color_type="color",
                               split_pct=(70, 15, 15), api_key=SENTINEL)


# ---------------------------------------------------------------------------
# Starter: example without any request, key first for everything else
# ---------------------------------------------------------------------------


def starter_code() -> list[str]:
    book = json.loads((REPO_ROOT / "notebooks" / "images_cv_starter.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in book["cells"] if c["cell_type"] == "code"]


def starter_run(monkeypatch, slug, *, size="size_128", split=(70, 15, 15), metadata=None, section3=False,
                calls=None):
    """Run the starter's key decision (end of section 2) and optionally section 3, with a stubbed API."""
    code = starter_code()
    section2 = next(c for c in code if "DEMO_PACKAGE = demo_package(" in c)
    section2 = section2[section2.index("DEMO_PACKAGE = demo_package("):]
    calls = [] if calls is None else calls

    def fake_api_post(path, body, **kwargs):
        calls.append((path, bool(kwargs.get("api_key"))))
        if isinstance(metadata, Exception):
            raise metadata
        return {"isError": False, "data": {"sumCounter": metadata}}

    monkeypatch.setattr(nb, "api_post", fake_api_post)
    shown = []
    ns = {name: getattr(nb, name) for name in dir(nb) if not name.startswith("__")}
    ns.update(DATASET_SLUG=slug, OUTPUT_SIZE=size, COLOR_MODE="color", SPLIT_TRAIN_PCT=split[0],
              SPLIT_VAL_PCT=split[1], SPLIT_TEST_PCT=split[2], calls=calls, display=shown.append,
              pd=types.SimpleNamespace(DataFrame=lambda rows, columns: dict(rows)))
    exec(section2, ns)  # noqa: S102 - repository code
    if section3:
        exec(next(c for c in code if "metadata_rows = [" in c), ns)  # noqa: S102
        ns["shown"] = shown
    return ns


def test_starter_custom_choice_shows_the_key_steps_even_when_the_preview_is_blocked(monkeypatch):
    """The reproduction: a blocked anonymous preview (HTTP 403) used to hide the key steps."""
    blocked = nb.ImagesCvApiError("images.cv refused this request (HTTP 403)", status=403)
    calls = []
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        starter_run(monkeypatch, "golden_pheasant", metadata=blocked, calls=calls)
    message = str(info.value)
    assert "'golden_pheasant' is not one of the example datasets" in message
    assert "Add new secret" in message and "https://images.cv/dashboard/api-keys" in message
    assert calls == []


def test_starter_custom_choice_with_a_key_reports_a_blocked_preview(monkeypatch):
    monkeypatch.setenv(nb.API_KEY_NAME, SENTINEL)
    with pytest.raises(nb.ImagesCvApiError):
        starter_run(monkeypatch, "golden_pheasant",
                    metadata=nb.ImagesCvApiError("refused (HTTP 403)", status=403))


def test_starter_example_needs_no_request_even_if_the_catalog_says_unknown(monkeypatch):
    """The reproduction: the example used to stop when the optional live preview said 'unknown'."""
    ns = starter_run(monkeypatch, "puffin", metadata=0, section3=True)
    assert ns["calls"] == [] and ns["API_KEY"] is None
    table = ns["shown"][0]
    assert table["Image count"] == 130
    assert table["Values from"].startswith("pinned example package puffin-size_128-color-70-15-15.zip")


@pytest.mark.parametrize("size, split", [("size_64", (70, 15, 15)), ("size_128", (80, 10, 10)),
                                         ("size_256", (60, 20, 20))])
def test_starter_puffin_with_other_options_needs_the_key_and_sends_nothing(monkeypatch, size, split):
    calls = []
    with pytest.raises(nb.ApiKeyRequiredError) as info:
        starter_run(monkeypatch, "puffin", size=size, split=split, metadata=130, calls=calls)
    assert "'puffin' is an example dataset, but its free example package only comes as" in str(info.value)
    assert calls == []


def test_starter_puffin_with_other_options_and_a_key_uses_live_metadata(monkeypatch):
    monkeypatch.setenv(nb.API_KEY_NAME, SENTINEL)
    ns = starter_run(monkeypatch, "puffin", size="size_64", metadata=130, section3=True)
    assert ns["DEMO_PACKAGE"] is None and ns["API_KEY"] == SENTINEL
    assert ns["calls"] == [("/get_items_image_category", True)]
    assert ns["shown"][0]["Values from"] == "live images.cv catalog"


def test_starter_unknown_dataset_key_is_checked_after_the_key(monkeypatch):
    with pytest.raises(nb.ApiKeyRequiredError):
        starter_run(monkeypatch, "puffin-image-classification-dataset", metadata=0)
    monkeypatch.setenv(nb.API_KEY_NAME, SENTINEL)
    with pytest.raises(nb.UnknownDatasetError, match=re.escape("No images were found for "
                                                               "'puffin-image-classification-dataset'")):
        starter_run(monkeypatch, "puffin-image-classification-dataset", metadata=0)


def test_starter_extraction_is_bound_to_the_zip_hash():
    cell = next(c for c in starter_code() if "EXTRACT_MARKER = " in c)
    assert "ZIP_SHA256 = sha256_file(ZIP_PATH)" in cell
    assert 'EXTRACT_MARKER.write_text(ZIP_SHA256 + "\\n"' in cell
    assert "read_text(encoding=\"utf-8\").strip() == ZIP_SHA256" in cell


# ---------------------------------------------------------------------------
# Dataset preview answers: every odd answer gives a clear message, never a traceback
# ---------------------------------------------------------------------------

HTML_PAGE = b"<!DOCTYPE html><html><body>Just a moment... " + SENTINEL.encode() + b"</body></html>"

# (label, body, content type, HTTP status, part of the message)
BAD_PREVIEW_ANSWERS = [
    ("200 empty JSON body", b"", "application/json", 200, "returned an empty answer (HTTP 200)"),
    ("200 empty body", b"", "text/plain", 200, "returned an empty answer (HTTP 200)"),
    ("200 invalid JSON", b"{not json " + SENTINEL.encode(), "application/json", 200, "not valid JSON"),
    ("200 HTML page", HTML_PAGE, "text/html; charset=utf-8", 200, "returned a web page instead of JSON"),
    ("200 HTML page sent as JSON", HTML_PAGE, "application/json", 200, "not valid JSON"),
    ("200 JSON list", b"[]", "application/json", 200, "cannot read (not a JSON object"),
    ("200 data is a list of items", json.dumps({"isError": False, "data": [1, 2]}).encode(),
     "application/json", 200, "cannot read (the dataset preview is not a JSON object)"),
    ("200 count is not a number", json.dumps({"isError": False, "data": {"sumCounter": "many"}}).encode(),
     "application/json", 200, "cannot read (the image count is not a number)"),
    ("200 negative count", json.dumps({"isError": False, "data": {"sumCounter": -3}}).encode(),
     "application/json", 200, "cannot read (the image count is not a whole number)"),
    ("403 HTML page", HTML_PAGE, "text/html", 403, "automated-traffic protection"),
    ("429 JSON", json.dumps({"error": "Too many requests. Please slow down."}).encode(), "application/json",
     429, "images.cv is limiting requests: Too many requests. Please slow down."),
    ("503 JSON", json.dumps({"error": "maintenance"}).encode(), "application/json", 503,
     "images.cv is busy right now: maintenance"),
    ("503 HTML page", HTML_PAGE, "text/html", 503, "images.cv is busy right now"),
]

# Answers that mean "images.cv has no images for this key" (the unknown dataset message).
EMPTY_PREVIEW_ANSWERS = [
    {"isError": False, "data": []},
    {"isError": False, "data": {}},
    {"isError": False, "data": None},
    {"isError": False},
    {"isError": False, "data": {"sumCounter": 0}},
    {"isError": False, "data": {"sumCounter": "0"}},
    {"isError": False, "data": {"sumCounter": None, "categories": []}},
]


def recording(opener, calls):
    def open_(request, timeout=None):
        calls.append((request.full_url, request.get_header("X-api-key") is not None))
        return opener(request, timeout)
    return open_


@pytest.mark.parametrize("data, count", [
    ({"data": {"sumCounter": 130}}, 130), ({"data": {"sumCounter": "130"}}, 130),
    ({"data": {"sumCounter": 130.0}}, 130), ({"data": []}, 0), ({"data": {}}, 0), ({}, 0),
    ({"data": {"sumCounter": 0}}, 0), ({"data": {"sumCounter": ""}}, 0),
])
def test_dataset_image_count_reads_counts(data, count):
    assert nb.dataset_image_count(data) == count


@pytest.mark.parametrize("data", [[], "x", {"data": [1]}, {"data": "x"}, {"data": {"sumCounter": "many"}},
                                  {"data": {"sumCounter": True}}, {"data": {"sumCounter": [3]}},
                                  {"data": {"sumCounter": 2.5}}, {"data": {"sumCounter": -1}},
                                  {"data": {"sumCounter": "nan"}}])
def test_dataset_image_count_rejects_unexpected_shapes(data):
    with pytest.raises(ValueError):
        nb.dataset_image_count(data)


@pytest.mark.parametrize("label, body, ctype, status, expected", BAD_PREVIEW_ANSWERS,
                         ids=[a[0] for a in BAD_PREVIEW_ANSWERS])
def test_odd_preview_answers_give_a_clear_bounded_message(monkeypatch, label, body, ctype, status, expected):
    monkeypatch.setattr(nb, "_api_open", answer(body, ctype, status))
    with pytest.raises(nb.ImagesCvApiError) as info:
        nb.get_dataset_metadata("golden_pheasant", api_key=SENTINEL)
    message = str(info.value)
    assert expected in message
    assert SENTINEL not in message and "<html" not in message.lower() and "{" not in message
    assert len(message) < 400


@pytest.mark.parametrize("data", EMPTY_PREVIEW_ANSWERS)
def test_empty_preview_answers_are_the_unknown_dataset_message(monkeypatch, data):
    monkeypatch.setattr(nb, "_api_open", answer(json.dumps(data).encode()))
    with pytest.raises(nb.UnknownDatasetError, match=re.escape("No images were found for 'golden_pheasant'")):
        nb.get_dataset_metadata("golden_pheasant", api_key=SENTINEL)


def test_a_numeric_string_count_is_returned_as_a_number(monkeypatch):
    body = json.dumps({"isError": False, "data": {"sumCounter": "123", "categories": ["bird"]}}).encode()
    monkeypatch.setattr(nb, "_api_open", answer(body))
    data = nb.get_dataset_metadata("golden_pheasant", api_key=SENTINEL)
    assert data["sumCounter"] == 123 and data["categories"] == ["bird"]


def starter_run_over_transport(monkeypatch, slug, opener, calls, **kwargs):
    """Section 2 of the starter with the real API code and a fake transport (no api_post stub)."""
    code = starter_code()
    section2 = next(c for c in code if "DEMO_PACKAGE = demo_package(" in c)
    section2 = section2[section2.index("DEMO_PACKAGE = demo_package("):]
    monkeypatch.setattr(nb, "_api_open", recording(opener, calls))
    ns = {name: getattr(nb, name) for name in dir(nb) if not name.startswith("__")}
    ns.update(DATASET_SLUG=slug, OUTPUT_SIZE=kwargs.get("size", "size_128"), COLOR_MODE="color",
              SPLIT_TRAIN_PCT=70, SPLIT_VAL_PCT=15, SPLIT_TEST_PCT=15)
    exec(section2, ns)  # noqa: S102 - repository code
    return ns


ALL_ODD = ([(a[0], a[1], a[2], a[3]) for a in BAD_PREVIEW_ANSWERS]
           + [(f"200 {d}", json.dumps(d).encode(), "application/json", 200) for d in EMPTY_PREVIEW_ANSWERS])


@pytest.mark.parametrize("label, body, ctype, status", ALL_ODD, ids=[a[0] for a in ALL_ODD])
def test_starter_without_a_key_shows_the_key_steps_whatever_the_catalog_would_answer(
        monkeypatch, label, body, ctype, status):
    calls = []
    with pytest.raises(nb.ApiKeyRequiredError, match="Add new secret"):
        starter_run_over_transport(monkeypatch, "golden_pheasant", answer(body, ctype, status), calls)
    assert calls == []


@pytest.mark.parametrize("label, body, ctype, status", ALL_ODD, ids=[a[0] for a in ALL_ODD])
def test_starter_example_never_asks_the_catalog(monkeypatch, label, body, ctype, status):
    calls = []
    ns = starter_run_over_transport(monkeypatch, "puffin", answer(body, ctype, status), calls)
    assert calls == [] and ns["API_KEY"] is None and ns["DEMO_PACKAGE"]["images"] == 130


@pytest.mark.parametrize("label, body, ctype, status, expected", BAD_PREVIEW_ANSWERS,
                         ids=[a[0] for a in BAD_PREVIEW_ANSWERS])
def test_starter_with_a_key_reports_odd_answers_clearly(monkeypatch, label, body, ctype, status, expected):
    monkeypatch.setenv(nb.API_KEY_NAME, SENTINEL)
    calls = []
    with pytest.raises(nb.ImagesCvApiError) as info:
        starter_run_over_transport(monkeypatch, "golden_pheasant", answer(body, ctype, status), calls)
    assert expected in str(info.value) and SENTINEL not in str(info.value)
    assert calls == [("https://api.images.cv/get_items_image_category", True)]


@pytest.mark.parametrize("data", EMPTY_PREVIEW_ANSWERS)
def test_starter_with_a_key_reports_an_empty_preview_as_unknown(monkeypatch, data):
    monkeypatch.setenv(nb.API_KEY_NAME, SENTINEL)
    with pytest.raises(nb.UnknownDatasetError, match="Copy for Colab"):
        starter_run_over_transport(monkeypatch, "golden_pheasant", answer(json.dumps(data).encode()), [])
