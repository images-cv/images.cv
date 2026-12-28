"""What a user sees when a download or an API call fails, and odd image counts.

Covers notebooks/_shared/imagescv_nb.py, the starter notebook's own copies of
those functions and examples/download_dataset.py. Offline: every transport is
a fake (or fails inside urllib before any connection is made), and the key is
a synthetic sentinel.

* Errors that can involve the package link or the key are raised without the
  original exception chained to them, so the COMPLETE traceback (as Python
  prints it, and as IPython shows it in a notebook) never contains the link's
  signature, its credential or the key, even when the underlying URLError,
  HTTPError, InvalidURL or ValueError carries the full signed link.
* HTTP error reasons are redacted too.
* A non-finite or overflowing image count (Infinity, -Infinity, NaN, 1e999, a
  huge integer, the same as strings) is the plain "cannot read" message, never
  an OverflowError or a bare ValueError from int().
"""
from __future__ import annotations

import ast
import email.message
import http.client
import io
import json
import time
import traceback
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import imagescv_nb as nb

REPO_ROOT = Path(__file__).resolve().parents[1]
GOOG_SIG = "X-Goog-" + "Signature"  # split so the secret scan does not flag test data
SIGNATURE = "FAKESIGNATURE" + "0" * 16
CREDENTIAL = "FAKECREDENTIAL" + "1" * 16
SIGNED_URL = f"https://storage.googleapis.com/b/o.zip?{GOOG_SIG}={SIGNATURE}&X-Goog-Credential={CREDENTIAL}"
# Synthetic, never a real key. Not icv_-shaped, so only the exact-value redaction can remove it.
KEY = "SENTINEL-KEY-" + "7" * 24
FORBIDDEN = (SIGNATURE, CREDENTIAL, KEY)


def shown(exc: BaseException) -> str:
    """Everything a user can see for ``exc``: str, repr, the full Python traceback with every chained
    exception, and IPython's notebook display (Context, the default, plus Plain and Minimal)."""
    parts = [str(exc), repr(exc), "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))]
    try:
        from IPython.core.ultratb import FormattedTB
    except ImportError:  # IPython is part of the test requirements (nbclient); keep the rest usable without it
        return "\n".join(parts)
    for mode in ("Context", "Plain", "Minimal"):
        try:
            formatter = FormattedTB(mode=mode, theme_name="nocolor")
        except TypeError:  # IPython < 9
            formatter = FormattedTB(mode=mode, color_scheme="NoColor")
        parts.append(formatter.stb2text(formatter.structured_traceback(type(exc), exc, exc.__traceback__)))
    return "\n".join(parts)


def assert_private(exc: BaseException) -> None:
    text = shown(exc)
    for secret in FORBIDDEN:
        assert secret not in text, f"{secret[:12]}... is visible:\n{text}"
    # Nothing chained: neither an explicit cause nor a displayed implicit context.
    assert exc.__cause__ is None
    assert exc.__context__ is None or exc.__suppress_context__


def starter_namespace() -> types.ModuleType:
    """The starter's copies (functions, classes and the constants they use), run as their own module."""
    book = json.loads((REPO_ROOT / "notebooks" / "images_cv_starter.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
               for c in book["cells"] if c["cell_type"] == "code"]
    cell = next(src for src in sources if "def download_file(" in src)
    stdlib = {"hashlib", "io", "json", "math", "os", "random", "re", "shutil", "stat", "time", "zipfile", "zlib",
              "pathlib", "typing"}
    keep = []
    for node in ast.parse(cell).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            keep.append(node)
        elif isinstance(node, ast.Import) and all(alias.name in stdlib for alias in node.names):
            keep.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module in stdlib:
            keep.append(node)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and hasattr(nb, node.targets[0].id) and node.targets[0].id.upper() == node.targets[0].id):
            keep.append(node)
    module = types.ModuleType("starter_copies")
    code = compile(ast.Module(body=keep, type_ignores=[]), "images_cv_starter.ipynb", "exec")
    exec(code, module.__dict__)  # noqa: S102 - repository code
    return module


@pytest.fixture(params=["helper", "starter"])
def lib(request):
    return nb if request.param == "helper" else starter_namespace()


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.delenv(nb.API_KEY_NAME, raising=False)
    monkeypatch.delenv(nb.DEMO_BASE_URL_ENV, raising=False)


# ---------------------------------------------------------------------------
# Package link downloads (download_file, download_zip, cached_zip, get_dataset_zip)
# ---------------------------------------------------------------------------


def _url_error(request, timeout=None):
    raise urllib.error.URLError(f"connection reset while fetching {request.full_url}")


def _http_error(request, timeout=None):
    raise urllib.error.HTTPError(request.full_url, 403, f"Forbidden: {request.full_url}",
                                 email.message.Message(), io.BytesIO(b""))


def _os_error(request, timeout=None):
    raise ConnectionResetError(f"reset by peer ({request.full_url})")


def _short_body(request, timeout=None):
    class Short:
        headers = {"Content-Length": "1000"}

        def __init__(self):
            self._body = b"PK\x03\x04"

        def read(self, n=-1):
            body, self._body = self._body, b""
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    return Short()


TRANSPORT_FAILURES = {"URLError with the link": _url_error, "HTTPError with the link as reason": _http_error,
                      "OSError with the link": _os_error, "cut-off body": _short_body}


@pytest.mark.parametrize("failure", TRANSPORT_FAILURES, ids=list(TRANSPORT_FAILURES))
def test_download_errors_never_show_the_signed_link(lib, monkeypatch, tmp_path, failure):
    monkeypatch.setattr(urllib.request, "urlopen", TRANSPORT_FAILURES[failure])
    for call in (lambda: lib.download_file(SIGNED_URL, tmp_path / "a.zip"),
                 lambda: lib.download_zip(SIGNED_URL, tmp_path / "b.zip", attempts=2),
                 lambda: lib.cached_zip(SIGNED_URL, tmp_path / "c.zip", attempts=1)):
        with pytest.raises(RuntimeError) as info:
            call()
        assert_private(info.value)
        assert "Could not" in str(info.value)
    assert not list(tmp_path.iterdir())  # nothing half-written is left behind


def test_the_reproduction_an_http_reason_with_the_link_is_redacted(lib, monkeypatch, tmp_path):
    """Before: the outer message was redacted, but the HTTPError (reason and link) was chained to it."""
    monkeypatch.setattr(urllib.request, "urlopen", _http_error)
    with pytest.raises(RuntimeError) as info:
        lib.download_file(SIGNED_URL, tmp_path / "a.zip")
    message = str(info.value)
    assert "HTTP 403" in message and "Forbidden: https://storage.googleapis.com/b/o.zip?[redacted]" in message
    assert_private(info.value)


def test_urllib_rejecting_the_link_itself_shows_nothing_of_it(lib, tmp_path):
    """Real urllib errors, no fake transport and no connection: both carry the full link."""
    # A space in the link: http.client raises InvalidURL (with the path and query) before connecting.
    with pytest.raises(RuntimeError) as info:
        lib.download_file(SIGNED_URL + " x", tmp_path / "a.zip")
    assert_private(info.value)
    # No scheme: urllib.request.Request raises ValueError("unknown url type: '<the link>'").
    with pytest.raises(RuntimeError) as info:
        lib.download_file(SIGNED_URL.split("://", 1)[1], tmp_path / "b.zip")
    assert_private(info.value)


def _api_answers(request, timeout=None):
    path = "/" + request.full_url.split("/", 3)[3]
    data = {"/download_images": {"link_id": "job-1"}, "/get_link": {"public_url": SIGNED_URL}}[path]
    body = json.dumps({"isError": False, "data": data}).encode()

    class Answer:
        status, headers = 200, {"Content-Type": "application/json"}

        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    return Answer()


@pytest.mark.parametrize("failure", ["URLError with the link", "HTTPError with the link as reason"])
def test_a_keyed_package_download_never_shows_the_link_or_the_key(lib, monkeypatch, tmp_path, failure):
    monkeypatch.setattr(lib, "_api_open", _api_answers)
    monkeypatch.setattr(urllib.request, "urlopen", TRANSPORT_FAILURES[failure])
    with pytest.raises(RuntimeError) as info:
        lib.get_dataset_zip("golden_pheasant", tmp_path / "p.zip", output_size="size_128", color_type="color",
                            split_pct=(70, 15, 15), api_key=KEY, timeout_seconds=5)
    assert_private(info.value)


# ---------------------------------------------------------------------------
# API calls with the key (api_post)
# ---------------------------------------------------------------------------


def _raises(exc):
    def opener(request, timeout=None):
        raise exc
    return opener


API_FAILURES = {
    "OSError echoing the key and a link": OSError(f"proxy refused X-API-Key {KEY} for {SIGNED_URL}"),
    "HTTPException echoing the key": http.client.BadStatusLine(f"HTTP/1.1 999 {KEY}"),
    "ValueError echoing the key": ValueError(f"bad header value {KEY!r}"),
}


@pytest.mark.parametrize("failure", API_FAILURES, ids=list(API_FAILURES))
def test_api_network_errors_never_show_the_key_or_a_link(lib, monkeypatch, failure):
    monkeypatch.setattr(lib, "_api_open", _raises(API_FAILURES[failure]))
    with pytest.raises(lib.ImagesCvApiError) as info:
        lib.api_post("/get_link", {"link_id": "job-1"}, api_key=KEY, retries=1)
    assert_private(info.value)
    assert "Network error calling /get_link" in str(info.value)


def test_api_http_errors_never_show_the_key_or_a_link(lib, monkeypatch):
    body = json.dumps({"error": f"denied {KEY} {SIGNED_URL}"}).encode()

    def opener(request, timeout=None):
        headers = email.message.Message()
        headers["Content-Type"] = "application/json"
        raise urllib.error.HTTPError(request.full_url, 503, f"down {KEY}", headers, io.BytesIO(body))

    monkeypatch.setattr(lib, "_api_open", opener)
    with pytest.raises(lib.ImagesCvApiError) as info:
        lib.api_post("/get_link", {}, api_key=KEY)
    assert_private(info.value)


def test_ipython_default_display_is_checked_too():
    """shown() really includes IPython's notebook display (so the checks above cover what Colab shows)."""
    pytest.importorskip("IPython")
    try:
        raise RuntimeError("outer") from ValueError("inner cause")
    except RuntimeError as exc:
        text = shown(exc)
    assert text.count("inner cause") >= 3  # Python's traceback plus IPython's Context and Plain views


# ---------------------------------------------------------------------------
# examples/download_dataset.py
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch):
    pytest.importorskip("requests")
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_dataset_privacy",
                                                  REPO_ROOT / "examples" / "download_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    return module


class CliResponse:
    def __init__(self, body: bytes, status=200, content_type="application/json"):
        self.content, self.status_code = body, status
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}

    def json(self):
        return json.loads(self.content)

    def iter_content(self, chunk_size):
        yield self.content


def cli_post(answers):
    def post(url, json=None, headers=None, **kwargs):
        path = "/" + url.split("/", 3)[3]
        return CliResponse(answers[path] if isinstance(answers[path], bytes)
                           else __import__("json").dumps(answers[path]).encode())
    return post


def test_cli_keyed_download_failure_never_shows_the_link_or_the_key(cli, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("IMAGESCV_API_KEY", KEY)
    monkeypatch.setattr(cli.requests, "post", cli_post({
        "/get_items_image_category": {"isError": False, "data": {"sumCounter": 12, "categories": []}},
        "/download_images": {"isError": False, "data": {"link_id": "job-1"}},
        "/get_link": {"isError": False, "data": {"public_url": SIGNED_URL}}}))

    def get(url, **kwargs):  # what requests reports: the path and query of the link, plus the key for good measure
        raise cli.requests.exceptions.ConnectionError(
            f"HTTPSConnectionPool(host='storage.googleapis.com', port=443): Max retries exceeded with url: "
            f"{url.split('googleapis.com', 1)[1]} (key {KEY}; {url})")

    monkeypatch.setattr(cli.requests, "get", get)
    monkeypatch.setattr("sys.argv", ["download_dataset.py", "--dataset", "golden_pheasant",
                                     "--output", str(tmp_path / "o")])
    code = cli.main()
    out = capsys.readouterr()
    assert code == 1 and "network error" in out.err and "Traceback" not in out.err
    for secret in FORBIDDEN:
        assert secret not in out.out + out.err
    with pytest.raises(cli.DownloadError) as info:
        cli.stream_download(SIGNED_URL, tmp_path / "p.zip", attempts=1)
    assert_private(info.value)


# ---------------------------------------------------------------------------
# Non-finite and overflowing image counts
# ---------------------------------------------------------------------------

# Raw JSON bodies: Python's JSON reader turns Infinity/NaN into floats and 1e999 into infinity.
ODD_COUNTS = {"Infinity": "Infinity", "-Infinity": "-Infinity", "NaN": "NaN", "huge float 1e999": "1e999",
              "huge integer": "1" + "0" * 400, "string Infinity": '"Infinity"', "string NaN": '"NaN"',
              "string 1e999": '"1e999"', "string -inf": '"-inf"'}


def preview_body(count_literal: str) -> bytes:
    return ('{"isError": false, "data": {"sumCounter": %s, "categories": ["bird"]}}' % count_literal).encode()


def count_libs():
    return [nb, starter_namespace()]


@pytest.mark.parametrize("literal", ODD_COUNTS.values(), ids=list(ODD_COUNTS))
def test_dataset_image_count_rejects_non_finite_counts_plainly(literal, cli):
    answer = json.loads(preview_body(literal))
    for module in (*count_libs(), cli):
        with pytest.raises(ValueError) as info:
            module.dataset_image_count(answer)
        assert str(info.value) in ("the image count is not a whole number", "the image count is not a number")


@pytest.mark.parametrize("literal, expected", [('"130"', 130), ('"130.0"', 130), ("130.0", 130), ("1e2", 100)])
def test_dataset_image_count_still_reads_numbers_and_numeric_strings(literal, expected, cli):
    for module in (*count_libs(), cli):
        assert module.dataset_image_count(json.loads(preview_body(literal))) == expected


@pytest.mark.parametrize("literal", ODD_COUNTS.values(), ids=list(ODD_COUNTS))
def test_an_infinite_count_from_the_api_is_the_plain_unreadable_message(lib, monkeypatch, literal):
    """The reproduction: {"sumCounter": Infinity} used to end in OverflowError from int()."""
    body = preview_body(literal)

    class Answer:
        status, headers = 200, {"Content-Type": "application/json"}

        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(lib, "_api_open", lambda request, timeout=None: Answer())
    with pytest.raises(lib.ImagesCvApiError) as info:
        lib.get_dataset_metadata("golden_pheasant", api_key=KEY)
    assert "/get_items_image_category returned an answer this notebook cannot read (the image count is not a" \
           in str(info.value)
    assert_private(info.value)


@pytest.mark.parametrize("literal", ODD_COUNTS.values(), ids=list(ODD_COUNTS))
def test_cli_an_infinite_count_is_the_plain_unreadable_message(cli, monkeypatch, capsys, literal):
    monkeypatch.setattr(cli.requests, "post", cli_post({"/get_items_image_category": preview_body(literal)}))
    monkeypatch.setattr("sys.argv", ["download_dataset.py", "--dataset", "golden_pheasant", "--metadata-only"])
    code = cli.main()
    err = capsys.readouterr().err
    assert code == 1 and "returned an answer this script cannot read (the image count is not a" in err
    assert "Traceback" not in err and "Overflow" not in err
