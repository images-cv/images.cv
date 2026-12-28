#!/usr/bin/env python3
"""Download a public dataset from images.cv.

Example datasets run free without an account, API key or API request, but
only with their fixed options:

    puffin    size_128 or nochange, color, split 0.7,0.15,0.15
    cockatoo  nochange, color, split 0.7,0.15,0.15

Each is a fixed file on images.cv, checked against its pinned SHA-256 (the
same packages the notebooks use). Any other dataset, or an example with
other options (for example puffin with --size size_64 or another --split),
needs your free images.cv API key (create one at
https://images.cv/dashboard/api-keys; 25 dataset downloads per day per
account). Without a key the script stops before it sends any request. With
the key it uses the same API calls as the imagescv Python library:

    POST /get_items_image_category -> checks that the dataset key exists
    POST /download_images          -> submits a packaging job (one of your
                                      account's 25 daily downloads)
    POST /get_link                 -> polled until the package link is ready
    GET  <package link>            -> the finished ZIP, downloaded WITHOUT the key

Keep the key out of your shell history and process list: set it in the
IMAGESCV_API_KEY environment variable, or type it at a hidden prompt with
--ask-api-key. --api-key still works but prints a warning. The key is only
sent to https://api.images.cv, API calls never follow a redirect, and the
key and download links never appear in messages.

Downloads are cached per dataset AND per option set, in
<output>/<dataset>-<cache key>/ (package.zip, package/ and request.json
with the options). A cached ZIP is reused only if it is a complete, readable
ZIP (CRC of every entry checked), its meta.json matches the requested
options, and it is byte-for-byte the pinned example file (example datasets)
or the file this script downloaded (other datasets). The extracted folder is
reused only if it was extracted from that exact ZIP. --force downloads
again. Only folders this script created (marked with a
.imagescv_download file) are ever changed. Files from older versions of this
script (<output>/<dataset>.zip, <output>/package) are not read or changed.

--metadata-only prints the dataset's catalog summary and needs no key.

See ../docs/dataset-package-format.md for the verified request/response
schemas and package layout this mirrors.

Examples:
    python download_dataset.py --dataset puffin            # example dataset, no key
    python download_dataset.py --dataset pug --metadata-only
    export IMAGESCV_API_KEY=...   # better: read -rs IMAGESCV_API_KEY && export IMAGESCV_API_KEY
    python download_dataset.py --dataset pug --output ./datasets/pug
    python download_dataset.py --dataset pug --ask-api-key  # hidden prompt instead of the variable
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import sys
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable

import requests

API_BASE_URL = "https://api.images.cv"
API_KEYS_URL = "https://images.cv/dashboard/api-keys"
API_KEY: str | None = None  # set in main() from the environment, --ask-api-key or --api-key; never printed

# --- Copied verbatim from notebooks/_shared/imagescv_nb.py (CI checks that the copies match) ---
NOTEBOOK_USER_AGENT = "imagescv-notebooks/0.3.1 (+https://github.com/images-cv/images.cv)"
API_KEY_HOST = "api.images.cv"  # the only host the API key is ever sent to (over HTTPS)
DEMO_BASE_URL = "https://images.cv/samples/notebooks"
DEMO_DATASETS = {
    "puffin": {
        "page": "https://images.cv/dataset/puffin-image-classification-dataset",
        "license": "CC0: Public Domain, as reported by the source (100 Bird Species, https://www.kaggle.com/gpiosenka/100-bird-species)",
        "packages": [
            {"file": "puffin-size_128-color-70-15-15.zip", "output_size": "size_128", "color_type": "color",
             "split_pct": [70, 15, 15], "images": 130, "bytes": 959571,
             "sha256": "b249b3a62ef2a18656d37fb08d392074e77eb77c8ae7a28e7488ba1ac2c750f1"},
            {"file": "puffin-nochange-color-70-15-15.zip", "output_size": "nochange", "color_type": "color",
             "split_pct": [70, 15, 15], "images": 130, "bytes": 1472855,
             "sha256": "d7e031b6389c16c8c1786e2cd1db30c5a5c4123568ee85cf48178d1cb37a85d5"},
        ],
    },
    "cockatoo": {
        "page": "https://images.cv/dataset/cockatoo-image-classification-dataset",
        "license": "CC0: Public Domain, as reported by the source (100 Bird Species, https://www.kaggle.com/gpiosenka/100-bird-species)",
        "packages": [
            {"file": "cockatoo-nochange-color-70-15-15.zip", "output_size": "nochange", "color_type": "color",
             "split_pct": [70, 15, 15], "images": 167, "bytes": 1922895,
             "sha256": "5c4b553b545b9fa366cefac3040e394f351356ae4e420c039abe26503aadcdcf"},
        ],
    },
}
UNKNOWN_KEY_MESSAGE = ("No images were found for '{slug}'. Use the Copy for Colab button on the dataset page "
                       "to get the exact key, e.g. puffin.")
REDACTED = "[redacted]"
_SECRET_PATTERNS = (
    # A named credential with its value: X-API-Key: v, "x-api-key": "v", api_key=v, Authorization: Bearer v, ...
    (re.compile(r"(?i)([\"']?\b(?:x-api-key|api[_-]?key|apikey|authorization|access[_-]?token|secret)[\"']?\s*[:=]\s*"
                r"[\"']?)(?:bearer\s+)?[^\s\"',;&}]+"), r"\1" + REDACTED),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer " + REDACTED),
    (re.compile(r"\bicv_[A-Za-z0-9_-]{6,}"), REDACTED),  # images.cv API keys start with icv_
    # The query string of any URL: signed download links carry their signature there.
    (re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://[^\s?#\"'<>]+)\?[^\s\"'<>]*"), r"\1?" + REDACTED),
    # Signing parameters of a link shown without its host (for example "url: /file.zip?<signature>=...").
    (re.compile(r"(?i)([?&](?:x-goog-[a-z-]+|x-amz-[a-z-]+|signature|googleaccessid|key-pair-id|policy|expires|"
                r"sig|token)=)[^&\s\"'<>]+"), r"\1" + REDACTED),
)
_HTML_STARTS = (b"<!doctype", b"<html", b"<head", b"<body", b"<?xml", b"<!--")


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive contains an entry that must not be extracted."""


def zip_member_name_problem(name: str) -> str | None:
    """Return why a ZIP entry name is unsafe, or None when it is acceptable."""
    if not name:
        return "empty entry name"
    if any(ord(ch) < 32 for ch in name):
        return "control character in entry name"
    if "\\" in name:
        return "backslash in entry name (ambiguous path separator)"
    if ":" in name:
        return "colon in entry name (drive letter or NTFS stream)"
    if name.startswith("/") or PureWindowsPath(name).anchor:
        return "absolute path"
    if ".." in PurePosixPath(name).parts:
        return "parent-directory component"
    return None


def safe_extract_zip(
    zip_path,
    dest_dir,
    *,
    include: Callable[[str], bool] | None = None,
    max_members: int = 100_000,
    max_total_bytes: int = 8 * 1024**3,
    max_member_bytes: int = 2 * 1024**3,
    max_compression_ratio: float = 250.0,
    overwrite: bool = False,
) -> list[Path]:
    """Extract ``zip_path`` into ``dest_dir`` without writing outside it.

    Every entry is checked before anything is written; one unsafe entry
    rejects the whole archive. ``include`` optionally selects which (already
    validated) entry names are written. Existing files are never silently
    replaced unless ``overwrite`` is True. Returns the extracted file paths.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    planned = []
    seen = {}
    total_bytes = 0
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise UnsafeArchiveError(
                f"Archive has {len(infos)} entries, above the limit of {max_members}."
            )
        for info in infos:
            name = info.filename
            problem = zip_member_name_problem(name)
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if problem is None and file_type == stat.S_IFLNK:
                problem = "symbolic link"
            elif problem is None and file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                problem = "special file (device, pipe or socket)"
            elif problem is None and info.flag_bits & 0x1:
                problem = "encrypted entry"
            if problem is not None:
                raise UnsafeArchiveError(f"Refusing to extract {name!r}: {problem}.")
            target = (root / name).resolve()
            if not target.is_relative_to(root) or (target == root and not info.is_dir()):
                raise UnsafeArchiveError(
                    f"Refusing to extract {name!r}: it resolves outside {root}."
                )
            key = str(target).casefold()
            if key in seen and not info.is_dir():
                raise UnsafeArchiveError(
                    f"Refusing to extract {name!r}: it collides with {seen[key]!r} "
                    f"(same path, possibly differing only by letter case)."
                )
            seen[key] = name
            if info.file_size > max_member_bytes:
                raise UnsafeArchiveError(
                    f"Refusing to extract {name!r}: {info.file_size} bytes is above the "
                    f"per-entry limit of {max_member_bytes}."
                )
            total_bytes += info.file_size
            if total_bytes > max_total_bytes:
                raise UnsafeArchiveError(
                    f"Archive expands to more than {max_total_bytes} bytes; refusing to extract."
                )
            if (
                info.file_size > 1024 * 1024
                and info.compress_size > 0
                and info.file_size / info.compress_size > max_compression_ratio
            ):
                raise UnsafeArchiveError(
                    f"Refusing to extract {name!r}: compression ratio above "
                    f"{max_compression_ratio:g} (possible ZIP bomb)."
                )
            planned.append((info, target))

        extracted = []
        for info, target in planned:
            if include is not None and not include(info.filename):
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.parent.resolve().is_relative_to(root):
                raise UnsafeArchiveError(
                    f"Refusing to extract {info.filename!r}: its parent folder resolves "
                    f"outside {root} (existing symlink?)."
                )
            if target.exists() and not overwrite:
                raise FileExistsError(
                    f"{target} already exists; extract into an empty folder or pass overwrite=True."
                )
            written = 0
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > info.file_size:
                        raise UnsafeArchiveError(
                            f"{info.filename!r} expands beyond its declared size."
                        )
                    dst.write(chunk)
            extracted.append(target)
    return extracted


def safe_path_component(value: str) -> str:
    """Turn free text (for example a pasted dataset slug) into a safe folder name."""
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)
    return safe.strip("._") or "dataset"


def download_cache_key(slug: str, options: dict) -> str:
    """Stable short key for a slug plus every effective download option.

    Two requests share a cache entry only when the slug and all options are
    identical, so changing size, color, split or augmentation never reuses
    an older package. Option values must be JSON-serializable.
    """
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("slug must be a non-empty string")
    if not isinstance(options, dict):
        raise TypeError("options must be a dict")
    payload = json.dumps(
        {"slug": slug.strip(), "options": options},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def check_package_meta(meta: dict, *, output_size: str, color_type: str, split_pct) -> dict:
    """Compare an images.cv package ``meta.json`` with the requested options.

    Returns ``{"mismatch": [...], "missing": [...]}``. A mismatch means the
    package was built with different options than requested; a missing
    field means the option could not be confirmed from ``meta.json``.
    """
    mismatch, missing = [], []
    for field, expected in (("image_size", output_size), ("image_color_mode", color_type)):
        if field not in meta:
            missing.append(field)
        elif meta[field] != expected:
            mismatch.append(f"{field}: package has {meta[field]!r}, requested {expected!r}")
    ratio = meta.get("split_ratio")
    if not isinstance(ratio, dict):
        missing.append("split_ratio")
    else:
        try:
            got = [round(float(ratio[k])) for k in ("train", "val", "test")]
        except (KeyError, TypeError, ValueError):
            missing.append("split_ratio")
        else:
            if got != [int(v) for v in split_pct]:
                mismatch.append(f"split_ratio: package has {got}, requested {list(split_pct)}")
    return {"mismatch": mismatch, "missing": missing}


def validate_split_percentages(train_pct, val_pct, *, min_train: int = 10, max_train: int = 95):
    """Validate whole-number train/val percentages; return ``(train, val, test)``.

    The default bounds mirror the images.cv download form (train 10-95%,
    val 0% up to whatever train leaves). Test is the remainder. Raises
    ValueError with a plain explanation instead of sending a bad request.
    """
    values = {}
    for name, value in (("train", train_pct), ("val", val_pct)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} percentage must be a number, got {value!r}")
        if not math.isfinite(value) or value != int(value):
            raise ValueError(f"{name} percentage must be a whole number, got {value!r}")
        values[name] = int(value)
    train, val = values["train"], values["val"]
    if not min_train <= train <= max_train:
        raise ValueError(f"train percentage must be between {min_train} and {max_train}, got {train}")
    if val < 0:
        raise ValueError(f"val percentage cannot be negative, got {val}")
    if train + val > 100:
        raise ValueError(
            f"train ({train}%) + val ({val}%) = {train + val}%, which is above 100%. "
            f"Lower one of them; test gets whatever is left."
        )
    return train, val, 100 - train - val


def redact_secrets(text, secrets: Iterable = (), *, limit: int | None = None) -> str:
    """``text`` without credentials, for anything shown to the user or written to a report.

    Removes every value in ``secrets`` (for example the current API key), the value of any
    ``X-API-Key``, ``api_key``, ``Authorization`` (Bearer), access token or secret field, any
    ``icv_...`` key and the query string of every URL (signed links). With ``limit`` the result
    is cut to that many characters (after redaction, so no partial secret can remain).
    """
    text = "" if text is None else str(text)
    for secret in secrets or ():
        if isinstance(secret, str) and len(secret.strip()) >= 4:
            text = text.replace(secret.strip(), REDACTED)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if limit is not None and len(text) > limit:
        text = text[:limit].rstrip() + " ..."
    return text


def sha256_file(path, chunk_size: int = 1024 * 1024) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def zip_archive_problem(path, *, check_crc: bool = True) -> str | None:
    """Return why ``path`` is not a complete, readable ZIP archive, or None when it is.

    Only the first 512 bytes are read to recognize an HTML or JSON page (for
    example an error, sign-in or bot-check page served with HTTP 200). Then
    ``zipfile`` reads the central directory at the end of the file, which a
    truncated download does not have. With ``check_crc`` every entry is
    decompressed once, in a stream, and its CRC-32 compared, so corrupted
    content is caught too; the archive is never loaded into memory.
    """
    path = Path(path)
    if not path.is_file():
        return "the file does not exist"
    if path.stat().st_size == 0:
        return "the file is empty (0 bytes)"
    with open(path, "rb") as fh:
        head = fh.read(512)
    start = head.lstrip().lower()
    if start.startswith(_HTML_STARTS) or b"<html" in start:
        return ("it is an HTML page, not a ZIP (usually an error, sign-in or bot-check page "
                "that was served instead of the file)")
    if start.startswith((b"{", b"[")):
        return "it is a JSON or text response, not a ZIP (usually an error message from the server)"
    if not head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        return f"it does not start with a ZIP signature (first bytes {head[:8]!r})"
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip() if check_crc else None
    except (zipfile.BadZipFile, EOFError) as exc:
        return f"the ZIP is incomplete or corrupted ({exc})"
    except (OSError, RuntimeError, NotImplementedError, zipfile.LargeZipFile, zlib.error) as exc:
        return f"the ZIP cannot be read ({type(exc).__name__}: {exc})"
    if bad is not None:
        return f"the ZIP is incomplete or corrupted (entry {bad!r} fails its CRC check)"
    return None


def api_key_allowed_for(url: str) -> bool:
    """True only for an ``https://api.images.cv`` URL: the one place the API key is ever sent."""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and (parts.hostname or "").lower() == API_KEY_HOST
            and port in (None, 443) and parts.username is None and parts.password is None)


def _server_detail(data) -> str:
    """The ``error`` or ``message`` text of a JSON answer: one line, redacted, at most 300 characters."""
    if not isinstance(data, dict):
        return ""
    error = data.get("error")
    if isinstance(error, dict):
        error = error.get("message")
    text = error or data.get("message") or ""
    if not isinstance(text, str):
        return ""
    return redact_secrets(" ".join(text.split()), limit=300)


def dataset_image_count(answer) -> int:
    """The image count (``sumCounter``) of a ``/get_items_image_category`` answer.

    0 when images.cv reports no images: no ``data``, empty ``data`` or a zero count. Raises
    ``ValueError`` with a short plain reason when the answer has an unexpected shape, so a broken
    answer is reported as such instead of as an unknown dataset or a traceback.
    """
    if not isinstance(answer, dict):
        raise ValueError("the answer is not a JSON object")
    data = answer.get("data")
    if data is None or data == "" or data == [] or data == {}:
        return 0
    if not isinstance(data, dict):
        raise ValueError("the dataset preview is not a JSON object")
    count = data.get("sumCounter")
    if count is None or count == "":
        return 0
    if isinstance(count, bool) or not isinstance(count, (int, float, str)):
        raise ValueError("the image count is not a number")
    try:
        number = float(count)
    except (ValueError, OverflowError):
        raise ValueError("the image count is not a number") from None
    # Python's JSON reader accepts Infinity and NaN (and turns 1e999 into infinity): never int() those.
    if not math.isfinite(number) or number < 0 or number != int(number):
        raise ValueError("the image count is not a whole number")
    return int(number)
# --- End of copied code ---

# The script identifies itself honestly with the notebooks' own User-Agent.
# The backend can take 15-25s to respond after it has been idle; 45s gives
# margin above that without hanging forever on a dead backend.
REQUEST_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": NOTEBOOK_USER_AGENT,
}
VALID_SIZES = {"size_16", "size_32", "size_64", "size_128", "size_256", "nochange"}
OWNER_MARKER = ".imagescv_download"  # marks a cache folder this script created; no other folder is changed
DOWNLOAD_ATTEMPTS = 2


class DownloadError(RuntimeError):
    """A user-facing, non-traceback-worthy failure."""


def clean(text: Any, limit: int | None = 300) -> str:
    """``text`` with the API key, key-like tokens and URL query strings removed, at most ``limit`` chars."""
    return redact_secrets(text, [API_KEY] if API_KEY else [], limit=limit)


def _post(path: str, body: dict[str, Any], timeout: int = 45, retries: int = 2) -> dict[str, Any]:
    """POST JSON to the images.cv API. The key goes only to https://api.images.cv; redirects are refused."""
    url = f"{API_BASE_URL}{path}"
    headers = dict(REQUEST_HEADERS)
    if API_KEY:
        if not api_key_allowed_for(url):
            raise DownloadError(f"Refusing to send the API key to {clean(url)}: it is only ever sent to "
                                f"https://{API_KEY_HOST}.")
        headers["X-API-Key"] = API_KEY
    # Retries only cover network-level failures (timeouts, connection resets), not answers from
    # the server: a 4xx answer or an unknown dataset is reported as it is.
    resp = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=timeout, allow_redirects=False)
            break
        except requests.exceptions.RequestException as exc:
            if attempt == retries:
                raise DownloadError(f"Network error calling {path}: {clean(exc)}") from None
            time.sleep(2 * (attempt + 1))  # 2s, 4s backoff

    status = resp.status_code
    content_type = resp.headers.get("Content-Type", "")
    if 300 <= status < 400:
        raise DownloadError(f"images.cv answered {path} with a redirect (HTTP {status}). It was not followed, "
                            f"so your API key was not sent anywhere else. Try again in a minute; if it keeps "
                            f"happening, please open an issue at https://github.com/images-cv/images.cv/issues")
    if status == 401:
        raise DownloadError(f"Your images.cv API key was not accepted (mistyped, revoked or deleted). "
                            f"Check it or create a new free key at {API_KEYS_URL}")
    if "application/json" not in content_type.lower():
        if status == 403:
            raise DownloadError("images.cv refused this request before it reached the API (HTTP 403, "
                                "automated-traffic protection). Wait a few minutes and try again.")
        if not resp.content.strip():
            raise DownloadError(f"{path} returned an empty answer (HTTP {status}). Try again in a minute.")
        raise DownloadError(f"{path} returned a web page or other non-JSON answer (HTTP {status}); the request "
                            f"was probably stopped before it reached the API. Try again in a minute.")
    if not resp.content.strip():
        raise DownloadError(f"{path} returned an empty answer (HTTP {status}). Try again in a minute.")
    try:
        data = resp.json()
    except ValueError:
        raise DownloadError(f"{path} returned an answer that is not valid JSON (HTTP {status}). Try again in "
                            f"a minute.") from None
    detail = clean(_server_detail(data))
    if status == 429:
        raise DownloadError(f"images.cv: {detail or 'too many requests'} (Daily limit: 25 downloads per "
                            f"account, shared by all your keys, reset at 00:00 UTC.)")
    if status == 404 and detail:
        raise DownloadError(f"images.cv: {detail} Copy the exact dataset key with 'Copy for Colab' on the "
                            f"dataset page.")
    if status != 200 or not isinstance(data, dict) or data.get("isError"):
        raise DownloadError(f"{path} failed (HTTP {status}){': ' + detail if detail else ''}.")
    return data


def fetch_metadata(slug: str) -> dict[str, Any]:
    """Best-effort dataset summary. The API does not expose license,
    description or maintainer fields, only what is actually returned."""
    answer = _post("/get_items_image_category", {"category": slug, "start_after": 0})
    try:
        count = dataset_image_count(answer)
    except ValueError as exc:
        raise DownloadError(f"/get_items_image_category returned an answer this script cannot read ({exc}). "
                            f"Try again in a minute; if it keeps happening, please open an issue at "
                            f"https://github.com/images-cv/images.cv/issues") from None
    data = answer["data"] if count else {}
    return {
        "slug": slug,
        "image_count": count,
        "categories": data.get("categories"),
        "main_category": data.get("mainCategory"),
        "data_source": data.get("dataSource"),
        "is_premium": data.get("is_premium"),
        "sample_thumbnails": data.get("data", []),
    }


def submit_download_job(slug: str, output_size: str, color_type: str, split_pct: list[int]) -> str:
    """Start a packaging job (one of the account's daily downloads); return its job id (never printed)."""
    body = {
        "output_size": output_size,
        "color_type": color_type,
        "images": [],
        "categories": [slug],
        "augmentations": [],
        "split_set": [v / 100 for v in split_pct],
        "link_id": secrets.token_hex(20),  # arbitrary unique id; format is not validated server-side
        "request_type": "CALL_FROM_SEARCH",
        "user_email": [],
        "user_id": "",
        "augmentation_percent": 30,
    }
    returned_id = (_post("/download_images", body).get("data") or {}).get("link_id")
    if not returned_id:
        raise DownloadError("/download_images did not return a job id. Try again in a minute.")
    return returned_id


def wait_for_download_url(link_id: str, timeout_seconds: int = 600, poll_interval: float = 3.0) -> str:
    """Poll /get_link until the package link is ready; return it (never printed)."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        public_url = (_post("/get_link", {"link_id": link_id}).get("data") or {}).get("public_url") or ""
        if public_url:
            if not isinstance(public_url, str) or not public_url.lower().startswith("https://"):
                raise DownloadError("/get_link returned a download link that is not https, so it was not opened.")
            return public_url
        time.sleep(poll_interval)
    raise DownloadError(
        f"Timed out after {timeout_seconds}s waiting for the dataset package to be built. "
        f"Large or first-time categories can take longer: try increasing --timeout."
    )


def example_package(slug: str, output_size: str, color_type: str, split_pct: list[int]) -> dict | None:
    """The example package for this slug and these exact options (no key needed), or None."""
    dataset = DEMO_DATASETS.get(slug)
    for package in (dataset or {}).get("packages", []):
        if (package["output_size"], package["color_type"], package["split_pct"]) == (output_size, color_type,
                                                                                      list(split_pct)):
            return {**package, "url": f"{DEMO_BASE_URL}/{package['file']}", "license": dataset["license"]}
    return None


def key_required_message(slug: str) -> str:
    dataset = DEMO_DATASETS.get(slug)
    if dataset:
        variants = " or ".join(f"--size {p['output_size']} --color {p['color_type']} --split "
                               f"{','.join(str(v / 100) for v in p['split_pct'])}" for p in dataset["packages"])
        why = (f"'{slug}' is an example dataset, but its free example package only comes as {variants}. "
               f"Use those options, or download '{slug}' with other options using a free API key.")
    else:
        why = f"'{slug}' is not one of the example datasets, so downloading it needs a free images.cv API key."
    return (f"{why} Create a key at {API_KEYS_URL} (25 dataset downloads per day per account), then set the "
            f"IMAGESCV_API_KEY environment variable (or use --ask-api-key) and run again. The example datasets "
            f"({', '.join(DEMO_DATASETS)}) with their fixed options run free without a key.")


def stream_download(url: str, dest_zip: Path, expected_sha256: str | None = None,
                    attempts: int = DOWNLOAD_ATTEMPTS, label: str = "package") -> None:
    """Download a ZIP to ``dest_zip`` via a ``.part`` file. Never sends the API key; never prints ``url``.

    The ``.part`` file becomes ``dest_zip`` only if it is a complete, readable ZIP (CRC of every entry)
    and, if given, matches ``expected_sha256``. At most ``attempts`` tries.
    """
    part = dest_zip.with_name(dest_zip.name + ".part")
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    last = ""
    for attempt in range(1, attempts + 1):
        problem = None
        try:
            resp = requests.get(url, stream=True, timeout=60, headers={"User-Agent": NOTEBOOK_USER_AGENT})
            if resp.status_code != 200:
                problem = f"the server answered HTTP {resp.status_code}"
            else:
                total = int(resp.headers.get("Content-Length") or 0)
                try:
                    from tqdm import tqdm
                    progress = tqdm(total=total or None, unit="B", unit_scale=True, desc=f"Downloading {label}")
                except ImportError:
                    progress = None
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                            if progress:
                                progress.update(len(chunk))
                if progress:
                    progress.close()
                problem = zip_archive_problem(part)
                if problem is None and expected_sha256 and sha256_file(part) != expected_sha256:
                    problem = f"its SHA-256 is {sha256_file(part)}, expected {expected_sha256}"
        except (requests.exceptions.RequestException, OSError) as exc:
            problem = f"network error ({clean(exc)})"
        if problem is None:
            part.replace(dest_zip)
            print(f"Downloaded {dest_zip.stat().st_size / (1024 * 1024):.1f} MB -> {dest_zip}")
            return
        part.unlink(missing_ok=True)
        last = clean(problem)
        if attempt < attempts:
            print(f"Download of the {label} failed ({last}); trying again ...", file=sys.stderr)
            time.sleep(3 * attempt)
    raise DownloadError(f"The downloaded {label} is not usable: {last}. Nothing was saved; try again later.")


def zip_meta(zip_path: Path) -> dict | None:
    """The package's meta.json (the shallowest one in the ZIP), or None if there is none."""
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted((n for n in zf.namelist() if PurePosixPath(n).name == "meta.json"
                        and len(PurePosixPath(n).parts) <= 2), key=lambda n: (len(PurePosixPath(n).parts), n))
        if not names:
            return None
        try:
            meta = json.loads(zf.read(names[0]).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}
    return meta if isinstance(meta, dict) else {}


def options_problem(zip_path: Path, output_size: str, color_type: str, split_pct: list[int]) -> str | None:
    """Why the package in ``zip_path`` was not built with these options, or None."""
    meta = zip_meta(zip_path)
    if meta is None:
        return None  # no meta.json: the options cannot be confirmed (reported after extraction)
    check = check_package_meta(meta, output_size=output_size, color_type=color_type, split_pct=split_pct)
    if check["mismatch"]:
        return "its meta.json does not match the requested options (" + "; ".join(check["mismatch"]) + ")"
    return None


def claim_cache_dir(path: Path) -> Path:
    """Create the cache folder (or reuse one this script created). Anything else is refused, never changed."""
    if path.is_symlink():
        raise DownloadError(f"{path} is a symbolic link, so it is not used. Remove it or choose another --output.")
    if path.exists():
        marker = path / OWNER_MARKER
        if not path.is_dir():
            raise DownloadError(f"{path} exists and is not a folder; choose another --output.")
        if marker.is_symlink() or (marker.exists() and not marker.is_file()):
            raise DownloadError(f"{marker} is not a regular file, so {path} is not used. Choose another --output.")
        if not marker.is_file() and any(path.iterdir()):
            raise DownloadError(f"{path} exists and was not created by this script, so nothing in it is changed. "
                                f"Choose another --output.")
    path.mkdir(parents=True, exist_ok=True)
    (path / OWNER_MARKER).write_text("examples/download_dataset.py cache folder\n", encoding="utf-8")
    return path


def remove_in_cache(cache: Path, *names: str) -> None:
    """Delete these entries of the cache folder (and nothing else). A symbolic link is refused."""
    for name in names:
        target = cache / name
        if target.is_symlink():
            raise DownloadError(f"{target} is a symbolic link; it was not created by this script and is not "
                                f"followed or removed. Remove it yourself and run again.")
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


def get_package(slug: str, output_dir: Path, output_size: str, color_type: str, split_pct: list[int], *,
                force: bool = False, timeout: int = 600) -> Path:
    """Get (or reuse) the verified package for ``slug`` and these options; return the extracted folder."""
    demo = example_package(slug, output_size, color_type, split_pct)
    if demo is None and not API_KEY:
        raise DownloadError(key_required_message(slug))
    if demo is not None:
        print(f"'{slug}' with these options is an example dataset: a fixed package, no account, key or API "
              f"request. {demo['images']} images (from the pinned example package). License: {demo['license']}")
    else:
        meta = fetch_metadata(slug)
        if not meta["image_count"]:
            raise DownloadError(UNKNOWN_KEY_MESSAGE.format(slug=slug))
        print(f"Dataset '{slug}': {meta['image_count']} images on images.cv (live count), "
              f"categories={meta['categories']}, premium={meta['is_premium']}")

    options = {"api": API_BASE_URL, "output_size": output_size, "color_type": color_type,
               "split_pct": list(split_pct), "augmentations": [], "augmentation_percent": 30,
               "request_type": "CALL_FROM_SEARCH"}
    cache = claim_cache_dir(output_dir / f"{safe_path_component(slug)}-{download_cache_key(slug, options)}")
    (cache / "request.json").write_text(json.dumps({"slug": slug, "options": options}, indent=2) + "\n",
                                        encoding="utf-8")
    zip_path, extract_dir = cache / "package.zip", cache / "package"
    record_path, marker = cache / "download.json", cache / ".extract-complete"
    if force:
        remove_in_cache(cache, "package.zip", "package.zip.part", "download.json", "package", ".extract-complete")

    if zip_path.is_symlink() or zip_path.exists():
        if zip_path.is_symlink() or not zip_path.is_file():
            raise DownloadError(f"{zip_path} is not a regular file; remove it and run again.")
        problem = zip_archive_problem(zip_path)
        digest = sha256_file(zip_path)
        if problem is None and demo is not None and digest != demo["sha256"]:
            problem = "it is not the pinned example package (SHA-256 differs)"
        if problem is None and demo is None:
            try:
                recorded = json.loads(record_path.read_text(encoding="utf-8")).get("sha256")
            except (OSError, ValueError, AttributeError):
                recorded = None
            if recorded != digest:
                problem = "it is not the ZIP this script downloaded for these options"
        if problem is None:
            problem = options_problem(zip_path, output_size, color_type, split_pct)
        if problem is None:
            print(f"Reusing {zip_path} (verified: complete ZIP, CRC of every entry, "
                  + ("pinned SHA-256" if demo else "same bytes as downloaded") + ", options). Use --force to "
                  "download it again.")
        else:
            print(f"The cached {zip_path.name} cannot be used: {clean(problem)}. Downloading it again.")
            remove_in_cache(cache, "package.zip", "download.json", "package", ".extract-complete")

    if not zip_path.exists():
        if demo is not None:
            stream_download(demo["url"], zip_path, expected_sha256=demo["sha256"], label="example package")
        else:
            print(f"Submitting a packaging job for '{slug}' (size={output_size}, color={color_type}, "
                  f"split={'/'.join(map(str, split_pct))}); it uses 1 of your 25 daily downloads ...")
            link_id = submit_download_job(slug, output_size, color_type, split_pct)
            print("Job accepted. Waiting for it to finish (this can take from seconds to several minutes) ...")
            stream_download(wait_for_download_url(link_id, timeout_seconds=timeout), zip_path)
        problem = options_problem(zip_path, output_size, color_type, split_pct)
        if problem:
            remove_in_cache(cache, "package.zip")
            raise DownloadError(f"The downloaded package cannot be used: {problem}. Nothing was kept.")
        record = {"slug": slug, "source": "example" if demo else "api", "sha256": sha256_file(zip_path),
                  "bytes": zip_path.stat().st_size}
        if demo:
            record["file"] = demo["file"]
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print("Checked: ZIP structure, the CRC of every file, "
              + ("the pinned SHA-256 of the example package" if demo else
                 "the options in meta.json (the API does not return an independent checksum)") + ".")

    digest = sha256_file(zip_path)
    if (marker.is_file() and not marker.is_symlink() and extract_dir.is_dir() and not extract_dir.is_symlink()
            and marker.read_text(encoding="utf-8").strip() == digest):
        print(f"{extract_dir} was extracted from this exact ZIP; reusing it.")
    else:
        remove_in_cache(cache, ".extract-complete", "package")
        files = safe_extract_zip(zip_path, extract_dir)
        marker.write_text(digest + "\n", encoding="utf-8")
        print(f"Extracted {len(files)} files ({sum(p.stat().st_size for p in files) / (1024 * 1024):.1f} MB) "
              f"-> {extract_dir}")
    return extract_dir


def inspect_package(dataset_dir: Path) -> dict[str, bool]:
    """Report which known package capabilities are present. Never treat a
    missing capability as an error: most packages today are images-only."""
    roots = [p for p in dataset_dir.glob("*")]
    pkg_root = roots[0] if len(roots) == 1 and roots[0].is_dir() else dataset_dir

    meta_path = pkg_root / "meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    data_dir = pkg_root / "data"
    has_images = any(data_dir.rglob("*.jpg")) or any(data_dir.rglob("*.jpeg")) or any(data_dir.rglob("*.png"))
    has_labels = any((data_dir / split).is_dir() and any((data_dir / split).iterdir())
                     for split in ("train", "val", "test") if (data_dir / split).is_dir())

    capabilities = {
        "Images": has_images,
        "Labels (class folders)": has_labels,
        "Bounding boxes": (pkg_root / "bboxes").is_dir(),
        "Masks": (pkg_root / "masks").is_dir(),
        "COCO": (pkg_root / "coco").is_dir(),
        "YOLO detection": (pkg_root / "yolo" / "detection").is_dir() or (pkg_root / "yolo" / "labels").is_dir(),
        "YOLO segmentation": (pkg_root / "yolo" / "segmentation").is_dir(),
        "index.csv": (pkg_root / "index.csv").is_file(),
    }

    print("\nPackage capability summary:")
    print(f"{'Capability':<24} Available")
    for name, available in capabilities.items():
        print(f"{name:<24} {'Yes' if available else 'No'}")

    if meta:
        print(f"\nmeta.json: {meta.get('amount_of_images')} images, "
              f"labels={meta.get('labels')}, split={meta.get('split')}")
    else:
        print("\nNo meta.json in this package: size, color and split could not be confirmed.")
    return capabilities


def parse_split(text: str) -> list[int]:
    """'0.7,0.15,0.15' -> [70, 15, 15], within the bounds of the images.cv download form."""
    try:
        ratios = [float(x) for x in text.split(",")]
    except ValueError:
        raise DownloadError(f"--split must be three numbers such as 0.7,0.15,0.15, got {text!r}") from None
    if len(ratios) != 3 or not all(math.isfinite(r) for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise DownloadError(f"--split must be three ratios summing to 1.0, got {text!r}")
    pct = [round(r * 100) for r in ratios]
    if any(abs(r * 100 - p) > 1e-6 for r, p in zip(ratios, pct)):
        raise DownloadError(f"--split must use whole percentages (for example 0.7,0.15,0.15), got {text!r}")
    try:
        train, val, test = validate_split_percentages(pct[0], pct[1])
    except ValueError as exc:
        raise DownloadError(f"--split: {exc}") from None
    return [train, val, test]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                        help="Dataset key, e.g. 'puffin' (copy it with 'Copy for Colab' on the dataset page)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: ./datasets/<dataset>)")
    parser.add_argument("--size", default="size_128", choices=sorted(VALID_SIZES),
                        help="Image resize option (default: size_128)")
    parser.add_argument("--color", default="color", choices=("color", "gray"))
    parser.add_argument("--split", default="0.7,0.15,0.15",
                        help="train,val,test ratios summing to 1.0 (default: 0.7,0.15,0.15)")
    parser.add_argument("--force", action="store_true",
                        help="Download again even if a verified package for these options is cached")
    parser.add_argument("--metadata-only", action="store_true",
                        help="Only fetch and print the dataset's catalog summary (no key needed); do not download")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Max seconds to wait for the packaging job (default: 600)")
    parser.add_argument("--ask-api-key", action="store_true",
                        help="Type your free images.cv API key at a hidden prompt instead of setting "
                             "IMAGESCV_API_KEY")
    parser.add_argument("--api-key", default=None,
                        help="Your free images.cv API key. Not recommended: a key on the command line can end "
                             "up in your shell history and the process list. Prefer the IMAGESCV_API_KEY "
                             f"environment variable or --ask-api-key. Create a key at {API_KEYS_URL}")
    args = parser.parse_args()

    global API_KEY
    if args.api_key:
        print("warning: a key passed with --api-key can end up in your shell history and the process list. "
              "Prefer the IMAGESCV_API_KEY environment variable or --ask-api-key.", file=sys.stderr)
        API_KEY = args.api_key.strip() or None
    elif args.ask_api_key:
        API_KEY = getpass.getpass("images.cv API key (input hidden): ").strip() or None
    else:
        API_KEY = os.environ.get("IMAGESCV_API_KEY", "").strip() or None

    slug = args.dataset.strip()
    output_dir = Path(args.output) if args.output else Path("datasets") / safe_path_component(slug)
    try:
        if not slug:
            raise DownloadError("--dataset is empty. Use a dataset key such as puffin.")
        if args.metadata_only:
            meta = fetch_metadata(slug)
            if not meta["image_count"]:
                raise DownloadError(UNKNOWN_KEY_MESSAGE.format(slug=slug))
            print(f"Dataset '{slug}': {meta['image_count']} images (live catalog), "
                  f"categories={meta['categories']}, premium={meta['is_premium']}")
            return 0
        split_pct = parse_split(args.split)
        extract_dir = get_package(slug, output_dir, args.size, args.color, split_pct,
                                  force=args.force, timeout=args.timeout)
        inspect_package(extract_dir)
    except (DownloadError, UnsafeArchiveError, OSError, zipfile.BadZipFile) as exc:
        print(f"error: {clean(exc, limit=2000)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
