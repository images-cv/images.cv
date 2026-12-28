"""Shared helpers for the images.cv notebook library.

This file uses the Python standard library only, so a notebook can fetch it
as a single file into a fresh Colab runtime and import it without installing
anything. Notebooks load it through a short bootstrap cell that pins a git
ref and the SHA-256 of this file, so a notebook always runs the exact helper
code it was tested with.

If you change this file, update ``HELPER_SHA256`` in every notebook that
loads it. ``tools/validate_repo.py`` (run in CI) fails when a pin is stale.

Contents:

* Safe ZIP extraction: resolved-path containment, rejection of absolute,
  escaping, symlink, special, encrypted and duplicate entries, and limits on
  entry count, total size, entry size and compression ratio.
* Option-keyed download cache: a cache directory name derived from the
  dataset slug plus every effective download option, and a check of the
  package's ``meta.json`` against the options that were requested.
* Validated ZIP downloads: a download is written to a ``.part`` file and
  becomes the real file only after it is a complete, readable ZIP (an HTML
  error page served with HTTP 200, a short or a corrupted file is rejected),
  with a bounded number of attempts; a cached ZIP is checked the same way
  before it is reused.
* Example datasets and API keys: a short allowlist of example packages
  (fixed files on images.cv with pinned SHA-256s) that need no account,
  key or API request; any other dataset is requested from the images.cv API
  with the free API key from Colab Secrets (``IMAGESCV_API_KEY``) or the
  environment. Requests identify themselves with ``NOTEBOOK_USER_AGENT``.
* Credentials: the API key is only sent to ``https://api.images.cv``, API
  calls never follow a redirect, the package ZIP download never carries the
  key, and every error message goes through ``redact_secrets`` (the key,
  key-like tokens and the query string of any URL are removed). Errors
  that could involve a link or the key are raised without the original
  exception chained to them, so a full traceback shows only the redacted text.
* Split validation: whole-number train/val percentages within the same
  bounds as the images.cv download form, and deterministic hash-ordered
  stratified splitting for data that has no split folders.
* SHA-256 helpers: file hashing, verification and CSV manifests.
* ImageFolder indexing for user-supplied packages, including images.cv
  download packages (``images.cv_<id>/data/<split>/<label>/``).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable

__version__ = "0.3.1"

# Every request these notebooks make says what it is. No browser-like headers.
NOTEBOOK_USER_AGENT = "imagescv-notebooks/0.3.1 (+https://github.com/images-cv/images.cv)"

# ---------------------------------------------------------------------------
# Safe ZIP extraction
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Option-keyed download cache
# ---------------------------------------------------------------------------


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


def download_cache_dir(base_dir, slug: str, options: dict) -> Path:
    """Cache folder for one slug + option set, e.g. ``base/pug-1a2b3c4d5e6f7a8b``."""
    return Path(base_dir) / f"{safe_path_component(slug.strip())}-{download_cache_key(slug, options)}"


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


# ---------------------------------------------------------------------------
# Split validation and deterministic splitting
# ---------------------------------------------------------------------------

SPLITS = ("train", "val", "test")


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


def stratified_hash_split(items: list[dict], train_pct: int, val_pct: int, *,
                          key: str = "sha256", label: str = "class") -> dict:
    """Assign train/val/test per class, ordered by a hash of ``item[key]``.

    Deterministic and independent of file order or random-number versions.
    Each class is cut at exact counts; a class with at least three items
    gets at least one image in every split with a non-zero percentage.
    Returns ``{item[key]: split}``; remove duplicate keys first (see
    ``find_duplicate_groups``).
    """
    train_pct, val_pct, test_pct = validate_split_percentages(train_pct, val_pct)
    by_class: dict = {}
    for item in items:
        by_class.setdefault(item[label], []).append(item)
    assignment = {}
    for cls in sorted(by_class):
        group = sorted(by_class[cls],
                       key=lambda it: hashlib.sha256(str(it[key]).encode("utf-8")).hexdigest())
        n = len(group)
        n_val = round(n * val_pct / 100)
        n_test = round(n * test_pct / 100)
        if n >= 3:
            n_val = max(n_val, 1 if val_pct else 0)
            n_test = max(n_test, 1 if test_pct else 0)
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"class {cls!r} has only {n} item(s); not enough to split")
        for i, item in enumerate(group):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            assignment[item[key]] = split
    return assignment


# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# SHA-256 helpers and manifests
# ---------------------------------------------------------------------------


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


def verify_sha256(path, expected: str, what: str | None = None) -> str:
    """Raise ValueError unless ``path`` hashes to ``expected``; return the hash."""
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {what or path}: expected {expected}, got {actual}. "
            f"The file is incomplete, corrupted or a different version."
        )
    return actual


class InvalidArchiveError(ValueError):
    """Raised when a downloaded or cached file is not a complete, readable ZIP archive."""


_HTML_STARTS = (b"<!doctype", b"<html", b"<head", b"<body", b"<?xml", b"<!--")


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


def download_file(url: str, dest, expected_sha256: str | None = None, *, timeout: int = 60,
                  user_agent: str = NOTEBOOK_USER_AGENT,
                  label: str | None = None,
                  validate: Callable[[Path], str | None] | None = None) -> Path:
    """Download ``url`` to ``dest`` via a ``.part`` file, verifying SHA-256 if given.

    The ``.part`` file becomes ``dest`` only after the whole body arrived (as
    many bytes as the server announced), the SHA-256 matches (if given) and
    ``validate(part_path)`` (if given) returned None. Anything else deletes
    the ``.part`` file and raises, so a later run can never mistake an
    interrupted, wrong or error-page download for a complete one. Only
    ``label`` (or the URL without its query string) is printed, never a
    redirect target. The request carries the User-Agent only, never an API key.
    """
    import http.client
    import urllib.error
    import urllib.request

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    label = redact_secrets(label or url)
    retry = "Check that this runtime has internet access, wait a minute, then run the cell again."
    # Every error below is raised "from None": the original exception (and its traceback, which a
    # notebook shows in full) can carry the signed link, so only the redacted message is kept.
    try:
        request = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(request, timeout=timeout) as resp, open(part, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done, next_report = 0, 0.25
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    print(f"  {label}: {done / 1e6:.1f} / {total / 1e6:.1f} MB")
                    next_report += 0.25
        if total and done != total:
            raise http.client.IncompleteRead(b"", total - done)
    except urllib.error.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {label}: the server answered HTTP {exc.code} "
                           f"({redact_secrets(exc.reason, limit=200)}). {retry}") from None
    except http.client.IncompleteRead as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {label}: the download was interrupted (incomplete, "
                           f"{exc.expected} byte(s) missing). {retry}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {label}: {redact_secrets(exc, limit=300)}. {retry}") from None
    try:
        if expected_sha256:
            verify_sha256(part, expected_sha256, what=label)
        problem = validate(part) if validate is not None else None
        if problem:
            raise InvalidArchiveError(f"The download of {label} was rejected: {problem}.")
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    return dest


def download_zip(url: str, dest, expected_sha256: str | None = None, *, attempts: int = 2,
                 retry_wait: float = 3.0, timeout: int = 60, label: str | None = None,
                 help_hint: str = "") -> Path:
    """Download a ZIP to ``dest``; it is kept only if it is a complete, readable ZIP.

    Each attempt goes through ``download_file`` with ``zip_archive_problem`` as
    the check, so an HTML page served with HTTP 200, a short body, a truncated
    or CRC-corrupted archive (or a SHA-256 mismatch, if ``expected_sha256`` is
    given) never reaches ``dest``. At most ``attempts`` requests are made,
    ``retry_wait``, then twice that, ... seconds apart. ``help_hint`` is added
    to the final error, for example where to get the file by hand.
    """
    if not isinstance(attempts, int) or attempts < 1:
        raise ValueError(f"attempts must be a whole number >= 1, got {attempts!r}")
    label = redact_secrets(label or url)
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return download_file(url, dest, expected_sha256, timeout=timeout, label=label,
                                 validate=zip_archive_problem)
        except (RuntimeError, ValueError) as exc:
            last = exc
            if attempt < attempts:
                print(f"  {label}: attempt {attempt} of {attempts} failed ({redact_secrets(exc)}) Trying again ...")
                time.sleep(retry_wait * attempt)
    raise RuntimeError(
        f"Could not get a valid ZIP for {label} after {attempts} attempt{'s' if attempts != 1 else ''}. "
        f"Last problem: {redact_secrets(last)} "
        f"Nothing was saved, so the next run starts clean: wait a minute and run the cell again."
        + (f" {help_hint}" if help_hint else "")
    ) from None  # the redacted text of the last problem is in the message; its chain could hold the link


def cached_zip(url: str, dest, expected_sha256: str | None = None, *, attempts: int = 2,
               retry_wait: float = 3.0, timeout: int = 60, label: str | None = None,
               help_hint: str = "") -> tuple[Path, str]:
    """Reuse ``dest`` if it is a complete, readable ZIP, otherwise (re)download it.

    Returns ``(dest, how)`` with ``how`` one of ``"reused"``, ``"downloaded"``
    or ``"replaced"``. A cached file that fails ``zip_archive_problem`` (or the
    SHA-256, if given) is deleted and downloaded again. Only ``dest`` itself,
    the file this function writes, is ever deleted; anything at that path
    that is not a regular file is refused.
    """
    dest = Path(dest)
    label = label or dest.name
    if dest.is_symlink() or (dest.exists() and not dest.is_file()):
        raise RuntimeError(f"{dest} exists but is not a regular file, so it will not be replaced. "
                           f"Move it away or choose another folder, then run the cell again.")
    how = "downloaded"
    if dest.is_file():
        problem = zip_archive_problem(dest)
        if problem is None and expected_sha256 and sha256_file(dest) != expected_sha256.lower():
            problem = "its SHA-256 differs from the expected value"
        if problem is None:
            return dest, "reused"
        print(f"The cached {label} is not a usable ZIP ({problem}). Deleting that file and "
              f"downloading it again.")
        dest.unlink()
        how = "replaced"
    download_zip(url, dest, expected_sha256, attempts=attempts, retry_wait=retry_wait,
                 timeout=timeout, label=label, help_hint=help_hint)
    return dest, how


# ---------------------------------------------------------------------------
# Example datasets (no key) and the images.cv API (free API key)
# ---------------------------------------------------------------------------

API_BASE_URL = "https://api.images.cv"
API_KEY_HOST = "api.images.cv"  # the only host the API key is ever sent to (over HTTPS)
PACKAGE_URL_SCHEMES = ("https",)  # a package download link from /get_link must use one of these
API_KEY_NAME = "IMAGESCV_API_KEY"
API_KEYS_URL = "https://images.cv/dashboard/api-keys"
DAILY_DOWNLOADS_PER_USER = 25
FREE_USE_SENTENCE = ("Run the example datasets for free without an images.cv account or API key. "
                     "Download other datasets using a free API key.")
DEMO_BASE_URL = "https://images.cv/samples/notebooks"
# For testing only: serve the example files from somewhere else (a local server or a file:// folder).
# The SHA-256 pins below still apply, so a different file is always rejected.
DEMO_BASE_URL_ENV = "IMAGESCV_NB_DEMO_BASE_URL"

# The example datasets: packages built once by the images.cv API and published as fixed files, so they
# need no account or key. A dataset counts as an example only with exactly the options listed here.
# (The Cat sample used by notebooks 02, 03 and 07 is another fixed file, pinned in those notebooks.)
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


class ApiKeyRequiredError(RuntimeError):
    """Raised when a dataset that is not an example is requested without an API key."""


class UnknownDatasetError(ValueError):
    """Raised when images.cv has no images for a dataset key (often the end of a page address)."""


class ImagesCvApiError(RuntimeError):
    """Raised when the images.cv API refuses or fails a request. ``status`` is the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def demo_options_text(package: dict) -> str:
    """Human-readable options of an example package, e.g. ``size_128, color, split 70/15/15``."""
    train, val, test = package["split_pct"]
    return f"{package['output_size']}, {package['color_type']}, split {train}/{val}/{test}"


def demo_package(slug: str, *, output_size: str, color_type: str, split_pct) -> dict | None:
    """The example package for ``slug`` with exactly these options, or None.

    The returned dict is the ``DEMO_DATASETS`` entry plus ``slug``, ``url``, ``page`` and
    ``license``. The base URL can be changed with the ``IMAGESCV_NB_DEMO_BASE_URL``
    environment variable (for testing; the SHA-256 pin is unchanged).
    """
    dataset = DEMO_DATASETS.get(slug.strip()) if isinstance(slug, str) else None
    if dataset is None:
        return None
    wanted = [int(v) for v in split_pct]
    base = (os.environ.get(DEMO_BASE_URL_ENV) or DEMO_BASE_URL).rstrip("/")
    for package in dataset["packages"]:
        if (package["output_size"], package["color_type"], package["split_pct"]) == (output_size, color_type, wanted):
            return {**package, "slug": slug.strip(), "url": f"{base}/{package['file']}",
                    "page": dataset["page"], "license": dataset["license"]}
    return None


def read_api_key(name: str = API_KEY_NAME) -> tuple[str | None, str]:
    """Find the free images.cv API key; return ``(key, where)``. The key is never printed.

    Looks in Colab Secrets first, then in the environment variable of the same name.
    ``where`` is ``"colab_secret"`` or ``"environment"`` when a key was found, otherwise why
    not: ``"colab_secret_missing"``, ``"colab_access_not_granted"``, ``"colab_secret_empty"``,
    ``"colab_secret_error"`` (in Colab) or ``"not_set"`` (outside Colab).
    """
    status = "not_set"
    try:
        from google.colab import userdata
    except Exception:  # not running in Colab (or a Colab without Secrets)
        userdata = None
    if userdata is not None:
        try:
            value = userdata.get(name)
        except Exception as exc:  # the exception classes differ between Colab versions: match by name
            kind = type(exc).__name__
            if kind == "SecretNotFoundError":
                status = "colab_secret_missing"
            elif kind == "NotebookAccessError":
                status = "colab_access_not_granted"
            else:
                status = "colab_secret_error"
        else:
            value = (value or "").strip()
            if value:
                return value, "colab_secret"
            status = "colab_secret_empty"
    value = os.environ.get(name, "").strip()
    if value:
        return value, "environment"
    return None, status


def api_key_help(slug: str | None = None, status: str = "not_set") -> str:
    """The message shown when a dataset needs the free API key and none was found."""
    slug = slug.strip() if isinstance(slug, str) else slug
    dataset = DEMO_DATASETS.get(slug) if slug else None
    if dataset is not None:
        variants = " or ".join(demo_options_text(p) for p in dataset["packages"])
        why = (f"'{slug}' is an example dataset, but its free example package only comes as {variants}. "
               f"Set the options back to that, or download '{slug}' with other options using a free API key.")
    elif slug:
        why = f"'{slug}' is not one of the example datasets, so downloading it needs a free images.cv API key."
    else:
        why = "This download needs a free images.cv API key."
    examples = ", ".join(DEMO_DATASETS)
    lines = [why, "", f"{FREE_USE_SENTENCE} The example datasets are the defaults these notebooks open "
                      f"with ({examples}).", ""]
    if status == "colab_access_not_granted":
        lines += [f"Colab Secrets has {API_KEY_NAME}, but this notebook was not given access to it. Click the key "
                  f"icon (Secrets) in the left sidebar, switch on 'Notebook access' for {API_KEY_NAME}, then run "
                  f"this cell again."]
    elif status == "colab_secret_empty":
        lines += [f"The Colab secret {API_KEY_NAME} is empty. Click the key icon (Secrets) in the left sidebar, "
                  f"paste your key as its value, then run this cell again. Get a free key at {API_KEYS_URL}"]
    else:
        if status == "colab_secret_error":
            lines += [f"Colab Secrets could not be read just now. If you already added {API_KEY_NAME}, run this "
                      f"cell again. Otherwise:", ""]
        lines += [
            "Get your free key (about a minute):",
            f"  1. Sign in to images.cv (free) and create a key at {API_KEYS_URL}",
            f"     ({DAILY_DOWNLOADS_PER_USER} dataset downloads per day).",
            f"  2. In Colab: click the key icon (Secrets) in the left sidebar, choose 'Add new secret', name it "
            f"{API_KEY_NAME}, paste the key as the value and switch on 'Notebook access'.",
            f"     Outside Colab: set the environment variable {API_KEY_NAME} to the key and restart the kernel.",
            "  3. Run this cell again.",
        ]
    return "\n".join(lines)


def require_api_key(slug: str | None = None, *, name: str = API_KEY_NAME) -> str:
    """Return the API key (see ``read_api_key``) or raise ``ApiKeyRequiredError`` with ``api_key_help``."""
    key, where = read_api_key(name)
    if key:
        return key
    raise ApiKeyRequiredError(api_key_help(slug, where))


def api_headers(api_key: str | None = None) -> dict:
    """Request headers: JSON, the notebooks' own User-Agent and, if given, the API key."""
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "User-Agent": NOTEBOOK_USER_AGENT}
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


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


def api_error_message(path: str, status: int | None, raw: bytes, content_type: str = "", *,
                      retry_after: str | None = None) -> str:
    """A plain, bounded explanation of a failed images.cv API call.

    Only the server's ``error`` or ``message`` text is used (redacted, at most 300 characters),
    never the raw JSON or HTML body.
    """
    server = ""
    if "json" in (content_type or "").lower():
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            data = None
        server = _server_detail(data)
    head = raw[:512].lstrip().lower()
    is_page = not server and (head.startswith(_HTML_STARTS) or b"<html" in head)
    later = " Wait a minute and run the cell again."
    if status is not None and 300 <= status < 400:
        return (f"images.cv answered {path} with a redirect (HTTP {status}). It was not followed, so your "
                f"API key was not sent anywhere else.{later} If it keeps happening, please open an issue at "
                f"https://github.com/images-cv/images.cv/issues")
    if status == 401:
        return (f"Your images.cv API key was not accepted (it may be mistyped, revoked or deleted). Check it, "
                f"or create a new free key at {API_KEYS_URL}, update the {API_KEY_NAME} secret and run the "
                f"cell again.")
    if status == 403:
        if is_page or not server:
            return ("images.cv refused this request before it reached the API (HTTP 403, automated-traffic "
                    "protection). Wait a few minutes and run the cell again. If it keeps happening, please "
                    "open an issue at https://github.com/images-cv/images.cv/issues")
        return f"images.cv refused {path} (HTTP 403): {server}"
    if status == 429:
        if "daily" in server.lower():
            return (f"images.cv: {server} The daily limit is per images.cv account and shared by all your "
                    f"API keys. The example datasets still work without a key.")
        wait = f" Wait about {retry_after} seconds" if retry_after else " Wait a minute"
        return f"images.cv is limiting requests: {server or 'too many requests'}.{wait} and run the cell again."
    if status == 404 and server:
        server = server.replace(" Use imagescv.search() to find the exact name.", "")
        return (f"images.cv: {server} Copy the exact dataset key with 'Copy for Colab' on the dataset page "
                f"(it is not always the end of the page URL).")
    if status == 503:
        return f"images.cv is busy right now{': ' + server if server else ''}.{later}"
    if is_page:
        return (f"{path} returned a web page instead of JSON (HTTP {status}); the request was probably "
                f"stopped before it reached the API.{later}")
    if status is not None and 200 <= status < 300:
        if not raw.strip():
            return f"{path} returned an empty answer (HTTP {status}).{later}"
        return f"{path} returned an answer that is not JSON (HTTP {status}).{later}"
    return f"{path} failed (HTTP {status}){': ' + server if server else ''}.{later}"


def _api_open(request, timeout):
    """Open an API request without following redirects: a 3xx answer raises ``HTTPError``."""
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)


def api_post(path: str, body: dict, *, api_key: str | None = None, timeout: int = 60, retries: int = 2,
             base_url: str | None = None) -> dict:
    """POST JSON to the images.cv API and return the decoded answer.

    Sends ``api_headers()`` plus, if given, the API key, which is only ever sent to
    ``https://api.images.cv`` (``api_key_allowed_for``) and never on a redirect: redirects are
    not followed. Network failures are retried ``retries`` times; an HTTP error is not retried
    and raises ``ImagesCvApiError`` with ``api_error_message``. Every message is redacted.
    """
    import http.client
    import urllib.error
    import urllib.request

    url = f"{(base_url or API_BASE_URL).rstrip('/')}{path}"
    if api_key and not api_key_allowed_for(url):
        raise ValueError(f"Refusing to send the images.cv API key to {redact_secrets(url, [api_key])}: "
                         f"it is only ever sent to https://{API_KEY_HOST}.")
    secrets = [api_key] if api_key else []
    data = json.dumps(body).encode("utf-8")
    raw, content_type, status = b"", "", None
    later = " Wait a minute and run the cell again."
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=data, headers=api_headers(), method="POST")
        if api_key:
            request.add_unredirected_header("X-API-Key", api_key)
        try:
            with _api_open(request, timeout) as resp:
                raw, content_type, status = resp.read(), resp.headers.get("Content-Type", ""), resp.status
            break
        except urllib.error.HTTPError as exc:
            try:
                error_body = exc.read() or b""
            except Exception:
                error_body = b""
            headers = exc.headers or {}
            message = api_error_message(path, exc.code, error_body, headers.get("Content-Type", ""),
                                        retry_after=headers.get("Retry-After"))
            raise ImagesCvApiError(redact_secrets(message, secrets), status=exc.code) from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if attempt == retries:
                raise ImagesCvApiError(f"Network error calling {path}: {redact_secrets(exc, secrets, limit=300)}. "
                                       f"Check that this runtime has internet access, then run the cell "
                                       f"again.") from None
            time.sleep(2 * (attempt + 1))
    if "application/json" not in content_type.lower():
        raise ImagesCvApiError(redact_secrets(api_error_message(path, status, raw, content_type), secrets),
                               status=status)
    if not raw.strip():
        raise ImagesCvApiError(f"{path} returned an empty answer (HTTP {status}).{later}", status=status)
    try:
        answer = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise ImagesCvApiError(f"{path} returned an answer that is not valid JSON (HTTP {status}).{later}",
                               status=status) from None
    if not isinstance(answer, dict):
        raise ImagesCvApiError(f"{path} returned an answer this notebook cannot read (not a JSON object, "
                               f"HTTP {status}).{later}", status=status)
    if answer.get("isError"):
        detail = redact_secrets(_server_detail(answer), secrets)
        raise ImagesCvApiError(f"{path} returned an error{': ' + detail if detail else ' without details'}."
                               f"{later}", status=status)
    return answer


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


def get_dataset_metadata(slug: str, *, api_key: str | None = None) -> dict:
    """The dataset preview from ``/get_items_image_category`` (``sumCounter`` is the image count).

    Works without a key; the notebooks call it only after the key was found and send it along
    (an invalid key then stops here with HTTP 401). Raises ``UnknownDatasetError`` with
    ``UNKNOWN_KEY_MESSAGE`` when images.cv has no images for ``slug``, so a wrong dataset key stops
    here instead of producing an empty package, and ``ImagesCvApiError`` with a plain message for an
    empty, non-JSON or unreadable answer. Example datasets need no call at all: their image counts are
    pinned in ``DEMO_DATASETS``.
    """
    answer = api_post("/get_items_image_category", {"category": slug, "start_after": 0}, api_key=api_key)
    try:
        count = dataset_image_count(answer)
    except ValueError as exc:
        raise ImagesCvApiError(f"/get_items_image_category returned an answer this notebook cannot read "
                               f"({exc}). Wait a minute and run the cell again. If it keeps happening, please "
                               f"open an issue at https://github.com/images-cv/images.cv/issues") from None
    if not count:
        raise UnknownDatasetError(UNKNOWN_KEY_MESSAGE.format(slug=slug))
    return {**answer["data"], "sumCounter": count}


def request_package_url(slug: str, *, output_size: str, color_type: str, split_pct, api_key: str,
                        timeout_seconds: int = 600, poll_seconds: float = 3.0) -> str:
    """Have the images.cv API build a package and return its download link (never printed).

    The same calls the imagescv Python library makes: ``/download_images`` starts the job (one
    of the key's daily downloads), ``/get_link`` is polled until the ZIP is ready. A link that is
    not ``https`` (``PACKAGE_URL_SCHEMES``) is refused. The link is later downloaded without the key.
    """
    if not api_key:
        raise ApiKeyRequiredError(api_key_help(slug))
    train, val, test = [int(v) for v in split_pct]
    body = {"output_size": output_size, "color_type": color_type, "images": [], "categories": [slug],
            "augmentations": [], "split_set": [train / 100, val / 100, test / 100],
            "link_id": os.urandom(20).hex(), "request_type": "CALL_FROM_SEARCH",
            "user_email": [], "user_id": "", "augmentation_percent": 30}
    link_id = (api_post("/download_images", body, api_key=api_key).get("data") or {}).get("link_id")
    if not link_id:
        raise ImagesCvApiError("/download_images did not return a job id. Wait a minute and run the cell again.")
    deadline = time.monotonic() + timeout_seconds
    while True:
        time.sleep(poll_seconds)
        answer = api_post("/get_link", {"link_id": link_id}, api_key=api_key)
        url = (answer.get("data") or {}).get("public_url") or ""
        if url:
            if not isinstance(url, str) or url.split(":", 1)[0].lower() not in PACKAGE_URL_SCHEMES:
                raise ImagesCvApiError("/get_link returned a download link that is not https, so it was not "
                                       "opened. Wait a minute and run the cell again.")
            return url
        if time.monotonic() > deadline:
            raise ImagesCvApiError(f"Timed out after {timeout_seconds}s waiting for the {slug!r} package. "
                                   f"Large datasets take longer: raise DOWNLOAD_TIMEOUT_SECONDS and run again.")


def get_dataset_zip(slug: str, dest, *, output_size: str, color_type: str, split_pct,
                    api_key: str | None = None, timeout_seconds: int = 600, help_hint: str = "") -> dict:
    """Put the package ZIP for ``slug`` and these options at ``dest``; return where it came from.

    An example dataset (``demo_package``) comes from its fixed file: no account or key, and the
    file must match its pinned SHA-256 (a valid cached copy is reused). Any other dataset needs
    ``api_key`` (``require_api_key``); it is built by the API and downloaded, and a complete,
    readable ZIP already at ``dest`` is reused. Every ZIP is checked with ``zip_archive_problem``.
    The returned record never contains the key or a download link.
    """
    demo = demo_package(slug, output_size=output_size, color_type=color_type, split_pct=split_pct)
    if demo is not None:
        _, how = cached_zip(demo["url"], dest, demo["sha256"], label=f"{slug} example package ({demo['file']})",
                            help_hint=help_hint)
        return {"source": "example", "url": demo["url"], "sha256": demo["sha256"], "how": how,
                "images": demo["images"], "page": demo["page"], "license": demo["license"]}
    if not api_key:
        raise ApiKeyRequiredError(api_key_help(slug))
    dest = Path(dest)
    if dest.is_symlink() or (dest.exists() and not dest.is_file()):
        raise RuntimeError(f"{dest} exists but is not a regular file, so it will not be replaced. "
                           f"Move it away or choose another folder, then run the cell again.")
    if dest.is_file():
        problem = zip_archive_problem(dest)
        if problem is None:
            return {"source": "api", "how": "reused"}
        print(f"The cached {slug} package is not a usable ZIP ({problem}). Deleting that file and "
              f"downloading it again.")
        dest.unlink()
    print(f"{slug}: asking images.cv to build the package (uses 1 of your {DAILY_DOWNLOADS_PER_USER} "
          f"daily downloads) ...")
    url = request_package_url(slug, output_size=output_size, color_type=color_type, split_pct=split_pct,
                              api_key=api_key, timeout_seconds=timeout_seconds)
    download_zip(url, dest, label=f"{slug} package", help_hint=help_hint)
    return {"source": "api", "how": "downloaded"}


def write_manifest_csv(path, rows: Iterable[dict], fieldnames: list[str] | None = None) -> Path:
    """Write rows to a UTF-8 CSV manifest (LF line endings, stable column order)."""
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            fieldnames.extend(k for k in row if k not in fieldnames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_manifest_csv(path) -> list[dict]:
    """Read a CSV manifest written by ``write_manifest_csv``."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def verify_manifest(rows: Iterable[dict], root, *, path_field: str = "path",
                    sha_field: str = "sha256") -> list[str]:
    """Check every manifest row's file exists under ``root`` with the recorded hash."""
    root = Path(root).resolve()
    problems = []
    for row in rows:
        rel = row[path_field]
        if zip_member_name_problem(rel):
            problems.append(f"{rel}: unsafe relative path in manifest")
            continue
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            problems.append(f"{rel}: resolves outside {root}")
        elif not path.is_file():
            problems.append(f"{rel}: missing")
        elif sha256_file(path) != row[sha_field].lower():
            problems.append(f"{rel}: SHA-256 does not match the manifest")
    return problems


# ---------------------------------------------------------------------------
# ImageFolder indexing for user-supplied data
# ---------------------------------------------------------------------------

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def _is_junk(path: Path) -> bool:
    return path.name.startswith(".") or path.name == "__MACOSX"


def _subdirs(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_dir() and not _is_junk(p))


def _images_under(path: Path) -> list[Path]:
    found = []
    for p in sorted(path.rglob("*")):
        rel_parts = p.relative_to(path).parts
        if any(part.startswith(".") or part == "__MACOSX" for part in rel_parts):
            continue
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            found.append(p)
    return found


def find_split_root(root, max_depth: int = 4) -> Path | None:
    """Shallowest folder under ``root`` that contains train/val/test folders."""
    level = [Path(root)]
    for _ in range(max_depth + 1):
        hits = [d for d in level if any(s.name.lower() in SPLIT_ALIASES for s in _subdirs(d))]
        if len(hits) > 1:
            raise ValueError(f"Found more than one folder with split sub-folders: {hits}")
        if hits:
            return hits[0]
        level = [s for d in level for s in _subdirs(d)]
    return None


def index_image_folder(root) -> dict:
    """Index a classification package laid out as class folders.

    Supported layouts (hidden files and ``__MACOSX`` are ignored):

    * ``<split>/<class>/<image>`` at any depth up to 4, e.g. an images.cv
      package ``images.cv_<id>/data/train/<label>/<file>.jpg``.
      ``valid`` and ``validation`` count as ``val``.
    * ``<class>/<image>`` (no split folders), after unwrapping single
      wrapper folders. Items then get ``split = None``.

    Returns ``{"layout", "data_root", "items", "ignored"}``; each item is
    ``{"path", "relpath", "class", "split"}``.
    """
    root = Path(root)
    items, ignored = [], []
    split_root = find_split_root(root)
    if split_root is not None:
        for split_dir in _subdirs(split_root):
            split = SPLIT_ALIASES.get(split_dir.name.lower())
            if split is None:
                ignored.append(str(split_dir.relative_to(root)))
                continue
            for stray in sorted(split_dir.iterdir()):
                if stray.is_file() and not _is_junk(stray):
                    ignored.append(str(stray.relative_to(root)))
            for class_dir in _subdirs(split_dir):
                for img in _images_under(class_dir):
                    items.append({"path": img, "relpath": img.relative_to(root).as_posix(),
                                  "class": class_dir.name, "split": split})
        return {"layout": "split/class", "data_root": split_root, "items": items, "ignored": ignored}

    def direct_images(folder: Path) -> list[Path]:
        return [p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not _is_junk(p)]

    # Unwrap single wrapper folders, but stop at a folder whose only
    # sub-folder holds images directly: that sub-folder is a class.
    data_root = root
    while True:
        subdirs = _subdirs(data_root)
        if len(subdirs) == 1 and not direct_images(data_root) and not direct_images(subdirs[0]):
            data_root = subdirs[0]
            continue
        break
    for stray in direct_images(data_root):
        ignored.append(str(stray.relative_to(root)))
    for class_dir in _subdirs(data_root):
        for img in _images_under(class_dir):
            items.append({"path": img, "relpath": img.relative_to(root).as_posix(),
                          "class": class_dir.name, "split": None})
    return {"layout": "class", "data_root": data_root, "items": items, "ignored": ignored}


def find_duplicate_groups(items: list[dict], key: str = "sha256") -> list[list[dict]]:
    """Groups of items that share the same ``key`` (byte-identical files)."""
    groups: dict = {}
    for item in items:
        groups.setdefault(item[key], []).append(item)
    return [g for g in groups.values() if len(g) > 1]


def split_class_table(items: list[dict], class_names: list[str]) -> dict:
    """``{split: {class: count}}`` for the standard splits."""
    table = {s: {c: 0 for c in class_names} for s in SPLITS}
    for item in items:
        if item.get("split") in table and item["class"] in table[item["split"]]:
            table[item["split"]][item["class"]] += 1
    return table


def check_class_coverage(items: list[dict], class_names: list[str]) -> list[str]:
    """Problems when a split misses a class or contains an unknown class."""
    problems = []
    known = set(class_names)
    for split in SPLITS:
        present = {it["class"] for it in items if it.get("split") == split}
        if not present:
            problems.append(f"split {split!r} has no images")
            continue
        for cls in sorted(known - present):
            problems.append(f"split {split!r} has no images of class {cls!r}")
        for cls in sorted(present - known):
            problems.append(f"split {split!r} contains class {cls!r}, which is not in the class map")
    return problems


def check_split_leakage(items: list[dict], key: str = "sha256") -> list[str]:
    """Problems when the same file (by ``key``) appears in more than one split."""
    seen: dict = {}
    problems = []
    for item in items:
        prev = seen.setdefault(item[key], item)
        if prev is not item and prev.get("split") != item.get("split"):
            problems.append(
                f"same file in {prev.get('split')!r} and {item.get('split')!r}: "
                f"{prev.get('relpath', prev.get('path'))} / {item.get('relpath', item.get('path'))}"
            )
    return problems


def environment_report(packages: Iterable[str] = ()) -> dict:
    """Python, platform and package versions, for a run record."""
    import platform
    from importlib import metadata

    report = {"python": platform.python_version(), "platform": platform.platform(),
              "helper_version": __version__}
    for name in packages:
        try:
            report[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report[name] = None
    report["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return report
