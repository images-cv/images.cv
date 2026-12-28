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
import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable

__version__ = "0.1.0"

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
    an older package. Option values must be JSON-serialisable.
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


def download_file(url: str, dest, expected_sha256: str | None = None, *, timeout: int = 60,
                  user_agent: str = "images.cv-notebooks/" + __version__,
                  label: str | None = None) -> Path:
    """Download ``url`` to ``dest`` via a ``.part`` file, verifying SHA-256 if given.

    An interrupted or corrupted download never leaves a file at ``dest``,
    so a later run cannot mistake it for a complete one. Only ``label`` (or
    the original URL) is printed, never a redirect target.
    """
    import urllib.error
    import urllib.request

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    label = label or url
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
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
    except (urllib.error.URLError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {label}: {exc}. Check that this runtime has internet "
            f"access, then run the cell again."
        ) from exc
    if expected_sha256:
        try:
            verify_sha256(part, expected_sha256, what=label)
        except ValueError:
            part.unlink(missing_ok=True)
            raise
    part.replace(dest)
    return dest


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
