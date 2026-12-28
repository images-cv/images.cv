#!/usr/bin/env python3
"""Download a public dataset from images.cv.

Uses the same API calls as the imagescv Python library, with your free
images.cv API key (create one at https://images.cv/dashboard/api-keys and
pass it with --api-key or the IMAGESCV_API_KEY environment variable; it is
never printed):

    POST /download_images  -> submits a packaging job, returns a link_id
                               (one of your account's 25 daily downloads)
    POST /get_link          -> poll until the job's public_url is ready
    GET  <public_url>       -> stream the finished ZIP

--metadata-only needs no key.

Demo dataset: runs free without a key. For any other images.cv dataset, set
your free API key as IMAGESCV_API_KEY (get one at https://images.cv/dashboard/api-keys).
The demo is puffin with the default options (size_128, color, 0.7,0.15,0.15),
the same fixed package the starter notebook uses, checked against its SHA-256.

See ../docs/dataset-package-format.md for the verified request/response
schemas and package layout this mirrors.

Examples:
    python download_dataset.py --dataset puffin   # demo dataset, no key
    python download_dataset.py --dataset pug --output ./datasets/pug
    python download_dataset.py --dataset pug --metadata-only
    python download_dataset.py --dataset pug --output ./datasets/pug --force
    IMAGESCV_API_KEY=icv_... python download_dataset.py --dataset pug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

API_BASE_URL = "https://api.images.cv"
API_KEYS_URL = "https://images.cv/dashboard/api-keys"

# The script identifies itself honestly with the notebooks' own User-Agent.
# The backend can take 15-25s to respond after it has been idle -- observed
# directly while building this script. 45s gives margin above that without
# hanging forever on a genuinely dead backend.
REQUEST_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "imagescv-notebooks/0.3.0 (+https://github.com/images-cv/images.cv)",
}
API_KEY: str | None = None  # set in main() from --api-key or IMAGESCV_API_KEY; never printed

# Copied from notebooks/_shared/imagescv_nb.py (CI checks that the copies match).
DEMO_BASE_URL = "https://images.cv/samples/notebooks"
DEMO_DATASETS = {
    "puffin": {
        "page": "https://images.cv/dataset/puffin-image-classification-dataset",
        "license": "CC0: Public Domain (source: 100 Bird Species, https://www.kaggle.com/gpiosenka/100-bird-species)",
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
        "license": "CC0: Public Domain (source: 100 Bird Species, https://www.kaggle.com/gpiosenka/100-bird-species)",
        "packages": [
            {"file": "cockatoo-nochange-color-70-15-15.zip", "output_size": "nochange", "color_type": "color",
             "split_pct": [70, 15, 15], "images": 167, "bytes": 1922895,
             "sha256": "5c4b553b545b9fa366cefac3040e394f351356ae4e420c039abe26503aadcdcf"},
        ],
    },
}
UNKNOWN_KEY_MESSAGE = ("No images were found for '{slug}'. Use the Copy for Colab button on the dataset page "
                       "to get the exact key, e.g. puffin.")

VALID_SIZES = {"size_16", "size_32", "size_64", "size_128", "size_256", "nochange"}


class DownloadError(RuntimeError):
    """A user-facing, non-traceback-worthy failure."""


def _post(path: str, body: dict[str, Any], timeout: int = 45, retries: int = 2) -> dict[str, Any]:
    # Retries only cover network-level failures (timeouts, connection resets),
    # not application responses -- a real 4xx/invalid-slug response is
    # returned as-is and should not be retried.
    resp = None
    headers = dict(REQUEST_HEADERS, **({"X-API-Key": API_KEY} if API_KEY else {}))
    for attempt in range(retries + 1):
        try:
            resp = requests.post(f"{API_BASE_URL}{path}", json=body,
                                  headers=headers, timeout=timeout)
            break
        except requests.exceptions.RequestException as exc:
            if attempt == retries:
                raise DownloadError(f"Network error calling {path}: {exc}") from exc
            time.sleep(2 * (attempt + 1))  # 2s, 4s backoff

    content_type = resp.headers.get("Content-Type", "")
    if resp.status_code == 401:
        raise DownloadError(f"Your images.cv API key was not accepted (mistyped, revoked or deleted). "
                            f"Check it or create a new free key at {API_KEYS_URL}")
    if "application/json" not in content_type:
        snippet = resp.text[:200].replace("\n", " ")
        raise DownloadError(
            f"{path} returned non-JSON ({resp.status_code}, {content_type}). "
            f"This usually means the request was blocked before it reached "
            f"the app (e.g. an automated-traffic protection page). First bytes: {snippet!r}"
        )
    data = resp.json()
    if resp.status_code == 429:
        raise DownloadError(f"images.cv: {data.get('error') or 'too many requests'} "
                            f"(Daily limit: 25 downloads per account, shared by all your keys, "
                            f"reset at 00:00 UTC.)")
    if resp.status_code != 200 or data.get("isError"):
        raise DownloadError(f"{path} failed ({resp.status_code}): {data}")
    return data


def fetch_metadata(slug: str) -> dict[str, Any]:
    """Best-effort dataset summary. The API does not expose license,
    description or maintainer fields -- only what is actually returned."""
    data = _post("/get_items_image_category", {"category": slug, "start_after": 0})["data"]
    return {
        "slug": slug,
        "image_count": data.get("sumCounter"),
        "categories": data.get("categories"),
        "main_category": data.get("mainCategory"),
        "data_source": data.get("dataSource"),
        "is_premium": data.get("is_premium"),
        "sample_thumbnails": data.get("data", []),
    }


def submit_download_job(slug: str, output_size: str, color_type: str,
                         split_set: list[float]) -> str:
    if output_size not in VALID_SIZES:
        raise DownloadError(f"output_size must be one of {sorted(VALID_SIZES)}, got {output_size!r}")
    if color_type not in {"color", "gray"}:
        raise DownloadError(f"color_type must be 'color' or 'gray', got {color_type!r}")

    link_id = secrets.token_hex(20)  # arbitrary unique id; format is not validated server-side
    body = {
        "output_size": output_size,
        "color_type": color_type,
        "images": [],
        "categories": [slug],
        "augmentations": [],
        "split_set": split_set,
        "link_id": link_id,
        "request_type": "CALL_FROM_SEARCH",
        "user_email": [],
        "user_id": "",
        "augmentation_percent": 30,
    }
    result = _post("/download_images", body)
    returned_id = result.get("data", {}).get("link_id")
    if not returned_id:
        raise DownloadError(f"/download_images did not return a link_id: {result}")
    return returned_id


def wait_for_download_url(link_id: str, timeout_seconds: int = 600,
                           poll_interval: float = 3.0) -> str:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        result = _post("/get_link", {"link_id": link_id})
        public_url = result.get("data", {}).get("public_url") or ""
        if public_url:
            return public_url
        time.sleep(poll_interval)
    raise DownloadError(
        f"Timed out after {timeout_seconds}s waiting for the dataset package to be built. "
        f"Large or first-time categories can take longer -- try increasing --timeout."
    )


def zip_problem(path: Path) -> str | None:
    """Why ``path`` is not a complete, readable ZIP archive, or None when it is."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
        if not head:
            return "the file is empty"
        if head.lstrip()[:1] in (b"<", b"{", b"["):
            return "it is a web page or an error message, not a ZIP archive"
        if not zipfile.is_zipfile(path):
            return "it is not a complete ZIP archive (an error page or a cut-off download)"
        with zipfile.ZipFile(path) as zf:
            damaged = zf.testzip()
    except Exception as exc:  # noqa: BLE001 - any read error means the archive is unusable
        return f"it cannot be read ({type(exc).__name__}: {exc})"
    return f"entry {damaged!r} is damaged (CRC check failed)" if damaged else None


def example_package(slug: str, output_size: str, color_type: str, split_set: list[float]) -> dict | None:
    """The demo package for this slug and these exact options (no key needed), or None."""
    dataset = DEMO_DATASETS.get(slug)
    wanted = [round(x * 100) for x in split_set]
    for package in (dataset or {}).get("packages", []):
        if (package["output_size"], package["color_type"], package["split_pct"]) == (output_size, color_type, wanted):
            return {**package, "url": f"{DEMO_BASE_URL}/{package['file']}", "license": dataset["license"]}
    return None


def stream_download(url: str, dest_zip: Path, expected_sha256: str | None = None) -> None:
    try:
        resp = requests.get(url, stream=True, timeout=60,
                            headers={"User-Agent": REQUEST_HEADERS["User-Agent"]})
    except requests.exceptions.RequestException as exc:
        raise DownloadError(f"Network error downloading package: {exc}") from exc

    content_type = resp.headers.get("Content-Type", "")
    if resp.status_code != 200 or "html" in content_type.lower():
        snippet = resp.text[:200].replace("\n", " ") if not resp.raw.closed else ""
        raise DownloadError(
            f"Package download returned {resp.status_code} ({content_type}), "
            f"expected a ZIP file. First bytes: {snippet!r}"
        )

    total = int(resp.headers.get("Content-Length", 0))
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        from tqdm import tqdm
        progress = tqdm(total=total or None, unit="B", unit_scale=True, desc="Downloading")
    except ImportError:
        progress = None

    part = dest_zip.with_name(dest_zip.name + ".part")
    with open(part, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            fh.write(chunk)
            written += len(chunk)
            if progress:
                progress.update(len(chunk))
    if progress:
        progress.close()

    # Only a complete, valid ZIP (with the expected SHA-256, if one is known) gets
    # the final name, so a bad response can never be reused by a later run.
    problem = zip_problem(part)
    if problem is None and expected_sha256:
        with open(part, "rb") as fh:
            actual = hashlib.sha256(fh.read()).hexdigest()
        if actual != expected_sha256:
            problem = f"its SHA-256 is {actual}, expected {expected_sha256}"
    if problem:
        part.unlink(missing_ok=True)
        raise DownloadError(f"The downloaded package is not usable: {problem}. Nothing was saved; try again.")
    part.replace(dest_zip)

    print(f"Downloaded {written / (1024 * 1024):.1f} MB -> {dest_zip}")
    if expected_sha256:
        print("Checked: ZIP structure, the CRC of every file and the pinned SHA-256 of the demo package.")
    else:
        print("Checked: ZIP structure and the CRC of every file. The API does not return an "
              "independent expected checksum.")


def safe_extract(zip_path: Path, dest_dir: Path) -> int:
    """Extract dest_dir, refusing any member that would escape it."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_bytes = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if not str(member_path).startswith(str(dest_dir.resolve())):
                raise DownloadError(f"Refusing to extract unsafe path: {member.filename!r}")
        zf.extractall(dest_dir)
        extracted_bytes = sum(m.file_size for m in zf.infolist())
    print(f"Extracted {extracted_bytes / (1024 * 1024):.1f} MB -> {dest_dir}")
    return extracted_bytes


def inspect_package(dataset_dir: Path) -> dict[str, bool]:
    """Report which known package capabilities are present. Never treat a
    missing capability as an error -- most packages today are images-only."""
    roots = list(dataset_dir.glob("*"))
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
    return capabilities


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset slug/key, e.g. 'pug' (see images.cv for the full catalog)")
    parser.add_argument("--output", default=None,
                         help="Output directory (default: ./datasets/<dataset>)")
    parser.add_argument("--size", default="size_128", choices=sorted(VALID_SIZES),
                         help="Image resize option (default: size_128)")
    parser.add_argument("--color", default="color", choices=("color", "gray"))
    parser.add_argument("--split", default="0.7,0.15,0.15",
                         help="train,val,test ratios summing to 1.0 (default: 0.7,0.15,0.15)")
    parser.add_argument("--force", action="store_true", help="Re-download even if a package already exists")
    parser.add_argument("--metadata-only", action="store_true",
                         help="Only fetch and print dataset metadata; do not download")
    parser.add_argument("--timeout", type=int, default=600,
                         help="Max seconds to wait for the packaging job (default: 600)")
    parser.add_argument("--api-key", default=None,
                         help="Your free images.cv API key (default: the IMAGESCV_API_KEY environment "
                              f"variable). Create one at {API_KEYS_URL}")
    args = parser.parse_args()

    global API_KEY
    API_KEY = (args.api_key or os.environ.get("IMAGESCV_API_KEY") or "").strip() or None

    output_dir = Path(args.output) if args.output else Path("datasets") / args.dataset
    zip_path = output_dir / f"{args.dataset}.zip"
    extract_dir = output_dir / "package"

    try:
        meta = fetch_metadata(args.dataset)
        print(f"Dataset '{args.dataset}': {meta['image_count']} images, "
              f"categories={meta['categories']}, premium={meta['is_premium']}")

        if not meta["image_count"]:
            raise DownloadError(UNKNOWN_KEY_MESSAGE.format(slug=args.dataset))

        if args.metadata_only:
            return 0

        split_set = [float(x) for x in args.split.split(",")]
        if len(split_set) != 3 or abs(sum(split_set) - 1.0) > 1e-6:
            raise DownloadError(f"--split must be three ratios summing to 1.0, got {args.split!r}")
        demo = example_package(args.dataset, args.size, args.color, split_set)

        if zip_path.exists() and not args.force:
            problem = zip_problem(zip_path)
            if problem:
                raise DownloadError(f"{zip_path} cannot be used: {problem}. Run again with --force to replace it.")

        if not demo and not API_KEY and not (zip_path.exists() and not args.force):
            raise DownloadError(
                f"Downloading a dataset needs a free images.cv API key. Create one at {API_KEYS_URL} "
                f"(25 downloads per day), then pass --api-key or set the IMAGESCV_API_KEY environment "
                f"variable. (The demo dataset, puffin with the default options, runs free without a key.)")

        if zip_path.exists() and not args.force:
            print(f"{zip_path} already exists, reusing it (use --force to re-download).")
        elif demo:
            print(f"'{args.dataset}' is a demo dataset: downloading its fixed package (no key needed). "
                  f"License: {demo['license']}")
            stream_download(demo["url"], zip_path, expected_sha256=demo["sha256"])
        else:
            print(f"Submitting packaging job for '{args.dataset}' "
                  f"(size={args.size}, color={args.color}, split={split_set})...")
            link_id = submit_download_job(args.dataset, args.size, args.color, split_set)
            print(f"Job accepted (link_id={link_id}). Waiting for it to finish "
                  f"(this can take from seconds to several minutes)...")
            public_url = wait_for_download_url(link_id, timeout_seconds=args.timeout)
            stream_download(public_url, zip_path)

        if extract_dir.exists() and args.force:
            shutil.rmtree(extract_dir)
        if not extract_dir.exists():
            safe_extract(zip_path, extract_dir)
        inspect_package(extract_dir)

    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
