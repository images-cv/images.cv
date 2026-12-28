#!/usr/bin/env python3
"""Static checks for the notebook library (run in CI; needs only nbformat).

Checks every notebook under notebooks/ (nbformat validity, cleared outputs,
Python syntax), scans tracked text files for credentials and signed URLs,
verifies README/docs local links and Colab badge paths, the SHA-256 pins in
notebooks (and that HELPER_REF is a full commit SHA whose files match those
pins), the verbatim helper copies in the starter notebook and
examples/download_dataset.py, the fixture manifests and the
root MIT LICENSE file. Checks that belong to one notebook or fixture (for
example notebook 01 and its TrashNet split list) run only when those files are
present, so the repository validates with or without them.

Exit code 0 when everything passes, 1 otherwise. Warnings (for example a
Colab badge that still points at a review branch) do not fail the run.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO / "notebooks"
HELPER = NOTEBOOK_DIR / "_shared" / "imagescv_nb.py"
STARTER = NOTEBOOK_DIR / "images_cv_starter.ipynb"
STARTER_COPIES = ["UnsafeArchiveError", "zip_member_name_problem", "safe_extract_zip",
                  "safe_path_component", "download_cache_key", "check_package_meta",
                  "validate_split_percentages", "redact_secrets",
                  "sha256_file", "verify_sha256", "InvalidArchiveError", "zip_archive_problem",
                  "download_file", "download_zip", "cached_zip",
                  "ApiKeyRequiredError", "UnknownDatasetError", "get_dataset_metadata", "ImagesCvApiError",
                  "demo_options_text", "demo_package", "read_api_key", "api_key_help", "require_api_key",
                  "api_headers", "api_key_allowed_for", "_server_detail", "api_error_message", "_api_open",
                  "api_post", "dataset_image_count", "request_package_url", "get_dataset_zip"]
# Module-level constants the starter copies too (the example-dataset list, the User-Agent, ...).
STARTER_CONSTANT_COPIES = ["NOTEBOOK_USER_AGENT", "_HTML_STARTS", "REDACTED", "_SECRET_PATTERNS", "API_BASE_URL",
                           "API_KEY_HOST", "PACKAGE_URL_SCHEMES", "API_KEY_NAME",
                           "API_KEYS_URL", "DAILY_DOWNLOADS_PER_USER", "FREE_USE_SENTENCE",
                           "DEMO_BASE_URL", "DEMO_BASE_URL_ENV", "DEMO_DATASETS", "UNKNOWN_KEY_MESSAGE"]
# examples/download_dataset.py is standalone too: it copies the cache, ZIP, extraction and redaction code.
EXAMPLE_SCRIPT = REPO / "examples" / "download_dataset.py"
EXAMPLE_COPIES = ["UnsafeArchiveError", "zip_member_name_problem", "safe_extract_zip", "safe_path_component",
                  "download_cache_key", "check_package_meta", "validate_split_percentages", "redact_secrets",
                  "sha256_file", "zip_archive_problem", "api_key_allowed_for", "_server_detail", "dataset_image_count"]
EXAMPLE_CONSTANT_COPIES = ["NOTEBOOK_USER_AGENT", "API_BASE_URL", "API_KEYS_URL", "API_KEY_HOST", "DEMO_BASE_URL",
                           "DEMO_DATASETS", "UNKNOWN_KEY_MESSAGE", "REDACTED", "_SECRET_PATTERNS", "_HTML_STARTS"]
# The same two comment lines sit next to every notebook's default (demo) data setting.
DEMO_COMMENT = ("# Demo dataset: runs free without a key. For any other images.cv dataset, add your free API key\n"
                "# as IMAGESCV_API_KEY in Colab Secrets (get one at https://images.cv/dashboard/api-keys).\n")
# Notebooks whose only images.cv data is the free Cat sample (no keyed download path of their own; they need
# labels, which a catalog download does not have)
CAT_DEMO_COMMENT = ("# Demo dataset: the free Cat sample runs without a key. Your own data needs labels: an images.cv\n"
                    "# catalog download has images only. Label them free at https://images.cv/tools/image-annotator\n")
CAT_SAMPLE_NOTEBOOKS = {"02_train_yolo_object_detection.ipynb", "03_train_yolo_instance_segmentation.ipynb",
                        "07_convert_coco_to_yolo.ipynb"}
DEMO_DEFAULTS = {"images_cv_starter.ipynb": "DATASET_SLUG", "02_train_yolo_object_detection.ipynb": "DATA_SOURCE",
                 "03_train_yolo_instance_segmentation.ipynb": "DATA_SOURCE",
                 "05_find_bad_images_and_dataset_leakage.ipynb": "DATASET_SLUGS",
                 "07_convert_coco_to_yolo.ipynb": "DATA_SOURCE"}
BROWSER_HEADER_RE = re.compile(r"Mozilla/5\.0|[\"']Origin[\"']\s*:|[\"']Referer[\"']\s*:")
ALLOWED_BADGE_REFS = {"main", "feature/notebook-library"}
TRASHNET_DUPLICATES = {"glass115", "metal91", "glass176", "plastic152", "glass389", "plastic332"}
SPLITS = {"train", "val", "test", "holdout"}
COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}")
COLAB_RE = re.compile(
    r"https://colab\.research\.google\.com/github/images-cv/images\.cv/blob/([^)\s\"']+?)/(notebooks/[^)\s\"']+\.ipynb)")

# Patterns are split with "+" so this file does not match itself.
SECRET_PATTERNS = [
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"-----BEGIN [A-Z ]*PRIVATE " + r"KEY-----", "private key"),
    (r"X-Goog-" + r"Signature=", "GCS signed URL"),
    (r"X-Amz-" + r"Signature=", "S3 signed URL"),
    (r"GoogleAccess" + r"Id=", "GCS signed URL"),
    (r"[?&]Signature=[^&\s]+.*[?&]Key-Pair-" + r"Id=|[?&]Key-Pair-Id=.*[?&]Signature" + r"=", "CDN signed URL"),
    (r"AIza[0-9A-Za-z_-]{35}", "Google API key"),
    (r"\bgh[pousr]_[A-Za-z0-9]{36,}", "GitHub token"),
    (r"github_pat_[A-Za-z0-9_]{40,}", "GitHub token"),
    (r"\bhf_[A-Za-z0-9]{34,}", "Hugging Face token"),
    (r"\bxox[baprs]-[A-Za-z0-9-]{10,}", "Slack token"),
    (r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}", "API secret key"),
    (r"\b[rs]k_live_[A-Za-z0-9]{20,}", "Stripe live key"),
]

failures: list[str] = []
warnings: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard"],
                             capture_output=True, text=True, check=True).stdout
        return [REPO / line for line in out.splitlines() if line and (REPO / line).is_file()]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts]


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def notebooks() -> list[Path]:
    return sorted(p for p in NOTEBOOK_DIR.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)


def code_without_magics(source: str) -> str:
    # Lines starting with % or ! are IPython magics / shell escapes; replace them
    # so the rest of the cell can still be syntax-checked.
    return "\n".join("pass  # magic" if line.lstrip().startswith(("%", "!")) else line
                     for line in source.splitlines())


def check_notebooks() -> dict[Path, nbformat.NotebookNode]:
    loaded = {}
    paths = notebooks()
    if not paths:
        fail("no notebooks found under notebooks/")
    for path in paths:
        try:
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
        except Exception as exc:  # noqa: BLE001 - report any read/validation error
            fail(f"{rel(path)}: nbformat validation failed: {exc}")
            continue
        loaded[path] = nb
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            if cell.get("outputs"):
                fail(f"{rel(path)} cell {i}: has outputs (clear them before committing)")
            if cell.get("execution_count") is not None:
                fail(f"{rel(path)} cell {i}: has a stale execution_count")
            try:
                ast.parse(code_without_magics(cell.source))
            except SyntaxError as exc:
                fail(f"{rel(path)} cell {i}: Python syntax error: {exc}")
        for match in COLAB_RE.finditer("\n".join(c.source for c in nb.cells)):
            ref, nb_path = match.groups()
            if nb_path != rel(path):
                fail(f"{rel(path)}: Colab badge points at {nb_path}, not at this notebook")
            check_badge_ref(rel(path), ref)
    return loaded


def check_badge_ref(where: str, ref: str) -> None:
    if ref not in ALLOWED_BADGE_REFS:
        fail(f"{where}: uses unexpected git ref {ref!r}")
    elif ref != "main":
        warnings.append(f"{where}: uses review ref {ref!r}; switch it before or right after merge")


def check_secrets() -> None:
    compiled = [(re.compile(p), label) for p, label in SECRET_PATTERNS]
    for path in tracked_files():
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".pt", ".zip", ".webp"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern, label in compiled:
            if pattern.search(text):
                fail(f"{rel(path)}: looks like it contains a {label}")


def check_markdown_links() -> None:
    link_re = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
    for md in [REPO / "README.md", *sorted((REPO / "docs").glob("*.md")),
               *sorted(NOTEBOOK_DIR.rglob("*.md"))]:
        if not md.is_file():
            continue
        text = md.read_text(encoding="utf-8")
        for match in link_re.finditer(text):
            target = match.group(1)
            colab = COLAB_RE.match(target)
            if colab:
                ref, nb_path = colab.groups()
                if not (REPO / nb_path).is_file():
                    fail(f"{rel(md)}: Colab link to missing notebook {nb_path}")
                check_badge_ref(rel(md), ref)
                continue
            target = target.split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (md.parent / target).exists():
                fail(f"{rel(md)}: links to missing local file {target}")


def git_blob(ref: str, repo_path: str) -> bytes | None:
    """Bytes of ``repo_path`` at commit ``ref``, or None when git or the commit is not available."""
    try:
        return subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{repo_path}"],
                              capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def commit_available(ref: str) -> bool:
    try:
        subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{ref}^{{commit}}"],
                       capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def blob_sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def is_tracked(path: Path) -> bool:
    try:
        subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", rel(path)],
                       capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False
    except OSError:
        return True  # without git, check everything


def check_pins_at_ref(where: str, ref: str, pins: dict[str, str], tracked: bool = True) -> None:
    """Every file a notebook fetches at HELPER_REF must exist there with its pinned SHA-256.

    ``pins`` maps repo paths to SHA-256. A pinned fixture manifest also pins every file it lists.
    A notebook that is not committed yet only gets warnings: its files may not be committed either.
    """
    report = fail if tracked else warnings.append
    if not commit_available(ref):
        warnings.append(f"{where}: HELPER_REF {ref[:12]} is not in this clone (shallow checkout?); "
                        f"could not check that its files match the pins")
        return
    for repo_path, digest in pins.items():
        data = git_blob(ref, repo_path)
        if data is None:
            report(f"{where}: {repo_path} does not exist at HELPER_REF {ref[:12]}")
            continue
        if blob_sha(data) != digest:
            report(f"{where}: {repo_path} at HELPER_REF {ref[:12]} does not match its pinned SHA-256; "
                 f"pin the notebook to a commit that has this version of the file")
            continue
        if repo_path.endswith("manifest.csv"):
            base = repo_path.rsplit("/", 1)[0]
            for row in csv.DictReader(data.decode("utf-8").splitlines()):
                listed = git_blob(ref, f"{base}/{row['path']}")
                if listed is None or hashlib.sha256(listed).hexdigest() != row["sha256"]:
                    report(f"{where}: {base}/{row['path']} at HELPER_REF {ref[:12]} is missing or differs "
                         f"from its manifest")


def check_pins(loaded: dict) -> None:
    refs = {}
    for path, nb in loaded.items():
        source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        shas = dict(re.findall(r'^(\w+)_SHA256 = "([0-9a-f]{64})"', source, flags=re.M))
        paths = dict(re.findall(r'^(\w+)_PATH = "([^"]+)"', source, flags=re.M))
        pinned = {}
        for name, digest in shas.items():
            if name not in paths:
                continue  # a *_SHA256 without a *_PATH pins a remote archive, not a repo file
            pinned[paths[name]] = digest
            target = REPO / paths[name]
            if not target.is_file():
                fail(f"{rel(path)}: {name}_PATH points at missing file {paths[name]}")
            elif lf_sha256(target) != digest:
                fail(f"{rel(path)}: {name}_SHA256 is stale for {paths[name]} "
                     f"(file is {lf_sha256(target)})")
        ref = re.search(r'^HELPER_REF = "([^"]+)"', source, flags=re.M)
        if ref:
            refs[rel(path)] = ref.group(1)
            if not COMMIT_SHA_RE.fullmatch(ref.group(1)):
                fail(f"{rel(path)}: HELPER_REF must be a full 40-character commit SHA (an immutable ref), "
                     f"got {ref.group(1)!r}; see docs/helper-pinning.md")
            else:
                check_pins_at_ref(rel(path), ref.group(1), pinned, tracked=is_tracked(path))
        elif "HELPER_SHA256" in shas:
            fail(f"{rel(path)}: pins HELPER_SHA256 but has no HELPER_REF")
    if len(set(refs.values())) > 1:
        fail(f"notebooks pin different HELPER_REF values: {refs}")


def check_starter_copies(loaded: dict) -> None:
    nb = loaded.get(STARTER)
    if nb is None:
        fail("starter notebook missing or invalid")
        return
    helper_defs = {n.name: ast.dump(n) for n in ast.parse(HELPER.read_text(encoding="utf-8")).body
                   if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    starter_defs = {}
    for cell in nb.cells:
        if cell.cell_type == "code":
            for node in ast.parse(code_without_magics(cell.source)).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    starter_defs[node.name] = ast.dump(node)
    for name in STARTER_COPIES:
        if name not in starter_defs:
            fail(f"starter notebook no longer defines {name} (copied from imagescv_nb.py)")
        elif starter_defs[name] != helper_defs.get(name):
            fail(f"starter notebook's copy of {name} differs from notebooks/_shared/imagescv_nb.py")

    def constants(body) -> dict:
        found = {}
        for node in body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                found[node.targets[0].id] = ast.dump(node.value)
        return found

    helper_consts = constants(ast.parse(HELPER.read_text(encoding="utf-8")).body)
    starter_consts = {}
    for cell in nb.cells:
        if cell.cell_type == "code":
            starter_consts.update(constants(ast.parse(code_without_magics(cell.source)).body))
    for name in STARTER_CONSTANT_COPIES:
        if name not in helper_consts:
            fail(f"imagescv_nb.py no longer defines {name}")
        elif starter_consts.get(name) != helper_consts[name]:
            fail(f"starter notebook's copy of {name} differs from notebooks/_shared/imagescv_nb.py")
    if EXAMPLE_SCRIPT.is_file():
        example_body = ast.parse(EXAMPLE_SCRIPT.read_text(encoding="utf-8")).body
        example_consts = constants(example_body)
        for name in EXAMPLE_CONSTANT_COPIES:
            if example_consts.get(name) != helper_consts.get(name):
                fail(f"{rel(EXAMPLE_SCRIPT)}: its copy of {name} differs from notebooks/_shared/imagescv_nb.py")
        example_defs = {n.name: ast.dump(n) for n in example_body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name in EXAMPLE_COPIES:
            if name not in example_defs:
                fail(f"{rel(EXAMPLE_SCRIPT)} no longer defines {name} (copied from imagescv_nb.py)")
            elif example_defs[name] != helper_defs.get(name):
                fail(f"{rel(EXAMPLE_SCRIPT)}: its copy of {name} differs from notebooks/_shared/imagescv_nb.py")
    version = re.search(r'^__version__ = "([^"]+)"', HELPER.read_text(encoding="utf-8"), flags=re.M)
    agent = re.search(r'^NOTEBOOK_USER_AGENT = "imagescv-notebooks/([^ "]+) ', HELPER.read_text(encoding="utf-8"),
                      flags=re.M)
    if not version or not agent or version.group(1) != agent.group(1):
        fail("NOTEBOOK_USER_AGENT in imagescv_nb.py must carry the helper's __version__")


def check_demo_comments(loaded: dict) -> None:
    """Each notebook's default (demo) data setting carries the shared demo comment right above it."""
    for name, variable in DEMO_DEFAULTS.items():
        nb = loaded.get(NOTEBOOK_DIR / name)
        if nb is None:
            continue
        sources = [c.source for c in nb.cells if c.cell_type == "code"
                   and re.search(rf"^{variable} = .*@param", c.source, flags=re.M)]
        if len(sources) != 1:
            fail(f"notebooks/{name}: expected one form field {variable}, found {len(sources)}")
            continue
        start = re.search(rf"^{variable} = ", sources[0], flags=re.M).start()
        expected = CAT_DEMO_COMMENT if name in CAT_SAMPLE_NOTEBOOKS else DEMO_COMMENT
        if not sources[0][:start].endswith(expected):
            fail(f"notebooks/{name}: the demo comment (DEMO_COMMENT in tools/validate_repo.py) must sit "
                 f"directly above {variable}")


def check_no_browser_headers(loaded: dict) -> None:
    """Notebook traffic identifies itself honestly: no browser User-Agent, Origin or Referer."""
    sources = {rel(path): "\n".join(c.source for c in nb.cells if c.cell_type == "code")
               for path, nb in loaded.items()}
    for extra in (HELPER, REPO / "examples" / "download_dataset.py"):
        if extra.is_file():
            sources[rel(extra)] = extra.read_text(encoding="utf-8")
    for where, text in sources.items():
        if BROWSER_HEADER_RE.search(text):
            fail(f"{where}: sends browser-like headers (Mozilla User-Agent, Origin or Referer); "
                 f"use the notebooks' own User-Agent instead")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def check_fixtures() -> None:
    required = {"path", "class", "split", "role", "sha256", "source", "license", "attribution"}
    for manifest in sorted((NOTEBOOK_DIR / "fixtures").rglob("manifest.csv")):
        rows = read_csv(manifest)
        base = manifest.parent
        if not rows:
            fail(f"{rel(manifest)}: empty manifest")
            continue
        missing_cols = required - set(rows[0])
        if missing_cols:
            fail(f"{rel(manifest)}: missing columns {sorted(missing_cols)}")
            continue
        listed = set()
        for row in rows:
            target = base / row["path"]
            listed.add(target.resolve())
            if not target.is_file():
                fail(f"{rel(manifest)}: listed file {row['path']} is missing")
            elif hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                fail(f"{rel(manifest)}: SHA-256 mismatch for {row['path']}")
            if row["split"] not in SPLITS:
                fail(f"{rel(manifest)}: {row['path']} has unknown split {row['split']!r}")
            if not row["license"].strip() or not row["attribution"].strip():
                fail(f"{rel(manifest)}: {row['path']} lacks license or attribution")
        for f in base.rglob("*"):
            if f.is_file() and f.name != "manifest.csv" and f.resolve() not in listed:
                fail(f"{rel(manifest)}: {rel(f)} is in the fixture folder but not in the manifest")
        licenses = {row["license"] for row in rows}
        if "MIT" in licenses and not any(base.parent.glob("LICENSE*")) and not any(base.glob("LICENSE*")):
            fail(f"{rel(manifest)}: MIT-licensed fixture without a LICENSE notice file")

    # Notebook 01's TrashNet split list: checked only when it is in the tree.
    subset_path = NOTEBOOK_DIR / "fixtures" / "trashnet" / "subset_v1.csv"
    tiny_path = NOTEBOOK_DIR / "fixtures" / "trashnet" / "tiny" / "manifest.csv"
    if subset_path.is_file():
        subset = read_csv(subset_path)
        hashes = [r["sha256"] for r in subset]
        if len(hashes) != len(set(hashes)):
            fail(f"{rel(subset_path)}: duplicate image bytes in the split list")
        for r in subset:
            if Path(r["file_id"]).stem in TRASHNET_DUPLICATES:
                fail(f"{rel(subset_path)}: excluded duplicate {r['file_id']} is listed")
            if r["split"] not in SPLITS:
                fail(f"{rel(subset_path)}: unknown split {r['split']!r} for {r['file_id']}")
        if tiny_path.is_file():
            by_hash = {r["sha256"]: r for r in subset}
            for r in read_csv(tiny_path):
                src = by_hash.get(r["source_sha256"])
                if src is None:
                    fail(f"{rel(tiny_path)}: {r['path']} is not derived from an image on the split list")
                elif src["split"] != r["split"] or src["class"] != r["class"]:
                    fail(f"{rel(tiny_path)}: {r['path']} has a different class/split than its source")


def check_expected_artifacts(loaded: dict) -> None:
    # Notebook 01: checked only when the notebook is in the tree.
    nb01 = NOTEBOOK_DIR / "01_train_custom_image_classifier.ipynb"
    if nb01 in loaded:
        text = "\n".join(c.source for c in loaded[nb01].cells)
        for name in ("classifier_checkpoint.pt", "metrics.json", "test_predictions.csv", "data_manifest.csv"):
            if name not in text:
                fail(f"{rel(nb01)}: expected artifact name {name} not found")


def check_license() -> None:
    """The repository's own code is MIT-licensed: LICENSE must exist and say so."""
    path = REPO / "LICENSE"
    if not path.is_file():
        fail("LICENSE file missing at the repository root")
        return
    text = path.read_text(encoding="utf-8")
    if not text.startswith("MIT License"):
        fail("LICENSE does not start with 'MIT License'")
    if not re.search(r"^Copyright \(c\) \d{4} \S", text, flags=re.M):
        fail("LICENSE has no 'Copyright (c) <year> <holder>' line")
    if "Permission is hereby granted, free of charge" not in text:
        fail("LICENSE does not contain the MIT permission notice")
    readme = REPO / "README.md"
    if readme.is_file() and "](LICENSE)" not in readme.read_text(encoding="utf-8"):
        fail("README.md does not link to LICENSE")


def check_example() -> None:
    example = REPO / "examples" / "download_dataset.py"
    if example.exists() and "api.images.cv" not in example.read_text(encoding="utf-8"):
        fail("examples/download_dataset.py no longer references the real API host")


def main() -> int:
    loaded = check_notebooks()
    check_secrets()
    check_markdown_links()
    check_pins(loaded)
    check_starter_copies(loaded)
    check_no_browser_headers(loaded)
    check_demo_comments(loaded)
    check_fixtures()
    check_expected_artifacts(loaded)
    check_license()
    check_example()
    for w in sorted(set(warnings)):
        print(f"::warning::{w}" if "GITHUB_ACTIONS" in os.environ else f"warning: {w}")
    if failures:
        print("VALIDATION FAILED:")
        for f in failures:
            print(f" - {f}")
        return 1
    print(f"All static checks passed ({len(loaded)} notebooks).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
