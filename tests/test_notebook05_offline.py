"""Notebook 05 (find bad images and dataset leakage): offline tests.

Two kinds of test:

* Unit tests of the hashing, duplicate, leakage and decision logic. They run
  the notebook's own cells tagged ``quality-core`` (so they test exactly the
  code readers see) on small images made in memory.
* Offline executions of the whole notebook with nbclient on the generated
  fixture in notebooks/fixtures/quality/images (every planted problem must be
  found and nothing may be changed or deleted), on user ZIPs built from it,
  and on an unsafe ZIP that must be rejected without writing outside the
  work folder. Network access is blocked inside the kernel.
"""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")
pytest.importorskip("matplotlib")

import imagescv_nb as nbh  # noqa: E402  (tests/conftest.py puts notebooks/_shared on sys.path)


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "05_find_bad_images_and_dataset_leakage.ipynb"
FIXTURE = REPO_ROOT / "notebooks" / "fixtures" / "quality" / "images"
TIMEOUT_PER_CELL = 300

# Offline guard: the same kernel guard as tests/yolo_nb_testutil.py, copied here so
# this module stays independent of the YOLO test helpers (notebook 05 needs no torch).
NETBLOCK = textwrap.dedent('''
    """Offline test guard: refuse any network connection that is not loopback."""
    import socket

    _LOCAL = {"127.0.0.1", "::1", "localhost", "0.0.0.0", None, ""}
    _connect = socket.socket.connect
    _connect_ex = socket.socket.connect_ex
    _getaddrinfo = socket.getaddrinfo


    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL:
            raise OSError(f"offline test: network access to {address[0]!r} is blocked")


    def connect(self, address):
        _check(self, address)
        return _connect(self, address)


    def connect_ex(self, address):
        _check(self, address)
        return _connect_ex(self, address)


    def getaddrinfo(host, *args, **kwargs):
        if host not in _LOCAL:
            raise socket.gaierror(f"offline test: DNS lookup of {host!r} is blocked")
        return _getaddrinfo(host, *args, **kwargs)


    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
''')


# ---------------------------------------------------------------------------
# Unit tests of the notebook's quality-core cells
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def core():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    sources = [c.source for c in nb.cells if "quality-core" in c.metadata.get("tags", [])]
    assert len(sources) == 2, "expected two cells tagged quality-core"
    ns = {"__name__": "nb05_core"}
    for src in sources:
        exec(compile(src, "nb05_core", "exec"), ns)  # noqa: S102 - trusted repo code
    return ns


def scene(seed, size=(128, 96)):
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.float64) + rng.integers(0, 256, 3)
    for _ in range(5):
        x0, y0 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        arr[y0:y0 + int(rng.integers(10, 40)), x0:x0 + int(rng.integers(10, 40))] = rng.integers(0, 256, 3)
    arr += rng.normal(0, 5, arr.shape)
    return PIL_Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save(im, path, fmt="PNG", **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format=fmt, **kw)
    return path


def records_for(core, tmp_path, specs):
    """specs: list of (relative path, class, split, PIL image or raw bytes)."""
    records = []
    for rel, cls, split, content in specs:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            content.save(path, format="JPEG" if rel.endswith(".jpg") else "PNG")
        rec = {"file_id": rel, "path": path, "class": cls, "split": split}
        rec.update(core["inspect_file"](path))
        records.append(rec)
    return records


def test_hashes_are_64_bit_and_stable_under_resize_and_jpeg(core):
    im = scene(1)
    for fn in (core["dhash"], core["phash"]):
        h = fn(im)
        assert 0 <= h < 2**64
        assert fn(im) == h  # deterministic
    small = im.resize((100, 75), PIL_Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=70)
    variant = PIL_Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    assert core["hamming"](core["phash"](im), core["phash"](variant)) <= 8
    assert core["hamming"](core["dhash"](im), core["dhash"](variant)) <= 8
    other = scene(2)
    assert core["hamming"](core["phash"](im), core["phash"](other)) > 8


def test_hamming_and_popcount(core):
    assert core["hamming"](0, 0) == 0
    assert core["hamming"](0b1011, 0b0001) == 2
    assert core["hamming"](2**64 - 1, 0) == 64
    values = np.array([0, 1, 2**64 - 1, 0xF0F0], dtype=np.uint64)
    assert core["popcount64"](values).tolist() == [0, 1, 64, 8]


def test_dct_matrix_is_orthonormal(core):
    d = core["_dct_matrix"](32)
    assert np.allclose(d @ d.T, np.eye(32), atol=1e-10)


def test_hash_pairs_within_matches_brute_force(core):
    rng = np.random.default_rng(0)
    hashes = [int(x) for x in rng.integers(0, 2**63, 40, dtype=np.int64)]
    hashes[5] = hashes[3] ^ 0b111  # distance 3
    hashes[7] = None               # unreadable file
    for max_cells in (2_000_000, 50):  # one block, and many small blocks
        pairs, nearest = core["hash_pairs_within"](hashes, 10, max_cells=max_cells)
        brute = sorted((i, j, bin(hashes[i] ^ hashes[j]).count("1"))
                       for i in range(40) for j in range(i + 1, 40)
                       if hashes[i] is not None and hashes[j] is not None
                       and bin(hashes[i] ^ hashes[j]).count("1") <= 10)
        assert sorted(pairs) == brute
        assert (3, 5, 3) in pairs
        assert nearest[7] == -1 and nearest[3] == 3 and nearest[5] == 3


def test_inspect_file_detects_unreadable_and_measures(core, tmp_path):
    good = save(scene(3), tmp_path / "good.png")
    full = io.BytesIO()
    scene(4).save(full, format="JPEG", quality=90)
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(full.getvalue()[: len(full.getvalue()) // 2])
    text = tmp_path / "text.png"
    text.write_bytes(b"not an image")
    rec = core["inspect_file"](good)
    assert rec["readable"] and (rec["width"], rec["height"]) == (128, 96)
    assert rec["sha256"] == hashlib.sha256(good.read_bytes()).hexdigest()
    assert rec["laplacian_var"] > 20
    for bad in (cut, text):
        rec = core["inspect_file"](bad)
        assert not rec["readable"] and rec["error"] and rec["phash"] is None
        assert rec["sha256"] == hashlib.sha256(bad.read_bytes()).hexdigest()


def test_duplicates_leaks_and_decisions(core, tmp_path):
    a, b, c, d = scene(10), scene(11), scene(12), scene(13)
    a_bytes = io.BytesIO()
    a.save(a_bytes, format="PNG")
    near_b = b.resize((112, 84), PIL_Image.Resampling.LANCZOS)
    # c is filed under two labels with identical bytes: a label conflict.
    c_bytes = io.BytesIO()
    c.save(c_bytes, format="PNG")
    from PIL import ImageFilter
    specs = [
        ("train/x/a.png", "x", "train", a_bytes.getvalue()),
        ("test/x/a_copy.png", "x", "test", a_bytes.getvalue()),
        ("train/x/b.png", "x", "train", b),
        ("val/x/b_small.png", "x", "val", near_b),
        ("train/y/c.png", "y", "train", c_bytes.getvalue()),
        ("train/x/c_wrong.png", "x", "train", c_bytes.getvalue()),
        ("train/y/d.png", "y", "train", d),
        ("train/y/d_blur.png", "y", "train", d.filter(ImageFilter.GaussianBlur(8))),
        ("val/y/tiny.png", "y", "val", scene(14).resize((16, 12))),
        ("train/y/broken.png", "y", "train", b"\x89PNG broken"),
    ]
    records = records_for(core, tmp_path / "data", specs)
    ids = {r["file_id"]: i for i, r in enumerate(records)}

    exact = core["exact_groups"](records)
    assert sorted(sorted(records[i]["file_id"] for i in g) for g in exact) == [
        ["test/x/a_copy.png", "train/x/a.png"], ["train/x/c_wrong.png", "train/y/c.png"]]
    near, nearest, limits = core["near_duplicate_pairs"](records, method="either", max_distance=8)
    assert limits == {"compared_images": 9, "not_compared": 0, "pairs_truncated": False}
    near_ids = {frozenset((records[p["i"]]["file_id"], records[p["j"]]["file_id"])) for p in near}
    assert frozenset(("train/x/b.png", "val/x/b_small.png")) in near_ids
    assert all(records[p["i"]]["sha256"] != records[p["j"]]["sha256"] for p in near)
    assert set(nearest) == {"phash", "dhash"}

    exact_leaks, near_leaks = core["leakage_summary"](records, exact, near)
    assert [sorted(records[i]["file_id"] for i in g) for g in exact_leaks] == [["test/x/a_copy.png", "train/x/a.png"]]
    assert {frozenset((records[p["i"]]["file_id"], records[p["j"]]["file_id"])) for p in near_leaks} == {
        frozenset(("train/x/b.png", "val/x/b_small.png"))}

    core["propose_decisions"](records, exact, near, exclude_near_leaks=True, exclude_tiny=True,
                              tiny_min_side=32, check_blur_exposure=True, blur_max_laplacian_var=20.0)
    dec = {r["file_id"]: (r["decision"], r["evidence"]) for r in records}
    assert dec["train/x/a.png"] == ("keep", "")            # train copy kept
    assert dec["test/x/a_copy.png"] == ("exclude", "certain")
    assert dec["train/x/b.png"] == ("keep", "")
    assert dec["val/x/b_small.png"] == ("exclude", "heuristic")
    # Identical bytes under two labels: never excluded automatically, the right label is unknown.
    assert dec["train/y/c.png"] == dec["train/x/c_wrong.png"] == ("review", "identical bytes, conflicting labels")
    assert "decide which label is right" in records[ids["train/y/c.png"]]["reasons"]
    assert dec["train/y/d.png"] == ("keep", "")
    assert dec["train/y/d_blur.png"] == ("review", "heuristic")
    assert dec["val/y/tiny.png"] == ("exclude", "heuristic")
    assert dec["train/y/broken.png"] == ("exclude", "certain")
    assert "leak" in records[ids["test/x/a_copy.png"]]["reasons"]
    assert "kept over exact copy" in records[ids["train/x/a.png"]]["notes"]

    # Same data, softer policy: heuristic findings become "review", certain ones stay excluded.
    records2 = records_for(core, tmp_path / "data2", specs)
    exact2 = core["exact_groups"](records2)
    near2, _, _ = core["near_duplicate_pairs"](records2, method="either", max_distance=8)
    core["propose_decisions"](records2, exact2, near2, exclude_near_leaks=False, exclude_tiny=False)
    dec2 = {r["file_id"]: r["decision"] for r in records2}
    assert dec2["val/x/b_small.png"] == "review" and dec2["val/y/tiny.png"] == "review"
    assert dec2["test/x/a_copy.png"] == "exclude"
    assert dec2["train/y/c.png"] == dec2["train/x/c_wrong.png"] == "review"


def test_label_conflict_is_review_even_when_a_heuristic_would_exclude(core, tmp_path):
    tiny = io.BytesIO()
    scene(30).resize((16, 12)).save(tiny, format="PNG")
    records = records_for(core, tmp_path, [("train/x/t.png", "x", "train", tiny.getvalue()),
                                           ("train/y/t.png", "y", "train", tiny.getvalue())])
    exact = core["exact_groups"](records)
    core["propose_decisions"](records, exact, [], exclude_tiny=True, tiny_min_side=32)
    assert [(r["decision"], r["evidence"]) for r in records] == [("review", core["CONFLICT_EVIDENCE"])] * 2
    assert all("tiny image" in r["reasons"] for r in records)


def test_near_duplicate_search_limits(core, tmp_path):
    base = scene(40)
    specs = [(f"x/{n}.png", "x", None, base.resize((128 - 2 * n, 96 - n), PIL_Image.Resampling.LANCZOS))
             for n in range(5)]
    records = records_for(core, tmp_path, specs)
    full, _, limits = core["near_duplicate_pairs"](records, "either", 12)
    assert len(full) == 10 and limits == {"compared_images": 5, "not_compared": 0, "pairs_truncated": False}
    capped, nearest, limits = core["near_duplicate_pairs"](records, "either", 12, max_images=3)
    assert limits["compared_images"] == 3 and limits["not_compared"] == 2
    assert all(p["i"] < 3 and p["j"] < 3 for p in capped) and len(capped) == 3
    assert nearest["phash"][3] == -1 and nearest["phash"][4] == -1
    short, _, limits = core["near_duplicate_pairs"](records, "either", 12, max_pairs=4)
    assert limits["pairs_truncated"] is True and len(short) == 4
    pairs, _ = core["hash_pairs_within"]([r["phash"] for r in records], 64, max_pairs=2)
    assert len(pairs) == 3  # max_pairs + 1 kept, which tells the caller the list was cut short


def test_near_method_options_and_threshold(core, tmp_path):
    im = scene(20)
    w, h = im.size
    crop = im.crop((6, 5, w - 6, h - 5)).resize((100, 75), PIL_Image.Resampling.LANCZOS)
    records = records_for(core, tmp_path, [("a.png", "x", None, im), ("a_crop.png", "x", None, crop),
                                           ("other.png", "x", None, scene(21))])
    p, d = records[0]["phash"], records[0]["dhash"]
    dist_p = core["hamming"](p, records[1]["phash"])
    dist_d = core["hamming"](d, records[1]["dhash"])
    t = min(dist_p, dist_d)
    found = {m: len(core["near_duplicate_pairs"](records, m, t)[0]) for m in ("phash", "dhash", "either", "both")}
    assert found["either"] == 1
    assert found["phash"] == (1 if dist_p <= t else 0)
    assert found["dhash"] == (1 if dist_d <= t else 0)
    assert found["both"] == (1 if max(dist_p, dist_d) <= t else 0)
    assert len(core["near_duplicate_pairs"](records, "either", 0)[0]) == (1 if t == 0 else 0)
    with pytest.raises(ValueError):
        core["near_duplicate_pairs"](records, "ahash", 8)


def test_connected_groups_and_grouped_split(core):
    assert sorted(core["connected_groups"](6, [(0, 1), (1, 2), (4, 5)])) == [[0, 1, 2], [4, 5]]
    records = []
    for cls in ("x", "y"):
        for n in range(12):
            records.append({"file_id": f"{cls}/{n:02d}.png", "class": cls, "split": None, "decision": "keep"})
    records[1]["decision"] = "exclude"
    groups = [[0, 2, 3], [12, 13]]
    split = core["grouped_split"](records, groups, 60, 20, splitter=nbh.stratified_hash_split)
    assert 1 not in split  # excluded file gets no split
    assert len({split[i] for i in groups[0]}) == 1 and len({split[i] for i in groups[1]}) == 1
    assert set(split.values()) == {"train", "val", "test"}
    assert split == core["grouped_split"](records, groups, 60, 20, splitter=nbh.stratified_hash_split)


def test_image_flags(core):
    base = {"readable": True, "width": 100, "height": 100, "laplacian_var": 500.0,
            "mean_brightness": 120.0, "dark_fraction": 0.0, "bright_fraction": 0.0}
    assert core["image_flags"](base) == {}
    assert set(core["image_flags"]({**base, "width": 20})) == {"tiny"}
    assert set(core["image_flags"]({**base, "laplacian_var": 3.0})) == {"blurry"}
    assert set(core["image_flags"]({**base, "laplacian_var": float("nan")})) == set()
    assert set(core["image_flags"]({**base, "mean_brightness": 5.0})) == {"dark"}
    assert set(core["image_flags"]({**base, "bright_fraction": 0.9})) == {"bright"}
    assert core["image_flags"]({**base, "laplacian_var": 3.0}, check_blur_exposure=False) == {}
    assert core["image_flags"]({"readable": False}) == {}


# ---------------------------------------------------------------------------
# Offline executions of the whole notebook
# ---------------------------------------------------------------------------


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    pytest.importorskip("nbclient")
    guard_dir = tmp_path / "netblock"
    guard_dir.mkdir()
    (guard_dir / "sitecustomize.py").write_text(NETBLOCK, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(guard_dir)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("IMAGESCV_NB_REPO_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    return tmp_path


def run_notebook(workdir: Path, params: dict):
    import nbclient

    nb = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    lines = ["# Injected by tests/test_notebook05_offline.py"] + [f"{k} = {v!r}" for k, v in params.items()]
    injected = nbformat.v4.new_code_cell("\n".join(lines))
    injected.metadata["tags"] = ["injected-parameters"]
    nb.cells.insert(index + 1, injected)
    run_dir = workdir / "run"
    run_dir.mkdir(exist_ok=True)
    client = nbclient.NotebookClient(nb, timeout=TIMEOUT_PER_CELL, kernel_name="python3",
                                     resources={"metadata": {"path": str(run_dir)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, workdir / "executed.ipynb")
    text = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                text.append(output.get("text", ""))
    return "".join(text)


def snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def fixture_rows():
    with open(FIXTURE / "manifest.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pairs_of(items):
    return {frozenset((p["a"], p["b"])) for p in items}


def check_planted(report: dict, manifest: dict, fid=lambda path: path):
    """Every planted problem in the fixture manifest must be in the report."""
    f = report["findings"]
    exact_sets = [set(g) for g in f["exact_duplicate_groups"]]
    unreadable = {u["file_id"] for u in f["unreadable"]}
    for row in fixture_rows():
        issue, path, related = row["planted_issue"], fid(row["path"]), fid(row["related_to"])
        if not issue:
            continue
        if issue == "unreadable":
            assert path in unreadable, path
        elif issue == "exact_duplicate":
            assert any({path, related} <= g for g in exact_sets), path
        elif issue == "exact_duplicate_conflicting_label":
            assert any({path, related} <= set(g) for g in f["label_conflict_groups"]), path
        elif issue == "exact_leak":
            assert any({path, related} <= set(g) for g in f["exact_leak_groups"]), path
        elif issue == "near_duplicate":
            assert frozenset((path, related)) in pairs_of(f["near_duplicate_pairs"]), path
        elif issue == "near_leak":
            assert frozenset((path, related)) in pairs_of(f["near_leak_pairs"]), path
        elif issue in ("tiny", "blurry", "dark"):
            assert path in f[issue], (issue, path)
        else:
            raise AssertionError(f"unknown planted issue {issue!r}")
        assert manifest[path]["decision"] in ("exclude", "review"), (path, manifest[path])


def read_outputs(out_dir: Path):
    for name in ("quality_report.csv", "duplicate_pairs.csv", "cleaning_manifest.csv", "quality_report.json"):
        assert (out_dir / name).is_file(), f"missing artifact {name}"
    report = json.loads((out_dir / "quality_report.json").read_text(encoding="utf-8"))
    with open(out_dir / "cleaning_manifest.csv", newline="", encoding="utf-8") as fh:
        manifest = {r["file_id"]: r for r in csv.DictReader(fh)}
    return report, manifest


def test_network_guard_blocks_outside_connections(offline_env):
    code = ("import urllib.request\n"
            "try:\n"
            "    urllib.request.urlopen('https://api.images.cv', timeout=5)\n"
            "except Exception as exc:\n"
            "    print('BLOCKED', type(exc).__name__)\n"
            "else:\n"
            "    print('REACHED')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=os.environ.copy(), timeout=60)
    assert "BLOCKED" in out.stdout, out.stdout + out.stderr


def test_notebook05_fixture_finds_every_planted_issue(offline_env):
    before = snapshot(FIXTURE)
    work = offline_env / "work"
    stdout = run_notebook(offline_env, {"DATA_SOURCE": "fixture", "MAKE_CLEANED_COPY": True,
                                        "WORK_DIR": str(work)})
    assert snapshot(FIXTURE) == before, "the notebook changed or deleted fixture files"
    assert "Originals unchanged" in stdout
    report, manifest = read_outputs(work / "outputs")
    rows = fixture_rows()
    assert report["summary"]["files"] == len(rows) == len(manifest)
    assert report["summary"]["originals_unchanged"] is True
    check_planted(report, manifest)

    # Clean examples stay "keep", except an original whose exact copy sits in another
    # class folder: the label conflict puts every copy on "review" until a person decides.
    conflict = {r["related_to"] for r in rows if r["planted_issue"] == "exact_duplicate_conflicting_label"}
    conflict |= {r["path"] for r in rows if r["planted_issue"] == "exact_duplicate_conflicting_label"}
    for path in conflict:
        assert (manifest[path]["decision"], manifest[path]["evidence"]) == (
            "review", "identical bytes, conflicting labels"), (path, manifest[path])
    for r in rows:
        if not r["planted_issue"] and r["path"] not in conflict:
            assert manifest[r["path"]]["decision"] == "keep", (r["path"], manifest[r["path"]])
    # Exactly the planted near copies, nothing else, at the default threshold.
    planted_near = {frozenset((r["path"], r["related_to"])) for r in rows
                    if r["planted_issue"] in ("near_duplicate", "near_leak")}
    assert pairs_of(report["findings"]["near_duplicate_pairs"]) == planted_near
    s = report["summary"]
    assert (s["unreadable"], s["exact_duplicate_groups"], s["label_conflict_groups"], s["exact_leak_groups"],
            s["near_leak_pairs"]) == (2, 3, 1, 1, 1)

    assert s["near_dup_images_not_compared"] == 0 and s["near_dup_pairs_truncated"] is False

    # The cleaned copy holds every keep/review file, byte-identical, and no excluded file. Files
    # held for a label conflict are not copied until a person resolves them.
    copy_root = work / "cleaned_copy"
    copies = [p for p in copy_root.rglob("*") if p.is_file() and p.name != ".imagescv_nb_owned"]
    kept = [m for m in manifest.values()
            if m["decision"] != "exclude" and m["evidence"] != "identical bytes, conflicting labels"]
    assert len(copies) == len(kept)
    assert sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in copies) == sorted(m["sha256"] for m in kept)
    assert sorted(s["held_for_label_conflict"]) == sorted(conflict)
    assert (copy_root / ".imagescv_nb_owned").read_text(encoding="utf-8").strip() == "nb05"


def _fixture_zip(path: Path, prefix: str, with_splits: bool):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{prefix}meta.json", "{}")
        for r in fixture_rows():
            name = r["path"] if with_splits else "/".join(r["path"].split("/")[1:])
            if not with_splits and r["split"] != "train":
                continue  # a class-folder ZIP: train files only, no name clashes
            zf.write(FIXTURE / r["path"], f"{prefix}data/{name}" if with_splits else f"{prefix}{name}")


def test_notebook05_user_zip_package_and_original_zip_untouched(offline_env):
    pkg = offline_env / "pkg.zip"
    _fixture_zip(pkg, "images.cv_test/", with_splits=True)
    zip_hash = hashlib.sha256(pkg.read_bytes()).hexdigest()
    work = offline_env / "work"
    run_notebook(offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATHS": [str(pkg)], "WORK_DIR": str(work)})
    assert hashlib.sha256(pkg.read_bytes()).hexdigest() == zip_hash
    report, manifest = read_outputs(work / "outputs")
    check_planted(report, manifest, fid=lambda p: f"00:images.cv_test/data/{p}" if p else "")


def test_notebook05_user_zip_without_splits_gets_grouped_split(offline_env):
    plain = offline_env / "plain.zip"
    _fixture_zip(plain, "my_data/", with_splits=False)
    work = offline_env / "work"
    stdout = run_notebook(offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATHS": [str(plain)],
                                        "USER_SPLIT_PCT": (60, 20), "WORK_DIR": str(work)})
    assert "proposed a grouped" in stdout
    report, manifest = read_outputs(work / "outputs")
    assert report["summary"]["exact_leak_groups"] == 0 and report["summary"]["near_leak_pairs"] == 0
    for m in manifest.values():
        assert (m["proposed_split"] == "") == (m["decision"] == "exclude"), m
    groups = {}
    for m in manifest.values():
        if m["dup_group"] and m["decision"] != "exclude":
            groups.setdefault(m["dup_group"], set()).add(m["proposed_split"])
    assert groups, "expected at least one duplicate group with kept members"
    assert all(len(splits) == 1 for splits in groups.values()), groups


def test_notebook05_never_empties_a_folder_it_did_not_create(offline_env):
    """An existing, non-empty cleaned_copy folder without the ownership marker is left alone."""
    import nbclient

    work = offline_env / "work"
    mine = work / "cleaned_copy" / "my_photo.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("not the notebook's", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook(offline_env, {"DATA_SOURCE": "fixture", "MAKE_CLEANED_COPY": True, "WORK_DIR": str(work)})
    assert "was not created by this notebook" in str(info.value)
    assert mine.read_text(encoding="utf-8") == "not the notebook's"
    assert sorted(p.name for p in mine.parent.iterdir()) == ["my_photo.txt"]


def test_notebook05_refuses_a_folder_owned_by_another_notebook(offline_env):
    """cleaned_copy was created and marked by notebook 07 (shared WORK_DIR): stop, delete nothing."""
    import nbclient

    work = offline_env / "work"
    folder = work / "cleaned_copy"
    folder.mkdir(parents=True)
    (folder / ".imagescv_nb_owned").write_text("nb07\n", encoding="utf-8")
    (folder / "nb07_result.txt").write_text("notebook 07's output", encoding="utf-8")
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook(offline_env, {"DATA_SOURCE": "fixture", "MAKE_CLEANED_COPY": True, "WORK_DIR": str(work)})
    assert "this folder belongs to notebook 07" in str(info.value) and "choose another WORK_DIR" in str(info.value)
    assert (folder / "nb07_result.txt").read_text(encoding="utf-8") == "notebook 07's output"
    assert (folder / ".imagescv_nb_owned").read_text(encoding="utf-8") == "nb07\n"


def test_notebook05_rejects_unsafe_zip_without_writing_outside(offline_env):
    import nbclient

    evil = offline_env / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("data/train/cat/ok.png", (FIXTURE / "train/circles/c01.png").read_bytes())
        zf.writestr("../escaped.txt", "should never be written")
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook(offline_env, {"DATA_SOURCE": "user_zip", "USER_ZIP_PATHS": [str(evil)],
                                   "WORK_DIR": str(work)})
    assert "UnsafeArchiveError" in str(info.value) and "parent-directory" in str(info.value)
    assert not list(offline_env.rglob("escaped.txt"))
    assert not (work / "user_data" / "00_evil" / "data").exists(), "nothing may be extracted from a rejected ZIP"


def run_notebook_with_fake_api(workdir: Path, params: dict, image_count: int = 0, fail_status: int | None = None,
                               raw_answer: tuple[bytes, str, int] | None = None):
    """Like run_notebook, but the helper's API calls answer from a stub (the network stays blocked).

    Every call is appended to ``workdir/api_calls.jsonl`` as ``[path, category, key_sent]``; with
    ``fail_status`` every call fails with that HTTP status (for example a blocked anonymous preview).
    With ``raw_answer`` (body, content type, HTTP status) only the transport is stubbed, so the
    helper's real ``api_post`` and ``get_dataset_metadata`` read that answer."""
    import nbclient

    nb = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, c in enumerate(nb.cells) if "parameters" in c.metadata.get("tags", []))
    lines = ["# Injected by tests/test_notebook05_offline.py"] + [f"{k} = {v!r}" for k, v in params.items()]
    nb.cells.insert(index + 1, nbformat.v4.new_code_cell("\n".join(lines)))
    helper_cell = next(i for i, c in enumerate(nb.cells) if "_spec.loader.exec_module(nbh)" in c.source)
    stub = ("import json as _json\n"
            f"_CALLS_FILE = {str(workdir / 'api_calls.jsonl')!r}\n"
            "def _fake_api_post(path, body, **kwargs):\n"
            "    with open(_CALLS_FILE, 'a', encoding='utf-8') as _fh:\n"
            "        _fh.write(_json.dumps([path, body.get('category'), bool(kwargs.get('api_key'))]) + '\\n')\n"
            f"    if {fail_status!r}:\n"
            f"        raise nbh.ImagesCvApiError('refused (HTTP {fail_status})', status={fail_status!r})\n"
            f"    return {{'isError': False, 'data': {{'sumCounter': {image_count}}}}}\n"
            "nbh.api_post = _fake_api_post\n")
    if raw_answer is not None:
        body, content_type, status = raw_answer
        stub = ("import email.message as _em, io as _io, json as _json, urllib.error as _ue, urllib.parse as _up\n"
                f"_CALLS_FILE = {str(workdir / 'api_calls.jsonl')!r}\n"
                f"_BODY, _CTYPE, _STATUS = {body!r}, {content_type!r}, {status!r}\n"
                "class _Resp:\n"
                "    status = _STATUS\n"
                "    headers = {'Content-Type': _CTYPE}\n"
                "    def read(self, *a):\n"
                "        return _BODY\n"
                "    def __enter__(self):\n"
                "        return self\n"
                "    def __exit__(self, *e):\n"
                "        return False\n"
                "def _fake_open(request, timeout=None):\n"
                "    with open(_CALLS_FILE, 'a', encoding='utf-8') as _fh:\n"
                "        _fh.write(_json.dumps([_up.urlsplit(request.full_url).path,\n"
                "                               _json.loads(request.data).get('category'),\n"
                "                               request.get_header('X-api-key') is not None]) + '\\n')\n"
                "    if _STATUS >= 400:\n"
                "        _m = _em.Message()\n"
                "        _m['Content-Type'] = _CTYPE\n"
                "        raise _ue.HTTPError(request.full_url, _STATUS, 'error', _m, _io.BytesIO(_BODY))\n"
                "    return _Resp()\n"
                "nbh._api_open = _fake_open\n")
    nb.cells.insert(helper_cell + 1, nbformat.v4.new_code_cell(stub))
    run_dir = workdir / "run"
    run_dir.mkdir(exist_ok=True)
    client = nbclient.NotebookClient(nb, timeout=TIMEOUT_PER_CELL, kernel_name="python3",
                                     resources={"metadata": {"path": str(run_dir)}})
    client.execute()


def api_calls(workdir: Path) -> list:
    log = workdir / "api_calls.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []


SENTINEL_KEY = "icv_SENTINEL_" + "n" * 28  # synthetic, never a real key


def test_notebook05_unknown_dataset_key_stops_before_any_download(offline_env, monkeypatch):
    """The end of a page address is not a key: images.cv has 0 images for it. With the API key the
    dataset key is checked (with the key) and the run stops; nothing is downloaded."""
    import nbclient

    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL_KEY)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv",
                                                 "DATASET_SLUGS": ["puffin", "puffin-image-classification-dataset"],
                                                 "WORK_DIR": str(work)}, image_count=0)
    message = str(info.value)
    assert "UnknownDatasetError" in message
    assert ("No images were found for 'puffin-image-classification-dataset'. Use the Copy for Colab button "
            "on the dataset page to get the exact key, e.g. puffin.") in message
    assert SENTINEL_KEY not in message
    assert api_calls(offline_env) == [["/get_items_image_category", "puffin-image-classification-dataset", True]]
    assert not (work / "downloads").exists()


def test_notebook05_unknown_dataset_key_without_a_key_shows_the_key_steps(offline_env, monkeypatch):
    import nbclient

    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv",
                                                 "DATASET_SLUGS": ["puffin-image-classification-dataset"],
                                                 "WORK_DIR": str(work)}, image_count=0)
    assert "ApiKeyRequiredError" in str(info.value) and "UnknownDatasetError" not in str(info.value)
    assert api_calls(offline_env) == [] and not (work / "downloads").exists()


def test_notebook05_blocked_preview_still_shows_the_key_steps(offline_env, monkeypatch):
    """A mixed demo/custom list with the anonymous preview unavailable: the key steps, no request."""
    import nbclient

    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv", "DATASET_SLUGS": ["cockatoo", "pug"],
                                                 "WORK_DIR": str(work)}, image_count=123, fail_status=403)
    message = str(info.value)
    assert "ApiKeyRequiredError" in message and "'pug' is not one of the example datasets" in message
    assert "ImagesCvApiError" not in message and api_calls(offline_env) == []


def test_notebook05_example_with_another_size_needs_the_key(offline_env, monkeypatch):
    import nbclient

    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv", "DATASET_SLUGS": ["puffin", "cockatoo"],
                                                 "OUTPUT_SIZE": "size_64", "WORK_DIR": str(work)}, image_count=130)
    message = str(info.value)
    assert "ApiKeyRequiredError" in message and "'puffin' is an example dataset, but" in message
    assert api_calls(offline_env) == [] and not (work / "downloads").exists()


def test_notebook05_with_a_key_checks_only_the_custom_slugs_and_their_size(offline_env, monkeypatch):
    """Mixed list with a key: the examples get no request; the custom slug is checked with the key and a
    dataset above IMAGESCV_MAX_IMAGES stops before any package job."""
    import nbclient

    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL_KEY)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv",
                                                 "DATASET_SLUGS": ["puffin", "pug", "cockatoo"],
                                                 "IMAGESCV_MAX_IMAGES": 500, "WORK_DIR": str(work)},
                                   image_count=9000)
    message = str(info.value)
    assert "'pug' has 9000 images, above IMAGESCV_MAX_IMAGES = 500" in message and SENTINEL_KEY not in message
    assert api_calls(offline_env) == [["/get_items_image_category", "pug", True]]
    assert not (work / "downloads").exists()


def test_notebook05_other_dataset_without_key_stops_before_any_download(offline_env, monkeypatch):
    """A real slug that is not an example and no API key: the key message, nothing downloaded."""
    import nbclient

    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv",
                                                 "DATASET_SLUGS": ["puffin", "golden_pheasant"],
                                                 "WORK_DIR": str(work)}, image_count=123)
    message = str(info.value)
    assert "ApiKeyRequiredError" in message
    assert "'golden_pheasant' is not one of the example datasets" in message
    assert "https://images.cv/dashboard/api-keys" in message and "IMAGESCV_API_KEY" in message
    assert api_calls(offline_env) == []  # the key steps come before any request
    assert not (work / "downloads").exists()


HTML_PAGE = b"<!DOCTYPE html><html><body>Just a moment...</body></html>"


@pytest.mark.parametrize("raw_answer, error, expected", [
    ((HTML_PAGE, "text/html", 200), "ImagesCvApiError", "returned a web page instead of JSON (HTTP 200)"),
    ((b"", "application/json", 200), "ImagesCvApiError", "returned an empty answer (HTTP 200)"),
    ((b"{not json", "application/json", 200), "ImagesCvApiError", "not valid JSON"),
    ((b'{"isError": false, "data": []}', "application/json", 200), "UnknownDatasetError", "No images were found for 'pug'"),
    ((b'{"isError": false, "data": {"sumCounter": 0}}', "application/json", 200), "UnknownDatasetError",
     "No images were found for 'pug'"),
    ((b'{"error": "maintenance"}', "application/json", 503), "ImagesCvApiError", "images.cv is busy right now: maintenance"),
], ids=["200-html", "200-empty", "200-invalid-json", "200-data-empty-list", "200-zero-count", "503"])
def test_notebook05_odd_preview_answers_with_a_key_are_clear_errors(offline_env, monkeypatch, raw_answer, error,
                                                                     expected):
    import nbclient

    monkeypatch.setenv("IMAGESCV_API_KEY", SENTINEL_KEY)
    work = offline_env / "work"
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv", "DATASET_SLUGS": ["puffin", "pug"],
                                                 "WORK_DIR": str(work)}, raw_answer=raw_answer)
    message = str(info.value)
    assert error in message and expected in message and SENTINEL_KEY not in message
    assert api_calls(offline_env) == [["/get_items_image_category", "pug", True]]
    assert not (work / "downloads").exists()


def test_notebook05_odd_preview_answer_without_a_key_still_shows_the_key_steps(offline_env, monkeypatch):
    import nbclient

    monkeypatch.delenv("IMAGESCV_API_KEY", raising=False)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as info:
        run_notebook_with_fake_api(offline_env, {"DATA_SOURCE": "imagescv", "DATASET_SLUGS": ["puffin", "pug"],
                                                 "WORK_DIR": str(offline_env / "work")},
                                   raw_answer=(HTML_PAGE, "text/html", 200))
    assert "ApiKeyRequiredError" in str(info.value) and "Add new secret" in str(info.value)
    assert api_calls(offline_env) == []
