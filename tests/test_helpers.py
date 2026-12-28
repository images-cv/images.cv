"""Unit tests for notebooks/_shared/imagescv_nb.py (standard library + pytest only)."""
import math
import os
import stat
import zipfile
from pathlib import Path

import pytest

import imagescv_nb as nb


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_zip(path: Path, entries, compression=zipfile.ZIP_DEFLATED):
    """entries: list of (name, data) or (ZipInfo, data)."""
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return path


def files_under(path: Path):
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())


@pytest.fixture
def sandbox(tmp_path):
    """A destination folder plus a sibling 'outside' folder that must stay empty."""
    dest = tmp_path / "dest"
    outside = tmp_path / "outside"
    outside.mkdir()
    return tmp_path, dest, outside


# ---------------------------------------------------------------------------
# safe ZIP extraction
# ---------------------------------------------------------------------------

def test_extracts_normal_archive(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "ok.zip", [("pkg/", b""), ("pkg/a.txt", b"a"), ("pkg/sub/b.txt", b"bb"),
                                  ("./pkg/c.txt", b"c")])
    out = nb.safe_extract_zip(z, dest)
    assert files_under(dest) == ["pkg/a.txt", "pkg/c.txt", "pkg/sub/b.txt"]
    assert len(out) == 3
    assert (dest / "pkg/sub/b.txt").read_bytes() == b"bb"


@pytest.mark.parametrize("name", [
    "../evil.txt",
    "pkg/../../evil.txt",
    "/abs/evil.txt",
    "C:/evil.txt",
    "C:evil.txt",
    "..\\evil.txt",
    "pkg\\..\\..\\evil.txt",
    "pkg/file.txt:stream",
    "pkg/\x01bad.txt",
    "//server/share/evil.txt",
])
def test_rejects_unsafe_names_and_writes_nothing(sandbox, name):
    tmp, dest, outside = sandbox
    z = make_zip(tmp / "bad.zip", [("pkg/good.txt", b"ok"), (name, b"x")])
    with pytest.raises(nb.UnsafeArchiveError):
        nb.safe_extract_zip(z, dest)
    assert files_under(dest) == []          # validated before any write
    assert files_under(outside) == []
    assert not (tmp / "evil.txt").exists()


def test_rejects_symlink_entry(sandbox):
    tmp, dest, outside = sandbox
    info = zipfile.ZipInfo("pkg/link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    z = make_zip(tmp / "link.zip", [(info, "../../outside")])
    with pytest.raises(nb.UnsafeArchiveError, match="symbolic link"):
        nb.safe_extract_zip(z, dest)
    assert files_under(dest) == []


def test_rejects_special_file_entry(sandbox):
    tmp, dest, _ = sandbox
    info = zipfile.ZipInfo("pkg/fifo")
    info.create_system = 3
    info.external_attr = (stat.S_IFIFO | 0o644) << 16
    z = make_zip(tmp / "fifo.zip", [(info, b"")])
    with pytest.raises(nb.UnsafeArchiveError, match="special file"):
        nb.safe_extract_zip(z, dest)


def test_rejects_encrypted_flag(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "enc.zip", [("pkg/secret.txt", b"x")], compression=zipfile.ZIP_STORED)
    # zipfile cannot write encrypted entries, so set the "encrypted" flag bit
    # by hand in the local header (offset 6) and central directory (offset 8).
    raw = bytearray(z.read_bytes())
    local = raw.index(b"PK\x03\x04")
    central = raw.index(b"PK\x01\x02")
    raw[local + 6] |= 0x1
    raw[central + 8] |= 0x1
    z.write_bytes(bytes(raw))
    with pytest.raises(nb.UnsafeArchiveError, match="encrypted"):
        nb.safe_extract_zip(z, dest)


def test_rejects_duplicate_and_case_colliding_names(sandbox):
    tmp, dest, _ = sandbox
    with pytest.warns(UserWarning):  # zipfile warns about the duplicate name
        z = make_zip(tmp / "dup.zip", [("pkg/a.txt", b"1"), ("pkg/a.txt", b"2")])
    with pytest.raises(nb.UnsafeArchiveError, match="collides"):
        nb.safe_extract_zip(z, dest)
    z2 = make_zip(tmp / "case.zip", [("pkg/A.txt", b"1"), ("pkg/a.txt", b"2")])
    with pytest.raises(nb.UnsafeArchiveError, match="collides"):
        nb.safe_extract_zip(z2, tmp / "dest2")


def test_member_count_limit(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "many.zip", [(f"f{i}.txt", b"x") for i in range(11)])
    with pytest.raises(nb.UnsafeArchiveError, match="entries"):
        nb.safe_extract_zip(z, dest, max_members=10)


def test_total_and_member_size_limits(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "big.zip", [("a.bin", os.urandom(600)), ("b.bin", os.urandom(600))])
    with pytest.raises(nb.UnsafeArchiveError, match="expands to more than"):
        nb.safe_extract_zip(z, dest, max_total_bytes=1000)
    with pytest.raises(nb.UnsafeArchiveError, match="per-entry limit"):
        nb.safe_extract_zip(z, tmp / "dest2", max_member_bytes=500)
    assert files_under(dest) == []


def test_compression_ratio_limit(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "bomb.zip", [("zeros.bin", b"\0" * (4 * 1024 * 1024))])
    with pytest.raises(nb.UnsafeArchiveError, match="compression ratio"):
        nb.safe_extract_zip(z, dest)
    # the same archive is accepted when the caller raises the ratio limit
    nb.safe_extract_zip(z, dest, max_compression_ratio=100_000)
    assert (dest / "zeros.bin").stat().st_size == 4 * 1024 * 1024


def test_no_silent_overwrite(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "ok.zip", [("a.txt", b"new")])
    dest.mkdir()
    (dest / "a.txt").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        nb.safe_extract_zip(z, dest)
    assert (dest / "a.txt").read_bytes() == b"old"
    nb.safe_extract_zip(z, dest, overwrite=True)
    assert (dest / "a.txt").read_bytes() == b"new"


def test_include_filter_still_validates_everything(sandbox):
    tmp, dest, _ = sandbox
    z = make_zip(tmp / "f.zip", [("keep/a.jpg", b"a"), ("skip/b.jpg", b"b"), ("__MACOSX/._a", b"m")])
    nb.safe_extract_zip(z, dest, include=lambda n: n.startswith("keep/"))
    assert files_under(dest) == ["keep/a.jpg"]
    bad = make_zip(tmp / "bad.zip", [("keep/a.jpg", b"a"), ("../evil", b"x")])
    with pytest.raises(nb.UnsafeArchiveError):
        nb.safe_extract_zip(bad, tmp / "dest2", include=lambda n: n.startswith("keep/"))


def test_existing_symlinked_folder_inside_destination_is_not_followed(sandbox):
    tmp, dest, outside = sandbox
    dest.mkdir()
    try:
        os.symlink(outside, dest / "linked", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating symlinks is not permitted here")
    z = make_zip(tmp / "s.zip", [("linked/evil.txt", b"x")])
    with pytest.raises(nb.UnsafeArchiveError):
        nb.safe_extract_zip(z, dest)
    assert files_under(outside) == []


# ---------------------------------------------------------------------------
# split validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("train,val,expected", [
    (70, 15, (70, 15, 15)),
    (80, 20, (80, 20, 0)),
    (95, 5, (95, 5, 0)),
    (10, 0, (10, 0, 90)),
    (10, 90, (10, 90, 0)),
    (70.0, 15.0, (70, 15, 15)),
])
def test_valid_splits(train, val, expected):
    assert nb.validate_split_percentages(train, val) == expected


@pytest.mark.parametrize("train,val,match", [
    (80, 30, "above 100"),
    (70, 31, "above 100"),
    (0, 10, "between"),
    (5, 10, "between"),
    (100, 0, "between"),
    (70, -5, "negative"),
    (70.5, 10, "whole number"),
    (math.nan, 10, "whole number"),
    (math.inf, 10, "whole number"),
    (True, 10, "number"),
    ("70", 10, "number"),
    (None, 10, "number"),
])
def test_invalid_splits(train, val, match):
    with pytest.raises(ValueError, match=match):
        nb.validate_split_percentages(train, val)


def test_stratified_hash_split_exact_and_order_independent():
    items = [{"sha256": f"{c}-{i}", "class": c} for c in ("a", "b") for i in range(20)]
    first = nb.stratified_hash_split(items, 70, 15)
    second = nb.stratified_hash_split(list(reversed(items)), 70, 15)
    assert first == second
    for c in ("a", "b"):
        splits = [first[f"{c}-{i}"] for i in range(20)]
        assert (splits.count("train"), splits.count("val"), splits.count("test")) == (14, 3, 3)


def test_stratified_hash_split_small_class_gets_every_split():
    items = [{"sha256": f"x{i}", "class": "x"} for i in range(3)]
    assignment = nb.stratified_hash_split(items, 70, 15)
    assert sorted(assignment.values()) == ["test", "train", "val"]
    with pytest.raises(ValueError, match="not enough"):
        nb.stratified_hash_split([{"sha256": "y0", "class": "y"}, {"sha256": "y1", "class": "y"}], 10, 45)


# ---------------------------------------------------------------------------
# option-keyed cache
# ---------------------------------------------------------------------------

BASE_OPTIONS = {"output_size": "size_128", "color_type": "color", "split_pct": [70, 15, 15],
                "augmentations": [], "api": "https://api.images.cv"}


def test_cache_key_stable_and_order_independent():
    reordered = dict(reversed(list(BASE_OPTIONS.items())))
    assert nb.download_cache_key("pug", BASE_OPTIONS) == nb.download_cache_key("pug", reordered)
    assert nb.download_cache_key(" pug ", BASE_OPTIONS) == nb.download_cache_key("pug", BASE_OPTIONS)


@pytest.mark.parametrize("field,value", [
    ("output_size", "size_64"),
    ("color_type", "gray"),
    ("split_pct", [80, 10, 10]),
    ("augmentations", ["flip"]),
    ("api", "https://example.invalid"),
])
def test_cache_key_changes_with_every_option(field, value):
    changed = dict(BASE_OPTIONS, **{field: value})
    assert nb.download_cache_key("pug", changed) != nb.download_cache_key("pug", BASE_OPTIONS)


def test_cache_key_changes_with_slug_and_rejects_empty():
    assert nb.download_cache_key("pug", BASE_OPTIONS) != nb.download_cache_key("cat", BASE_OPTIONS)
    with pytest.raises(ValueError):
        nb.download_cache_key("  ", BASE_OPTIONS)


def test_cache_dir_is_a_safe_single_folder(tmp_path):
    d = nb.download_cache_dir(tmp_path, "../../etc/passwd", BASE_OPTIONS)
    assert d.parent == tmp_path
    assert ".." not in d.name and "/" not in d.name and "\\" not in d.name


def test_check_package_meta():
    meta = {"image_size": "size_128", "image_color_mode": "color",
            "split_ratio": {"train": 70, "val": 15, "test": 15}}
    ok = nb.check_package_meta(meta, output_size="size_128", color_type="color", split_pct=(70, 15, 15))
    assert ok == {"mismatch": [], "missing": []}
    bad = nb.check_package_meta(meta, output_size="size_64", color_type="gray", split_pct=(80, 10, 10))
    assert len(bad["mismatch"]) == 3
    missing = nb.check_package_meta({}, output_size="size_64", color_type="gray", split_pct=(80, 10, 10))
    assert sorted(missing["missing"]) == ["image_color_mode", "image_size", "split_ratio"]


# ---------------------------------------------------------------------------
# SHA-256 and manifests
# ---------------------------------------------------------------------------

def test_sha256_and_verify(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert nb.sha256_file(f) == expected
    assert nb.verify_sha256(f, expected.upper()) == expected
    with pytest.raises(ValueError, match="mismatch"):
        nb.verify_sha256(f, "0" * 64)


def test_manifest_roundtrip_and_verification(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "1.jpg").write_bytes(b"one")
    (tmp_path / "a" / "2.jpg").write_bytes(b"two")
    rows = [{"path": f"a/{n}.jpg", "class": "a", "sha256": nb.sha256_file(tmp_path / "a" / f"{n}.jpg")}
            for n in (1, 2)]
    m = nb.write_manifest_csv(tmp_path / "manifest.csv", rows)
    assert m.read_bytes().count(b"\r") == 0
    back = nb.read_manifest_csv(m)
    assert back == rows
    assert nb.verify_manifest(back, tmp_path) == []
    (tmp_path / "a" / "2.jpg").write_bytes(b"changed")
    back.append({"path": "a/3.jpg", "class": "a", "sha256": "0" * 64})
    back.append({"path": "../outside.jpg", "class": "a", "sha256": "0" * 64})
    problems = nb.verify_manifest(back, tmp_path)
    assert any("2.jpg" in p and "does not match" in p for p in problems)
    assert any("3.jpg" in p and "missing" in p for p in problems)
    assert any("outside" in p and "unsafe" in p for p in problems)


# ---------------------------------------------------------------------------
# ImageFolder indexing, coverage and leakage
# ---------------------------------------------------------------------------

def touch(path: Path, data: bytes = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_index_images_cv_package_layout(tmp_path):
    pkg = tmp_path / "package" / "images.cv_abc"
    touch(pkg / "meta.json", b"{}")
    touch(pkg / "data" / "train" / "boat buoy" / "x.jpg.jpg")
    touch(pkg / "data" / "valid" / "boat buoy" / "y.jpg")
    touch(pkg / "data" / "test" / "boat buoy" / "z.png")
    touch(pkg / "data" / "train" / "boat buoy" / ".DS_Store")
    touch(tmp_path / "package" / "__MACOSX" / "images.cv_abc" / "data" / "train" / "boat buoy" / "._x.jpg")
    result = nb.index_image_folder(tmp_path / "package")
    assert result["layout"] == "split/class"
    assert sorted((i["split"], i["class"]) for i in result["items"]) == [
        ("test", "boat buoy"), ("train", "boat buoy"), ("val", "boat buoy")]


def test_index_class_folders_with_wrapper(tmp_path):
    touch(tmp_path / "wrap" / "cats" / "1.jpg")
    touch(tmp_path / "wrap" / "dogs" / "nested" / "2.JPG")
    touch(tmp_path / "wrap" / "dogs" / "notes.txt")
    result = nb.index_image_folder(tmp_path)
    assert result["layout"] == "class"
    assert result["data_root"] == tmp_path / "wrap"
    assert sorted((i["class"], i["split"]) for i in result["items"]) == [("cats", None), ("dogs", None)]


def test_index_single_class_zip_keeps_its_class(tmp_path):
    touch(tmp_path / "my_data" / "plastic" / "1.jpg")
    touch(tmp_path / "my_data" / "plastic" / "2.jpg")
    result = nb.index_image_folder(tmp_path)
    assert result["layout"] == "class"
    assert {i["class"] for i in result["items"]} == {"plastic"}
    assert len(result["items"]) == 2


def test_coverage_and_leakage_checks():
    items = [
        {"class": "a", "split": "train", "sha256": "1"},
        {"class": "b", "split": "train", "sha256": "2"},
        {"class": "a", "split": "val", "sha256": "3"},
        {"class": "a", "split": "test", "sha256": "1"},
    ]
    problems = nb.check_class_coverage(items, ["a", "b"])
    assert "split 'val' has no images of class 'b'" in problems
    assert "split 'test' has no images of class 'b'" in problems
    leaks = nb.check_split_leakage(items)
    assert len(leaks) == 1 and "'train'" in leaks[0] and "'test'" in leaks[0]
    assert [len(g) for g in nb.find_duplicate_groups(items)] == [2]
    table = nb.split_class_table(items, ["a", "b"])
    assert table["train"] == {"a": 1, "b": 1} and table["val"] == {"a": 1, "b": 0}


# ---------------------------------------------------------------------------
# download_file (file:// URLs, so no network is needed)
# ---------------------------------------------------------------------------

def test_download_file_verifies_hash_and_leaves_no_partial_file(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")
    url = src.resolve().as_uri()
    good = nb.sha256_file(src)
    out = nb.download_file(url, tmp_path / "out" / "a.bin", good)
    assert out.read_bytes() == b"payload"
    with pytest.raises(ValueError, match="mismatch"):
        nb.download_file(url, tmp_path / "out" / "b.bin", "0" * 64)
    assert not (tmp_path / "out" / "b.bin").exists()
    assert not (tmp_path / "out" / "b.bin.part").exists()
    with pytest.raises(RuntimeError, match="Could not download"):
        nb.download_file((tmp_path / "missing.bin").resolve().as_uri(), tmp_path / "out" / "c.bin")
    assert not (tmp_path / "out" / "c.bin").exists()
