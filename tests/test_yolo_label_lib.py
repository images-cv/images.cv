"""Unit tests for the YOLO label parsing and geometry code of notebooks 02 and 03,
and for the code-generated geometry fixture. No Ultralytics needed."""
import json
import math

import pytest

pytest.importorskip("nbformat")
np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("yaml")

from PIL import Image  # noqa: E402

from yolo_nb_testutil import NB02, NB03, label_lib_source, load_fixture_module, load_label_lib  # noqa: E402


@pytest.fixture(scope="module")
def lib():
    return load_label_lib(NB02)


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("yolo_geometry")
    load_fixture_module().build_fixture(out)
    return out


def test_both_notebooks_share_the_same_label_lib():
    assert label_lib_source(NB02) == label_lib_source(NB03)


# --- detection rows ---------------------------------------------------------

def test_parse_detect_valid_rows_and_blank_lines(lib):
    rows, problems = lib["parse_yolo_labels"]("0 0.5 0.5 0.2 0.4\n\n1 0.1 0.2 0.2 0.4\n", "detect", 2)
    assert problems == []
    assert rows == [{"cls": 0, "box": (0.5, 0.5, 0.2, 0.4)}, {"cls": 1, "box": (0.1, 0.2, 0.2, 0.4)}]


def test_empty_file_is_a_negative_not_a_problem(lib):
    assert lib["parse_yolo_labels"]("", "detect") == ([], [])
    assert lib["parse_yolo_labels"]("\n  \n", "segment") == ([], [])


@pytest.mark.parametrize("text, fragment", [
    ("0 0.5 0.5 0.2", "expected 5 values"),
    ("0 0.1 0.1 0.2 0.1 0.2 0.3", "looks like a polygon row"),
    ("0 50 60 20 30", "fractions between 0 and 1"),
    ("0 0.5 0.5 0 0.3", "greater than 0"),
    ("0 0.95 0.5 0.2 0.2", "outside the image"),
    ("3 0.5 0.5 0.2 0.2", "only 2 class name(s)"),
    ("0.5 0.5 0.5 0.2 0.2", "not a whole number"),
    ("-1 0.5 0.5 0.2 0.2", "not a whole number"),
    ("cat 0.5 0.5 0.2 0.2", "not all values are numbers"),
    ("0 nan 0.5 0.2 0.2", "inf or nan"),
])
def test_parse_detect_rejects_bad_rows(lib, text, fragment):
    rows, problems = lib["parse_yolo_labels"](text, "detect", 2)
    assert rows == []
    assert len(problems) == 1 and fragment in problems[0], problems


def test_parse_tolerates_tiny_rounding_overshoot(lib):
    rows, problems = lib["parse_yolo_labels"]("0 0.5 0.5 1.0004 0.2", "detect")
    assert problems == [] and len(rows) == 1


# --- segmentation rows ------------------------------------------------------

def test_parse_segment_valid_polygon(lib):
    rows, problems = lib["parse_yolo_labels"]("1 0.1 0.1 0.9 0.1 0.5 0.8", "segment", 2)
    assert problems == []
    assert rows == [{"cls": 1, "points": [(0.1, 0.1), (0.9, 0.1), (0.5, 0.8)]}]


@pytest.mark.parametrize("text, fragment", [
    ("0 0.5 0.5 0.2 0.2", "this is a box row"),
    ("0 0.1 0.1 0.9 0.1", "at least 3 x,y pairs"),
    ("0 0.1 0.1 0.9 0.1 0.5", "at least 3 x,y pairs"),
    ("0 0.1 0.1 0.5 0.5 0.9 0.9", "zero area"),
    ("0 0.1 0.1 1.5 0.1 0.5 0.8", "fractions between 0 and 1"),
])
def test_parse_segment_rejects_bad_rows(lib, text, fragment):
    rows, problems = lib["parse_yolo_labels"](text, "segment", 1)
    assert rows == []
    assert len(problems) == 1 and fragment in problems[0], problems


def test_parse_rejects_unknown_task(lib):
    with pytest.raises(ValueError):
        lib["parse_yolo_labels"]("0 0.5 0.5 0.1 0.1", "classify")


# --- geometry ---------------------------------------------------------------

def test_box_conversions_round_trip(lib):
    xyxy = lib["yolo_box_to_xyxy"]((0.638, 0.55942, 0.38, 0.881159), 500, 345)
    assert xyxy == pytest.approx((224.0, 41.0, 414.0, 345.0), abs=1e-3)
    assert lib["xyxy_to_yolo_box"](xyxy, 500, 345) == pytest.approx((0.638, 0.55942, 0.38, 0.881159))


def test_polygon_area_bbox_and_rasterization(lib):
    square = [(10, 20), (50, 20), (50, 60), (10, 60)]
    assert lib["polygon_area"](square) == 1600
    assert lib["polygon_area"]([(0, 0), (4, 0), (0, 3)]) == 6
    assert lib["polygon_area"]([(0, 0), (1, 1)]) == 0
    assert lib["polygon_box"](square) == (10, 20, 50, 60)
    mask = lib["rasterize_polygon"](square, 64, 80)
    assert mask.shape == (80, 64) and mask.dtype == bool
    ys, xs = np.nonzero(mask)
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == (10, 20, 50, 60)
    assert mask.sum() == 41 * 41  # Pillow fills edge pixels on both sides


def test_iou_functions(lib):
    assert lib["box_iou"]((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert lib["box_iou"]((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert lib["box_iou"]((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[:2] = True
    b[1:3] = True
    assert lib["mask_iou"](a, b) == pytest.approx(4 / 12)
    assert lib["mask_iou"](np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 0


def test_match_by_iou_is_one_to_one_and_class_aware(lib):
    gt = [(0, (0, 0, 10, 10)), (0, (20, 20, 30, 30)), (1, (40, 40, 50, 50))]
    pred = [(0, (1, 1, 10, 10)), (0, (0, 0, 9, 9)), (0, (40, 40, 50, 50)), (0, (100, 100, 110, 110))]
    matches, missed, extra = lib["match_by_iou"](gt, pred, lib["box_iou"], 0.5)
    assert [(g, p) for g, p, _ in matches] == [(0, 0)]
    assert missed == [1, 2]          # gt 2 has class 1; the class-0 prediction there does not count
    assert extra == [1, 2, 3]        # pred 1 duplicates gt 0, which is already matched


def test_format_label_row_is_canonical_and_clamped(lib):
    assert lib["format_label_row"]({"cls": 2, "box": (0.5, 0.25, 1.0004, 0.1)}) == "2 0.500000 0.250000 1.000000 0.100000"
    assert lib["format_label_row"]({"cls": 0, "points": [(0.1, 0.2), (0.3, -0.0002), (0.5, 0.6)]}) == \
        "0 0.100000 0.200000 0.300000 0.000000 0.500000 0.600000"


# --- folder layouts ---------------------------------------------------------

@pytest.mark.parametrize("rel, label_rel, split", [
    ("images/train/a.jpg", "labels/train/a.txt", "train"),        # Ultralytics
    ("valid/images/a.jpg", "valid/labels/a.txt", "val"),          # common export layout
    ("cat_sample/images/a.jpg", "cat_sample/labels/a.txt", None),  # images.cv package
    ("images/a.png", "labels/a.txt", None),
])
def test_label_path_and_split_hint(lib, tmp_path, rel, label_rel, split):
    image = tmp_path / rel
    assert lib["label_path_for"](image, tmp_path) == tmp_path / label_rel
    assert lib["split_hint_for"](image, tmp_path) == split


def test_label_path_needs_an_images_folder(lib, tmp_path):
    assert lib["label_path_for"](tmp_path / "photos" / "a.jpg", tmp_path) is None


def test_read_class_names_list_and_dict(lib, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "data.yaml").write_text("names:\n  0: cat\n  1: dog\n", encoding="utf-8")
    assert lib["read_class_names"](tmp_path)[0] == ["cat", "dog"]
    (tmp_path / "data.yaml").write_text('names: ["x", "y", "z"]\n', encoding="utf-8")
    assert lib["read_class_names"](tmp_path)[0] == ["x", "y", "z"]  # shallowest file wins
    (tmp_path / "data.yaml").write_text("names:\n  0: a\n  2: c\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without gaps"):
        lib["read_class_names"](tmp_path)


# --- the code-generated fixture -------------------------------------------

def test_fixture_is_deterministic(tmp_path):
    module = load_fixture_module()
    a, b = tmp_path / "a", tmp_path / "b"
    module.build_fixture(a)
    module.build_fixture(b)
    for sub in ("labels", "yolo_segments"):
        for f in sorted((a / sub).glob("*.txt")):
            assert f.read_bytes() == (b / sub / f.name).read_bytes()
    for f in sorted((a / "images").glob("*.png")):
        assert np.array_equal(np.array(Image.open(f)), np.array(Image.open(b / "images" / f.name)))


def test_fixture_geometry_round_trips_through_the_parser(lib, fixture_dir):
    geometry = json.loads((fixture_dir / "geometry.json").read_text(encoding="utf-8"))
    assert "engineering test fixture" in geometry["data_type"]
    for task, folder in (("detect", "labels"), ("segment", "yolo_segments")):
        index = lib["index_yolo_dataset"](fixture_dir, task, [folder])
        assert index["class_names"] == ["rectangle", "ellipse", "triangle"]
        assert index["orphan_labels"] == []
        status = {r["image_path"].stem: r["status"] for r in index["records"]}
        assert sum(s == "labeled" for s in status.values()) == 12
        assert sum(s == "negative" for s in status.values()) == 4
        for rec in index["records"]:
            truth = geometry["images"][rec["image_path"].stem]
            W, H = truth["width"], truth["height"]
            assert (rec["width"], rec["height"]) == (W, H)
            assert len(rec["rows"]) == len(truth["instances"])
            for row, inst in zip(rec["rows"], truth["instances"]):
                assert row["cls"] == inst["class_id"]
                if task == "detect":
                    got = lib["yolo_box_to_xyxy"](row["box"], W, H)
                else:
                    pts = lib["polygon_to_pixels"](row["points"], W, H)
                    assert [v for p in pts for v in p] == pytest.approx(
                        [v for p in inst["polygon_px"] for v in p], abs=1e-3)
                    got = lib["polygon_box"](pts)
                assert got == pytest.approx(inst["box_xyxy_px"], abs=1e-3)


def test_fixture_masks_match_polygons_and_keep_touching_instances_apart(lib, fixture_dir):
    geometry = json.loads((fixture_dir / "geometry.json").read_text(encoding="utf-8"))
    multi = {k: v for k, v in geometry["images"].items() if len(v["instances"]) >= 2}
    assert len(multi) >= 2
    for image_id, truth in geometry["images"].items():
        W, H = truth["width"], truth["height"]
        masks = []
        for inst in truth["instances"]:
            arr = np.array(Image.open(fixture_dir / inst["mask"]))
            assert arr.shape == (H, W) and set(np.unique(arr)) <= {0, 255}
            raster = lib["rasterize_polygon"](inst["polygon_px"], W, H)
            assert lib["mask_iou"](arr > 0, raster) == 1.0
            masks.append(arr > 0)
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                assert lib["mask_iou"](masks[i], masks[j]) < 0.05  # separate instances
    # geo_04: two touching rectangles of the same class, still two rows and two masks
    touching = geometry["images"]["geo_04"]["instances"]
    assert [i["class_id"] for i in touching] == [0, 0]
    assert touching[0]["box_xyxy_px"][2] == touching[1]["box_xyxy_px"][0]
    assert len((fixture_dir / "yolo_segments" / "geo_04.txt").read_text().splitlines()) == 2


def test_missing_label_is_not_a_negative_and_orphans_are_found(lib, tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / "images").mkdir(exist_ok=True)
        Image.new("RGB", (40, 30), (128, 128, 128)).save(tmp_path / "images" / f"{name}.jpg")
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (tmp_path / "labels" / "b.txt").write_text("")
    (tmp_path / "labels" / "zz.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    index = lib["index_yolo_dataset"](tmp_path, "detect", ["labels"])
    status = {r["image_path"].stem: r["status"] for r in index["records"]}
    assert status == {"a": "labeled", "b": "negative", "c": "missing"}
    assert index["orphan_labels"] == ["labels/zz.txt"]
    assert index["class_names"] is None and index["max_class_id"] == 0  # names are never invented
    named = lib["index_yolo_dataset"](tmp_path, "detect", ["labels"], ["cat"])
    assert named["class_names"] == ["cat"] and named["names_file"] is None


def test_index_reports_polygon_rows_in_a_detection_dataset(lib, fixture_dir):
    index = lib["index_yolo_dataset"](fixture_dir, "detect", ["yolo_segments"])
    invalid = [r for r in index["records"] if r["status"] == "invalid"]
    assert len(invalid) == 12
    assert all("polygon row" in r["problems"][0] for r in invalid)


def test_draw_instances_draws_every_row(lib, fixture_dir):
    index = lib["index_yolo_dataset"](fixture_dir, "segment", ["yolo_segments"])
    for rec in index["records"]:
        image, drawn = lib["draw_instances"](rec["image_path"], rec["rows"], index["class_names"], "instance")
        assert drawn == len(rec["rows"])
        assert image.size == (rec["width"], rec["height"]) and image.mode == "RGB"
    assert not math.isnan(lib["EDGE_TOL"])
