"""Unit tests of the exploratory room-area analysis (research/experiments/study_a_area.py)."""

import json

import numpy as np
import orjson
import pytest

from research.experiments import planformer_rooms, study_a_area, study_a_rooms
from trajanos.core.errors import InvalidInput

# Test ids and their original ids (house * 10 + floor): house 1 has two floors
MAPPING = {"10": 1, "11": 2, "20": 3, "30": 4}


def box(x, y, w, h):
    """Axis-aligned rectangle as a point list."""
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def rooms(*boxes):
    """Room records of rectangles (category 1)."""
    return [{"polygon": box(*b), "category": 1} for b in boxes]


def test_matching_errors_and_union():
    """TU-ROOM-20 (M3): IoU > 0.5 one to one (0.5 itself unmatched), exact errors, plan union."""
    record = {"rooms": rooms((0, 0, 10, 10), (20, 0, 10, 10), (40, 0, 10, 10))}
    # IoU 100/110 -> matched with error 0.1; IoU 0.25 and exactly 0.5 -> unmatched; the 5 x 5
    # room is below the evaluator's 100 px^2 and dropped before matching and union
    prediction = {"rooms": rooms((0, 0, 10, 11), (26, 0, 10, 10), (40, 0, 10, 20), (60, 0, 5, 5)),
                  "openings": []}
    errors, count, union = study_a_area.image_errors(record, prediction)
    assert errors == pytest.approx([0.1])
    assert count == 3
    assert union == pytest.approx((110 + 100 + 200 - 300) / 300)


def test_figures_and_weights():
    """TU-ROOM-21 (M3): Shares, lower median and plan figures by hand; weights resample plans."""
    raw = {"errors": np.array([0.01, 0.025, 0.05]), "image": np.array([0, 0, 1]),
           "rooms": np.array([2.0, 3.0]), "union": np.array([0.02, 0.10])}
    point = study_a_area.point(raw)
    assert point["found"] == pytest.approx(3 / 5)
    assert point["matched_within_0.02"] == pytest.approx(1 / 3)
    assert point["matched_within_0.03"] == pytest.approx(2 / 3)
    assert point["rooms_within_target"] == pytest.approx(2 / 5)
    assert point["median_error"] == pytest.approx(0.025)
    assert point["plans_union_within_target"] == pytest.approx(0.5)
    assert point["plans_all_within_target"] == pytest.approx(0.5)
    assert (point["matched_rooms"], point["gt_rooms"]) == (3, 5)

    # Plan 1 drawn twice, plan 0 once: rooms weigh by their plan
    weighted = study_a_area.stats(raw, np.array([[1.0, 2.0], [2.0, 0.0]]))
    assert weighted["found"] == pytest.approx([4 / 8, 1.0])
    assert weighted["median_error"] == pytest.approx([0.025, 0.01])
    assert weighted["plans_all_within_target"] == pytest.approx([1 / 3, 1.0])


def test_resolution_floor():
    """TU-ROOM-22 (M3): Outward offsets of squares change the area by (s + 2d)^2 / s^2 - 1."""
    records = [{"rooms": rooms((0, 0, 40, 40), (100, 0, 400, 400))}]
    floor = study_a_area.resolution_floor(records)
    small, large = 41**2 / 40**2 - 1, 401**2 / 400**2 - 1
    assert floor["0.5"]["over_target"] == pytest.approx(0.5)
    assert floor["0.5"]["median_change"] == pytest.approx((small + large) / 2)
    assert floor["1"]["median_change"] == pytest.approx((42**2 / 40**2 + 402**2 / 400**2) / 2 - 1)


@pytest.fixture
def split(tmp_path, monkeypatch):
    """A 4-image test split, overlap file and a function writing runs and Raster2Seq folders."""
    data = tmp_path / "cubicasa5k_r2s"
    (data / "test").mkdir(parents=True)
    (data / "coco" / "annotations").mkdir(parents=True)
    records = [{"image_id": str(i), "rooms": rooms((0, 0, 20, 20), (20, 0, 20, 20)),
                "openings": []} for i in MAPPING.values()]
    (data / "test" / "annotations.json").write_text(json.dumps({"images": records}))
    (data / "coco" / "annotations" / "test_image_id_mapping.json").write_text(json.dumps(MAPPING))
    for module in (study_a_area, planformer_rooms):
        monkeypatch.setattr(module, "ROOM_DATASET_DIR", data)
    finalist = tmp_path / "finalist.json"
    finalist.write_text(json.dumps({"experiment": "rooms_convnext"}))
    monkeypatch.setattr(study_a_rooms, "FINALIST", finalist)
    monkeypatch.setattr(study_a_rooms, "RUN_SEEDS", (42, 43))
    monkeypatch.setattr(study_a_rooms, "BOOT_N", 200)
    overlap = tmp_path / "overlap.json"
    overlap.write_text(json.dumps({"seen": [], "test_pairs": [["3", "4"]]}))
    monkeypatch.setattr("research.baselines.raster2seq.PRODUCT_MODE", False)  # Research run

    def predictions(widths):
        """Per image: the first GT room exactly and the second with width widths[i]."""
        return [{"image_id": str(i), "rooms": rooms((0, 0, 20, 20), (20, 0, w, 20)),
                 "openings": []} for i, w in zip(MAPPING.values(), widths, strict=True)]

    def folder(name, widths, seed=None):
        """A tested run folder (seed given) or a Raster2Seq eval folder."""
        path = tmp_path / name
        path.mkdir()
        if seed is None:
            (path / "predictions.json").write_bytes(orjson.dumps(predictions(widths)))
            return path
        (path / "predictions_test.json").write_bytes(orjson.dumps(predictions(widths)))
        (path / "test.json").write_text(json.dumps(
            {"experiment": "rooms_convnext", "seed": seed, "test_hash": "h"}))
        return path

    return folder, overlap


def test_paired_analysis(split):
    """TU-ROOM-23 (M3): Equal methods differ by 0; seeds averaged; worse Raster2Seq -> positive."""
    folder, overlap = split
    exact = [folder("a-s42", [20, 20, 20, 20], 42), folder("a-s43", [20, 20, 20, 20], 43)]
    same = study_a_area.analyse(exact, folder("same", [20, 20, 20, 20]), overlap)
    assert same["exploratory"].startswith("not pre-registered")
    assert same["paired"]["rooms_within_target"]["difference_ci95"] == [0.0, 0.0]
    assert same["paired"]["median_error"]["difference"] == pytest.approx(0.0)

    # Seed 43 5 % too wide on one room, Raster2Seq 10 % too wide on every second room
    runs = [exact[0], folder("b-s43", [20, 20, 20, 21], 43)]
    worse = study_a_area.analyse(runs, folder("worse", [22, 22, 22, 22]), overlap)
    assert worse["seeds"]["b-s43"]["rooms_within_target"] == pytest.approx(7 / 8)
    assert worse["planformer"]["rooms_within_target"]["range"] == pytest.approx([7 / 8, 1.0])
    row = worse["paired"]["rooms_within_target"]
    assert (row["planformer"], row["raster2seq"]) == pytest.approx((15 / 16, 0.5))
    assert row["difference"] == pytest.approx(7 / 16)
    assert row["difference_ci95"][0] > 0
    assert worse["replicates"] == study_a_rooms.BOOT_N

    # Every test image needs a prediction
    gap = folder("gap", [20, 20, 20, 20])
    entries = orjson.loads((gap / "predictions.json").read_bytes())[:-1]
    (gap / "predictions.json").write_bytes(orjson.dumps(entries))
    with pytest.raises(InvalidInput, match="without a prediction"):
        study_a_area.analyse(runs, gap, overlap)
