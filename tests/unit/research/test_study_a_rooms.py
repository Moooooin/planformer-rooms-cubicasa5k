"""Unit tests of the Study A rooms comparison (research/experiments/study_a_rooms.py)."""

import json

import numpy as np
import orjson
import pytest

from research.experiments import study_a_rooms
from trajanos.core.errors import InvalidInput

# Test ids and their original ids (house * 10 + floor): houses 1 and 3 have several floors
MAPPING = {"10": 1, "11": 2, "20": 3, "30": 4, "31": 5, "32": 6}
SQUARE = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]


def stand_in(predictions, annotations, wd_centre_lines=True):
    """Every precision and recall is 10 points per predicted room (one image at a time)."""
    value = min(100.0, 10.0 * len(predictions[0]["rooms"]))
    return {f"{n}_{part}": value for n in study_a_rooms.NAMES for part in ("precision", "recall")}


def full_f1(rooms):
    """Official F1 (percent) when precision = recall = 10 points per room on every image."""
    mean = np.mean([min(100.0, 10.0 * n) for n in rooms]) / 100
    return 100 * 2 * mean * mean / (2 * mean + study_a_rooms.F1_EPS)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A 6-image test split, a Raster2Seq eval folder and a function writing PlanFormer runs."""
    data = tmp_path / "cubicasa5k_r2s"
    (data / "test").mkdir(parents=True)
    (data / "coco" / "annotations").mkdir(parents=True)
    records = [{"image_id": str(i)} for i in MAPPING.values()]
    (data / "test" / "annotations.json").write_text(json.dumps({"images": records}))
    (data / "coco" / "annotations" / "test_image_id_mapping.json").write_text(json.dumps(MAPPING))
    monkeypatch.setattr(study_a_rooms, "ROOM_DATASET_DIR", data)
    monkeypatch.setattr(study_a_rooms, "score", stand_in)
    monkeypatch.setattr(study_a_rooms, "BOOT_N", 500)
    monkeypatch.setattr("research.baselines.raster2seq.PRODUCT_MODE", False)  # Research run

    r2s_rooms = [7, 8, 9, 8, 7, 9]
    r2s = tmp_path / "r2s"
    (r2s / "jsons").mkdir(parents=True)
    for image_id, n in zip(MAPPING.values(), r2s_rooms, strict=True):
        items = [{"segmentation": SQUARE, "category_id": 1}] * n
        (r2s / "jsons" / f"{image_id:05d}.json").write_text(json.dumps(items))
    (r2s / "reproduction.json").write_text(json.dumps({"room_f1": full_f1(r2s_rooms)}))

    def run(name, seed, rooms, test_hash="h"):
        """A tested PlanFormer run folder with rooms[i] predicted rooms on image i."""
        folder = tmp_path / name
        folder.mkdir()
        predictions = [{"image_id": str(i), "rooms": [{"polygon": SQUARE, "category": 1}] * n,
                        "openings": []} for i, n in zip(MAPPING.values(), rooms, strict=True)]
        (folder / "predictions_test.json").write_bytes(orjson.dumps(predictions))
        metrics = dict.fromkeys(study_a_rooms.OFFICIAL, full_f1(rooms))
        (folder / "test.json").write_text(json.dumps(
            {"experiment": "rooms_convnext", "seed": seed, "test_hash": test_hash,
             "metrics": metrics}))
        return folder

    return r2s, r2s_rooms, run


def test_paired_comparison_and_decision(setup):
    """TU-ROOM-09 (M2): Paired by building; equal methods differ by 0, better ones are superior."""
    r2s, r2s_rooms, run = setup
    same = study_a_rooms.compare([run("same-s42", 42, r2s_rooms)], r2s)
    row = same["metrics"]["room_f1"]
    assert row["difference_ci95"] == [0.0, 0.0] and same["buildings"] == 3
    assert same["non_inferior"] and not same["superior"]

    better = [run("better-s42", 42, [10] * 6), run("better-s43", 43, [9, 10, 10, 9, 10, 10])]
    result = study_a_rooms.compare(better, r2s)
    row = result["metrics"]["room_f1"]
    assert row["planformer"] == pytest.approx((full_f1([10] * 6)
                                               + full_f1([9, 10, 10, 9, 10, 10])) / 2)
    assert row["difference_ci95"][0] > 0 and result["superior"]

    worse = study_a_rooms.compare([run("worse-s42", 42, [5] * 6)], r2s)
    assert not worse["non_inferior"]


def test_refuses_inconsistent_runs(setup):
    """TU-ROOM-10 (M2): Mixed test splits, repeated seeds or edited test.json are refused."""
    r2s, r2s_rooms, run = setup
    with pytest.raises(InvalidInput, match="test split"):
        study_a_rooms.compare([run("a-s42", 42, r2s_rooms), run("b-s43", 43, r2s_rooms, "x")], r2s)
    with pytest.raises(InvalidInput, match="seed"):
        study_a_rooms.compare([run("c-s42", 42, r2s_rooms), run("d-s42", 42, r2s_rooms)], r2s)
    edited = run("e-s42", 42, r2s_rooms)
    test = json.loads((edited / "test.json").read_text())
    test["metrics"]["room_f1"] += 1
    (edited / "test.json").write_text(json.dumps(test))
    with pytest.raises(InvalidInput, match="reproduce"):
        study_a_rooms.compare([edited], r2s)
