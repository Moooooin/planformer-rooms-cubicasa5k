"""Unit tests for official-protocol floor-plan scoring (research/benchmarks/floorplan_eval.py)."""

import copy

import numpy as np
import pytest

from research.benchmarks import floorplan_eval
from trajanos.core.errors import InvalidInput

pytestmark = pytest.mark.skipif(
    not (floorplan_eval.R2S_DIR / "evaluations").is_dir(),
    reason="no vendored Raster2Seq checkout (research/baselines/setup_raster2seq.sh)",
)


def rect(x0, y0, x1, y1):
    """Axis-aligned rectangle as a corner list."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def toy_annotations():
    """Two scenes: four rooms with a door and a window, and two rooms with one door."""
    scene_a = {
        "index": 0, "image_id": 7, "file_name": "00007.png",
        "rooms": [
            {"polygon": rect(20, 20, 120, 120), "category": 2},
            {"polygon": rect(120, 20, 220, 120), "category": 3},
            {"polygon": rect(20, 120, 120, 220), "category": 1},
            {"polygon": rect(120, 120, 220, 220), "category": 4},
        ],
        "openings": [
            {"polygon": rect(60, 118, 90, 122), "category": 10},
            {"polygon": rect(150, 18, 190, 22), "category": 9},
        ],
    }
    scene_b = {
        "index": 1, "image_id": 9, "file_name": "00009.png",
        "rooms": [
            {"polygon": rect(30, 30, 130.6, 200), "category": 2},
            {"polygon": rect(130.6, 30, 230, 200), "category": 6},
        ],
        "openings": [{"polygon": rect(128, 80, 132, 110), "category": 10}],
    }
    return {"split": "test", "images": [scene_a, scene_b]}


def gt_as_predictions(annotations):
    """Every ground-truth image as a prediction."""
    return [{"image_id": image["image_id"], "rooms": copy.deepcopy(image["rooms"]),
             "openings": copy.deepcopy(image["openings"])} for image in annotations["images"]]


def test_gt_as_prediction_scores_100():
    """TU-EVAL-01 (M1): Ground truth as prediction gives 100.0 on every metric."""
    annotations = toy_annotations()
    result = floorplan_eval.score(gt_as_predictions(annotations), annotations)

    assert result["images"] == 2
    for name in floorplan_eval.METRICS.values():
        for kind in ("precision", "recall", "f1"):
            assert round(result[f"{name}_{kind}"], 1) == 100.0, f"{name}_{kind}"
    assert [round(f1, 1) for f1 in result["per_scene_room_f1"]] == [100.0, 100.0]


def test_missing_room_recall():
    """TU-EVAL-02 (M1): One missed room of four gives the hand-computed macro recall."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)
    del predictions[0]["rooms"][3]
    result = floorplan_eval.score(predictions, annotations)

    # Scene recall = matched / (gt + 1e-4); the dataset value is the mean over scenes
    recall = (3 / (4 + 1e-4) + 2 / (2 + 1e-4)) / 2
    assert result["room_recall"] == pytest.approx(100 * recall, abs=1e-9)
    assert result["room_precision"] == pytest.approx(100.0, abs=1e-9)
    f1 = 2 * recall / (1 + recall + 1e-5)
    assert result["room_f1"] == pytest.approx(100 * f1, abs=1e-9)


def test_corner_beyond_tolerance():
    """TU-EVAL-03 (M1): A corner moved 11 px fails the corner and angle metrics, not the room."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)
    predictions[0]["rooms"][0]["polygon"][0] = [31, 20]  # 11 px from (20, 20), IoU still > 0.5
    result = floorplan_eval.score(predictions, annotations)

    assert result["room_precision"] == pytest.approx(100.0)
    corner_precision = (15 / 16 + 1) / 2
    assert result["corner_precision"] == pytest.approx(100 * corner_precision, abs=1e-9)
    assert result["angle_precision"] < result["corner_precision"]

    # 10 px is still inside the official radius
    predictions[0]["rooms"][0]["polygon"][0] = [30, 20]
    result = floorplan_eval.score(predictions, annotations)
    assert result["corner_precision"] == pytest.approx(100.0)


def test_door_window_lines():
    """TU-EVAL-04 (M1): Openings match by two endpoints within 10 px, either order, same class."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)

    # 2-point lines whose ends lie within 10 px of the GT's first two corners, one reversed
    predictions[0]["openings"] = [
        {"polygon": [[64, 120], [88, 120]], "category": 10},
        {"polygon": [[190, 20], [150, 20]], "category": 9},
    ]
    predictions[1]["openings"] = [{"polygon": [[130, 80], [132, 80]], "category": 10}]
    result = floorplan_eval.score(predictions, annotations)
    assert result["window_door_precision"] == pytest.approx(100.0)

    # Wrong class or an end beyond 10 px -> no match
    predictions[0]["openings"][0]["category"] = 9
    predictions[0]["openings"][1]["polygon"] = [[150, 20], [201, 20]]
    result = floorplan_eval.score(predictions, annotations)
    assert result["window_door_precision"] == pytest.approx(100 * (0 / 2 + 1) / 2)


def test_room_filters_and_semantics():
    """TU-EVAL-05 (M1): Rooms under 100 px^2 are dropped; a wrong class costs only room_sem."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)
    predictions[0]["rooms"].append({"polygon": rect(0, 0, 9, 9), "category": 2})  # 81 px^2
    predictions[1]["rooms"][1]["category"] = 3
    result = floorplan_eval.score(predictions, annotations)

    assert result["room_precision"] == pytest.approx(100.0)
    assert result["room_sem_precision"] == pytest.approx(100 * (1 + 1 / 2) / 2)


def test_missing_and_unknown_images():
    """TU-EVAL-06 (M1): A missing image scores as empty; an unknown image id raises."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)[:1]
    result = floorplan_eval.score(predictions, annotations)
    assert result["room_recall"] == pytest.approx(100 * (4 / (4 + 1e-4)) / 2)
    assert result["per_scene_room_f1"][1] == 0.0

    predictions.append({"image_id": 123, "rooms": [], "openings": []})
    with pytest.raises(InvalidInput):
        floorplan_eval.score(predictions, annotations)


def test_door_window_centre_lines():
    """TU-EVAL-07 (M1): With wd_centre_lines the GT rectangles become wd2line centre lines."""
    annotations = toy_annotations()
    predictions = gt_as_predictions(annotations)
    predictions[0]["openings"] = [
        {"polygon": [[60, 120], [90, 120]], "category": 10},
        {"polygon": [[190, 20], [150, 20]], "category": 9},
    ]
    predictions[1]["openings"] = [{"polygon": [[130, 80], [130, 110]], "category": 10}]

    # Released protocol: the vertical door's first two corners are its short top side -> missed
    result = floorplan_eval.score(predictions, annotations)
    assert result["window_door_precision"] == pytest.approx(100 * (1 + 0) / 2)
    result = floorplan_eval.score(predictions, annotations, wd_centre_lines=True)
    assert result["window_door_precision"] == pytest.approx(100.0)
    np.testing.assert_allclose(floorplan_eval.centre_line(rect(60, 118, 90, 122) + [[60, 118]]),
                               [[90, 120], [60, 120]])
