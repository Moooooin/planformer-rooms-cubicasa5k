"""Unit tests for the research-only Raster2Seq wrapper (research/baselines/raster2seq.py)."""

import json

import numpy as np
import pytest

from research.baselines import raster2seq
from research.benchmarks import floorplan_eval
from tests.unit.research.test_floorplan_eval import gt_as_predictions, toy_annotations
from trajanos.core.errors import LicenceViolation
from trajanos.models.perception_interface.candidates import validate_graph

SHEET = {"document": "doc", "sheet": 1, "frame": "sheet_px", "size": (512, 256), "dpi": None,
         "scales": [], "plan_type": "floor_plan", "plot_scale": None}

# Official --save_pred output of one image (256 frame): two rooms, a door and a window
OUTPUT = [
    {"segmentation": [[10.0, 70.0], [10.0, 180.0], [120.0, 180.0], [120.0, 70.0]],
     "category_id": 2},
    {"segmentation": [[120.0, 70.0], [120.0, 180.0], [250.0, 180.0]], "category_id": 4},
    {"segmentation": [[40.0, 70.0], [60.0, 70.0]], "category_id": 10},
    {"segmentation": [[250.0, 100.0], [250.0, 130.0]], "category_id": 9},
]


def test_refused_in_product_mode(monkeypatch):
    """TU-BASE-10 (M1): Every entry point raises LicenceViolation when PRODUCT_MODE is on."""
    monkeypatch.setattr(raster2seq, "PRODUCT_MODE", True)
    calls = (
        raster2seq.require_research_mode, raster2seq.load_model,
        lambda: raster2seq.predict({"image": None, "sheet": SHEET}, {}),
        raster2seq.reproduce_cubicasa,
    )
    for call in calls:
        with pytest.raises(LicenceViolation):
            call()


def test_output_conversion():
    """TU-BASE-11 (M1): A stored official output converts to Polygons and a CandidateGraph."""
    converted = raster2seq.to_polygons(OUTPUT, SHEET)

    # 512 x 256 sheet -> scale 0.5, resized 256 x 128, padded 64 px on top
    rooms = converted["rooms"]
    assert rooms.offsets.tolist() == [0, 4, 7]
    assert rooms.parent.tolist() == [-1, -1]
    np.testing.assert_allclose(rooms.xy[:4], [[20, 12], [20, 232], [240, 232], [240, 12]])
    assert converted["room_classes"] == ["Living Room", "Bath"]
    np.testing.assert_allclose(converted["openings"], [[80, 12, 120, 12], [500, 72, 500, 132]])
    assert converted["opening_classes"] == ["Door", "Window"]
    assert converted["walls"].shape == (7, 4)
    np.testing.assert_allclose(converted["walls"][3], [240, 12, 20, 12])  # Ring closes

    graph = raster2seq.to_candidate_graph(rooms, SHEET)
    validate_graph(graph)
    assert graph.source == f"raster2seq@{raster2seq.R2S_COMMIT}"
    assert graph.edge_dst.tolist() == [0, 0, 0, 0, 1, 1, 1]

    # The same output in the floorplan_eval format: rooms by 3+ points, openings by 2
    prediction = raster2seq.to_eval_format(OUTPUT, 7)
    assert [len(r["polygon"]) for r in prediction["rooms"]] == [4, 3]
    assert [o["category"] for o in prediction["openings"]] == [10, 9]


@pytest.mark.skipif(not (floorplan_eval.R2S_DIR / "evaluations").is_dir(),
                    reason="no vendored Raster2Seq checkout (setup_raster2seq.sh)")
def test_protocol_reproduction_metadata(monkeypatch, tmp_path):
    """TU-BASE-12 (M1): reproduce_cubicasa reports ours and the published 88.7 side by side."""
    monkeypatch.setattr(raster2seq, "PRODUCT_MODE", False)
    monkeypatch.setattr(raster2seq, "DATASET_DIR", tmp_path / "data")
    monkeypatch.setattr(raster2seq, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(raster2seq, "CHECKPOINT_DIR", tmp_path / "checkpoints")

    # Toy dataset, checkpoint config and an official run that saves GT-as-prediction outputs
    annotations = toy_annotations()
    (tmp_path / "data" / "test").mkdir(parents=True)
    (tmp_path / "data" / "test" / "annotations.json").write_text(json.dumps(annotations))
    (tmp_path / "data" / "coco" / "annotations").mkdir(parents=True)
    (tmp_path / "data" / "coco" / "annotations" / "test.json").write_text("{}")
    (tmp_path / "checkpoints" / "cubicasa5k").mkdir(parents=True)
    config = {"inference_args": {"dataset_name": "cubicasa", "poly2seq": True, "seq_len": 512}}
    (tmp_path / "checkpoints" / "cubicasa5k" / "config.json").write_text(json.dumps(config))
    commands = []

    def fake_run(command, cwd, check, env, capture_output=False, text=False):
        """Official eval.py stand-in: per-image JSONs and results.txt in --output_dir."""
        commands.append(command)
        if command[1] == "-c":  # COUNT_SCRIPT with the official flags
            counts = {"parameters": 40, "trainable_parameters": 16}
            return raster2seq.subprocess.CompletedProcess(command, 0, json.dumps(counts), "")
        out_dir = tmp_path / "runs" / next(a for a in command if "--output_dir" in a).split("/")[-1]
        (out_dir / "jsons").mkdir(parents=True)
        predictions = gt_as_predictions(annotations)
        for prediction in predictions:
            items = prediction["rooms"] + prediction["openings"][:1]
            output = [{"segmentation": item["polygon"][:2] if item["category"] > 8
                       else item["polygon"], "category_id": item["category"]} for item in items]
            (out_dir / "jsons" / f"{prediction['image_id']:05d}.json").write_text(
                json.dumps(output))
        rescored = [raster2seq.to_eval_format(json.loads(f.read_text()), int(f.stem))
                    for f in sorted((out_dir / "jsons").glob("*.json"))]
        official = floorplan_eval.score(rescored, annotations)["official"]
        (out_dir / "results.txt").write_text(json.dumps(official))

    monkeypatch.setattr(raster2seq.subprocess, "run", fake_run)
    result = raster2seq.reproduce_cubicasa(device="cpu")

    assert "--poly2seq" in commands[0] and "--seq_len=512" in commands[0]
    assert "--device=cpu" in commands[0] and "--eval_set=test" in commands[0]
    assert result["published"] == 88.7 and result["identical"] and result["images"] == 2
    assert result["room_f1"] == pytest.approx(result["official_room_f1"])
    assert result["commit"] == raster2seq.R2S_COMMIT
    assert result["revision"] == raster2seq.R2S_REVISION
    assert result["preprocessing_hash"].startswith("sha256:")
    assert result["metrics"]["room"]["published"] == [89.3, 88.0, 88.7]
    assert set(result["metrics"]) == {"room", "corner", "angle", "room_sem", "window_door"}
    assert (tmp_path / "runs" / "eval_test_all_cpu" / "reproduction.json").is_file()

    # Recorded with it: the official model's parameter counts, counted with the same flags
    assert (result["parameters"], result["trainable_parameters"], result["gpu"]) == (40, 16, None)
    assert commands[1][1] == "-c" and commands[1][3:] == raster2seq.official_flags()


def test_vlm_variant_is_separate():
    """TU-BASE-13 (M3): raster2seq_vlm is its own method and records CLI version and budget."""
    pytest.skip("TODO BASE-10")


def test_fine_tune_needs_clearance():
    """TU-BASE-14 (M3): fine_tune raises while FINE_TUNE_ALLOWED is False."""
    pytest.skip("TODO BASE-11")
