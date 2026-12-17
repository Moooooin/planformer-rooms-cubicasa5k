"""Unit tests of the Study A rooms comparison (research/experiments/study_a_rooms.py)."""

import json

import numpy as np
import orjson
import pytest

from research.experiments import planformer_rooms, study_a_finalist, study_a_rooms
from trajanos.core.errors import InvalidInput

# Test ids and their original ids (house * 10 + floor): houses 1 and 3 have several floors
MAPPING = {"10": 1, "11": 2, "20": 3, "30": 4, "31": 5, "32": 6}
SQUARE = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]


def stand_in(predictions, annotations, wd_centre_lines=True, **options):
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
    for module in (study_a_rooms, planformer_rooms):
        monkeypatch.setattr(module, "ROOM_DATASET_DIR", data)
    finalist = tmp_path / "finalist.json"
    finalist.write_text(json.dumps({"experiment": "rooms_convnext"}))
    monkeypatch.setattr(study_a_rooms, "FINALIST", finalist)
    monkeypatch.setattr(study_a_rooms, "RUN_SEEDS", (42, 43))
    overlap = tmp_path / "overlap.json"  # Image 6 seen in train; images 3 and 4 one layout
    overlap.write_text(json.dumps({"seen": ["6"], "test_pairs": [["3", "4"]]}))
    monkeypatch.setattr(study_a_rooms, "OVERLAP", overlap)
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
    monkeypatch.setattr(study_a_rooms, "R2S_ROOM_F1", full_f1(r2s_rooms))  # Frozen comparator
    monkeypatch.setattr(study_a_rooms, "R2S_CUDA", tmp_path / "no_cuda_run")

    def run(name, seed, rooms, test_hash="h"):
        """A tested PlanFormer run folder with rooms[i] predicted rooms on image i."""
        folder = tmp_path / name
        folder.mkdir()
        predictions = [{"image_id": str(i), "rooms": [{"polygon": SQUARE, "category": 1}] * n,
                        "openings": []} for i, n in zip(MAPPING.values(), rooms, strict=True)]
        (folder / "predictions_test.json").write_bytes(orjson.dumps(predictions))
        (folder / "predictions_test_no_tta.json").write_bytes(orjson.dumps(predictions))
        metrics = dict.fromkeys(study_a_rooms.OFFICIAL, full_f1(rooms))
        (folder / "test.json").write_text(json.dumps(
            {"experiment": "rooms_convnext", "seed": seed, "test_hash": test_hash,
             "metrics": metrics, "variants": {"no_tta": metrics}, "efficiency": {}}))
        return folder

    return r2s, r2s_rooms, run


def test_paired_comparison_and_decision(setup):
    """TU-ROOM-09 (M2): Paired by building; equal methods differ by 0, better ones are superior."""
    r2s, r2s_rooms, run = setup
    same = study_a_rooms.compare([run("same-s42", 42, r2s_rooms), run("same-s43", 43, r2s_rooms)],
                                 r2s, overlap=study_a_rooms.OVERLAP)
    row = same["metrics"]["room_f1"]
    assert row["difference_ci95"] == [0.0, 0.0] and row["seed_sd"] == 0.0
    assert same["non_inferior"] and not same["superior"]
    assert same["buildings"] == 3 and same["clusters"] == 2  # Houses 2 and 3 share a layout
    assert same["unseen"]["images"] == 5 and same["unseen"]["non_inferior"]
    assert all(seed["non_inferior"] for seed in same["seeds"].values())
    assert set(same["checks"]) == set(study_a_rooms.CHECKS)
    assert same["variants"]["no_tta"]["difference_ci95"] == [0.0, 0.0]  # Paired, same weights

    # The same evaluation on a GPU: a sensitivity row when its run folder exists (one file)
    cuda = r2s.parent / "cuda"
    cuda.mkdir()
    (cuda / "reproduction.json").write_text((r2s / "reproduction.json").read_text())
    rows = [raster2seq_format(f) for f in sorted((r2s / "jsons").glob("*.json"))]
    (cuda / "predictions.json").write_text(json.dumps(rows))
    checked = study_a_rooms.compare([run("cuda-s42", 42, r2s_rooms),
                                     run("cuda-s43", 43, r2s_rooms)], r2s,
                                    overlap=study_a_rooms.OVERLAP, cuda=cuda)
    assert checked["checks"]["raster2seq_cuda"]["difference_ci95"] == [0.0, 0.0]

    better = [run("better-s42", 42, [10] * 6), run("better-s43", 43, [9, 10, 10, 9, 10, 10])]
    result = study_a_rooms.compare(better, r2s, overlap=study_a_rooms.OVERLAP)
    row = result["metrics"]["room_f1"]
    assert row["planformer"] == pytest.approx((full_f1([10] * 6)
                                               + full_f1([9, 10, 10, 9, 10, 10])) / 2)
    assert row["seed_range"] == [pytest.approx(full_f1([9, 10, 10, 9, 10, 10])),
                                 pytest.approx(full_f1([10] * 6))]
    assert row["difference_ci95"][0] > 0 and result["superior"]

    worse = study_a_rooms.compare([run("worse-s42", 42, [5] * 6), run("worse-s43", 43, [5] * 6)],
                                  r2s, overlap=study_a_rooms.OVERLAP)
    assert not worse["non_inferior"]


def raster2seq_format(file):
    """One official per-image json as a floorplan_eval prediction."""
    return study_a_rooms.to_eval_format(json.loads(file.read_text()), int(file.stem))


def test_refuses_inconsistent_runs(setup, monkeypatch):
    """TU-ROOM-10 (M2): Mixed splits, repeated or missing seeds, non-finalists, edits refused."""
    r2s, r2s_rooms, run = setup

    def compare(*runs):
        """Comparison of these run folders against the stand-in Raster2Seq."""
        return study_a_rooms.compare(list(runs), r2s, overlap=study_a_rooms.OVERLAP)

    with pytest.raises(InvalidInput, match="test split"):
        compare(run("a-s42", 42, r2s_rooms), run("b-s43", 43, r2s_rooms, "x"))
    with pytest.raises(InvalidInput, match="seed"):
        compare(run("c-s42", 42, r2s_rooms), run("d-s42", 42, r2s_rooms))
    with pytest.raises(InvalidInput, match="finalist"):  # One seed of the two
        compare(run("f-s42", 42, r2s_rooms))
    study_a_rooms.FINALIST.write_text(json.dumps({"experiment": "rooms_dinov3_s"}))
    with pytest.raises(InvalidInput, match="finalist"):
        compare(run("g-s42", 42, r2s_rooms), run("g-s43", 43, r2s_rooms))
    study_a_rooms.FINALIST.write_text(json.dumps({"experiment": "rooms_convnext"}))
    edited = run("e-s42", 42, r2s_rooms)
    test = json.loads((edited / "test.json").read_text())
    test["metrics"]["room_f1"] += 1
    (edited / "test.json").write_text(json.dumps(test))
    with pytest.raises(InvalidInput, match="reproduce"):
        compare(edited, run("e-s43", 43, r2s_rooms))

    # Only the frozen Raster2Seq reproduction is the comparator
    monkeypatch.setattr(study_a_rooms, "R2S_ROOM_F1", 88.48)
    with pytest.raises(InvalidInput, match="frozen comparator"):
        compare(run("h-s42", 42, r2s_rooms), run("h-s43", 43, r2s_rooms))


def test_finalist_is_chosen_on_val_by_the_frozen_rule(tmp_path, monkeypatch):
    """TU-ROOM-12 (M2): Complete candidates only; highest val Room F1, ties by the five F1s."""
    monkeypatch.setattr(study_a_finalist, "RUN_SEEDS", (42, 43))
    monkeypatch.setattr(study_a_finalist, "CANDIDATES",
                        ("rooms_convnext", "rooms_dinov3_s", "rooms_dinov3_b"))

    def write(name, seeds, room, others):
        """result.json of a finished run per seed with these val F1s."""
        for seed in seeds:
            folder = tmp_path / f"{name}-s{seed}"
            folder.mkdir()
            val = dict.fromkeys(study_a_finalist.OFFICIAL, others) | {"room_f1": room}
            (folder / "result.json").write_text(json.dumps({"val": val, "sha256": name}))

    write("rooms_convnext", (42, 43), 89.00, 60.0)
    write("rooms_dinov3_s", (42, 43), 89.05, 70.0)  # Within 0.1: the five F1s decide
    write("rooms_dinov3_b", (42,), 95.0, 90.0)  # One seed missing: not a candidate
    write("rooms_512", (42, 43), 99.0, 99.0)  # Never a candidate
    found = study_a_finalist.candidates(tmp_path)
    assert set(found) == {"rooms_convnext", "rooms_dinov3_s"}
    with pytest.raises(InvalidInput, match="rooms_dinov3_b"):  # No choice while one is missing
        study_a_finalist.select(found)
    assert study_a_finalist.means(found)["rooms_dinov3_s"]["room_f1"] == pytest.approx(89.05)
    write("rooms_dinov3_b", (43,), 80.0, 90.0)  # Complete, mean 87.5: below the other two
    name, table = study_a_finalist.select(study_a_finalist.candidates(tmp_path))
    assert name == "rooms_dinov3_s" and table[name]["room_f1"] == pytest.approx(89.05)
    for seed in (42, 43):  # Within 0.1 of the top: the mean of the five F1s decides
        (tmp_path / f"rooms_dinov3_b-s{seed}" / "result.json").unlink()
        (tmp_path / f"rooms_dinov3_b-s{seed}").rmdir()
    write("rooms_dinov3_b", (42, 43), 95.0, 90.0)
    assert study_a_finalist.select(study_a_finalist.candidates(tmp_path))[0] == "rooms_dinov3_b"
    with pytest.raises(InvalidInput, match="lack finished seeds"):
        study_a_finalist.select({})


def test_val_reference_is_paired_by_house(tmp_path, monkeypatch):
    """TU-ROOM-14 (M2): Val comparison: Raster2Seq reproduced per image, paired, unseen subset."""
    from research.experiments import study_a_val

    # Val images 1..6 in houses 1, 2, 3 (ids as house * 10 + floor); image 6 seen in train
    data = tmp_path / "cubicasa5k_r2s"
    (data / "coco" / "annotations").mkdir(parents=True)
    (data / "coco" / "annotations" / "val_image_id_mapping.json").write_text(json.dumps(MAPPING))
    images = [{"image_id": str(i)} for i in MAPPING.values()]
    monkeypatch.setattr(study_a_val, "ROOM_DATASET_DIR", data)
    monkeypatch.setattr(study_a_val, "records", lambda split: images)
    monkeypatch.setattr(study_a_val, "seen_in_train", lambda images: {"6"})
    monkeypatch.setattr(study_a_rooms, "score", stand_in)
    monkeypatch.setattr("research.baselines.raster2seq.PRODUCT_MODE", False)

    def predictions(rooms):
        """Predictions with rooms[i] rooms on image i."""
        return [{"image_id": str(i), "rooms": [{"polygon": SQUARE, "category": 1}] * n,
                 "openings": []} for i, n in zip(MAPPING.values(), rooms, strict=True)]

    r2s_rooms = [7, 8, 9, 8, 7, 9]
    r2s = tmp_path / "r2s_val"
    r2s.mkdir()
    (r2s / "predictions.json").write_text(json.dumps(predictions(r2s_rooms)))
    (r2s / "reproduction.json").write_text(json.dumps({"room_f1": full_f1(r2s_rooms)}))
    runs = []
    for seed in (42, 43):
        run = tmp_path / f"run-s{seed}"
        run.mkdir()
        (run / "predictions_val.json").write_text(json.dumps(predictions([10] * 6)))
        runs.append(run)

    result = study_a_val.compare_val(runs, r2s)
    row = result["metrics"]["room_f1"]
    assert row["raster2seq"] == pytest.approx(full_f1(r2s_rooms))
    assert row["planformer"] == pytest.approx(full_f1([10] * 6)) and row["difference_ci95"][0] > 0
    assert result["unseen"]["images"] == 5
    (r2s / "reproduction.json").write_text(json.dumps({"room_f1": 50.0}))
    with pytest.raises(ValueError, match="reproduce"):
        study_a_val.compare_val(runs, r2s)


def test_ensemble_row_is_paired_and_checked(setup, tmp_path):
    """TU-ROOM-19 (M2): The seeds' ensemble is paired on every metric; other members refused."""
    r2s, r2s_rooms, run = setup
    runs = [run("rooms_convnext-s42", 42, r2s_rooms), run("rooms_convnext-s43", 43, r2s_rooms)]
    assert study_a_rooms.compare(runs, r2s, overlap=study_a_rooms.OVERLAP)["ensemble"] is None
    for folder, digest in zip(runs, ("sha256:a", "sha256:b"), strict=True):
        (folder / "result.json").write_text(json.dumps({"sha256": digest}))
    ensemble = tmp_path / "rooms_convnext-ensemble"
    ensemble.mkdir()
    rooms = [10] * 6
    predictions = [{"image_id": str(i), "rooms": [{"polygon": SQUARE, "category": 1}] * n,
                    "openings": []} for i, n in zip(MAPPING.values(), rooms, strict=True)]
    (ensemble / "predictions_test.json").write_bytes(orjson.dumps(predictions))
    test = {"experiment": "rooms_convnext", "members": [{"sha256": "sha256:b"},
                                                        {"sha256": "sha256:a"}],
            "metrics": dict.fromkeys(study_a_rooms.OFFICIAL, full_f1(rooms)),
            "efficiency": {"parameters": 3}, "decode": {}}
    (ensemble / "test.json").write_text(json.dumps(test))
    result = study_a_rooms.compare(runs, r2s, overlap=study_a_rooms.OVERLAP)
    row = result["ensemble"]["metrics"]["room_f1"]
    assert row["planformer"] == pytest.approx(full_f1(rooms)) and row["seed_sd"] == 0.0
    assert row["difference_ci95"][0] > 0 and result["ensemble"]["superior"]
    assert set(result["ensemble"]["metrics"]) == set(study_a_rooms.OFFICIAL)
    assert result["metrics"]["room_f1"]["difference_ci95"] == [0.0, 0.0]  # Primary unchanged
    test["members"] = [{"sha256": "sha256:a"}, {"sha256": "sha256:c"}]
    (ensemble / "test.json").write_text(json.dumps(test))
    with pytest.raises(InvalidInput, match="ensemble"):
        study_a_rooms.compare(runs, r2s, overlap=study_a_rooms.OVERLAP)
