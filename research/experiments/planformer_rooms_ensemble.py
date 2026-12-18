"""Study A secondary row: the finalist's seeds as one ensemble, decode tuned on val, test once."""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson

from research.experiments.planformer_rooms import (
    BOOTSTRAP,
    BOOTSTRAP_SEED,
    FINALIST,
    OFFICIAL,
    efficiency,
    intervals,
    load_room_model,
    official,
    registered,
    released_wd,
    split_data,
    with_ids,
)
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import content_hash, hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models.planformer import engine, rooms
from trajanos.models.planformer.config import (
    EXPERIMENT,
    ROOM_BACKBONE,
    ROOM_DECODE,
    ROOM_LAMBDA_BOUNDARY,
    ROOM_TTA,
    ROOM_TUNE,
    ROOM_TUNE_PASSES,
    ROOM_WORKERS,
    RUN_SEEDS,
)

# Settings that name a run's seed and folders, not its configuration: they differ between the
# seeds of one configuration by design (config.py, derived settings)
SEED_SETTINGS = ("RUN_SEED", "RUN_NAME", "RUN_DIR", "CHECKPOINT_DIR", "MIRROR_DIR")
# Pre-registered (Study A amendment, 17 Dec 2026): the probabilities of the finalist's RUN_SEEDS
# models are averaged (8 views each) before one decode, tuned on val like a single run's; scored
# on test once, as a descriptive secondary row next to the primary mean of seeds


def members(run_dirs):
    """Models of the finalist's seeds and their records, checked against study_a_finalist.json."""
    finalist = orjson.loads(FINALIST.read_bytes()) if FINALIST.is_file() else {}
    if finalist.get("experiment") != EXPERIMENT:
        raise InvalidInput(f"{EXPERIMENT} is not the committed Study A finalist ({FINALIST})")
    models, records = [], []
    for run_dir in map(Path, run_dirs):
        started = orjson.loads((run_dir / "settings.json").read_bytes())
        changed = [k for k in engine.changed_settings(started["settings"],
                                                      engine.config_snapshot())
                   if k not in SEED_SETTINGS]  # Every seed is compared as configuration only
        if started["experiment"] != EXPERIMENT or changed:
            raise InvalidInput(f"{run_dir} is not a run of {EXPERIMENT} at the current settings "
                               f"{changed}")
        result, data, _ = registered(run_dir)
        name = f"{EXPERIMENT}-s{started['seed']}"
        if finalist["runs"].get(name) != result["sha256"]:
            raise InvalidInput(f"{run_dir}: weights differ from the finalist's {name}")
        models.append(load_room_model(data))
        records.append({"run": name, "version": result["version"], "sha256": result["sha256"]})
    if sorted(r["run"] for r in records) != sorted(f"{EXPERIMENT}-s{s}" for s in RUN_SEEDS):
        raise InvalidInput(f"the ensemble needs exactly the seeds {RUN_SEEDS} of {EXPERIMENT}")
    return models, records


def tune_on_val(models, out_dir, pool):
    """Decode tuned on val for the ensemble's mean probabilities, as finish() for one run."""
    images, records, val_hash = split_data("val")
    maps = rooms.predict(models, images, ROOM_TTA)
    grid = {k: v for k, v in ROOM_TUNE.items() if ROOM_LAMBDA_BOUNDARY > 0 or k != "boundary_t"}

    def objective(settings):
        """Mean official F1 on val of the decode with these settings."""
        scores = official(with_ids(rooms.decode_all(maps, settings, pool), records), records,
                          pool)
        return float(np.mean([scores[k] for k in OFFICIAL]))

    tick = time.monotonic()
    settings, value, history = rooms.tune(objective, ROOM_DECODE, grid, ROOM_TUNE_PASSES)
    predictions = with_ids(rooms.decode_all(maps, settings, pool), records)
    (out_dir / "predictions_val.json").write_bytes(orjson.dumps(predictions))
    engine.write_json(out_dir / "decode.json", {
        "settings": settings, "objective": value, "metrics": OFFICIAL, "split": "val",
        "tta": ROOM_TTA, "minutes": (time.monotonic() - tick) / 60, "history": history})
    return {"val": official(predictions, records) | released_wd(predictions, records),
            "decode": settings, "val_hash": val_hash}


def test_once(models, out_dir, result, pool):
    """Score the ensemble with its val-tuned decode on test exactly once (marker first)."""
    marker = out_dir / "test-started.json"
    if marker.exists():
        raise InvalidInput(f"{out_dir} was scored on test already ({marker})")
    images, records, test_hash = test_split()
    with marker.open("xb") as file:
        file.write(orjson.dumps({"members": result["members"], "started_at": utc_now()}))
    maps = rooms.predict(models, images, ROOM_TTA)
    tick = time.perf_counter()
    predictions = with_ids(rooms.decode_all(maps, result["decode"], pool), records)
    decode_s = (time.perf_counter() - tick) / len(records)
    (out_dir / "predictions_test.json").write_bytes(orjson.dumps(predictions))
    cost = efficiency(models, images) | {"decode_s_per_image": decode_s,
                                         "decode_workers": ROOM_WORKERS}
    write_test(out_dir, result, predictions, records, test_hash, cost)


def score_saved(out_dir):
    """Score the test predictions test_once wrote before its scoring stopped; predict nothing."""
    # The marker precedes the predictions, so the test split was predicted once; only the
    # deterministic scoring is resumed. Parameters and FLOPs depend on the architecture alone
    # (counted on untrained copies, no weights); the session's times were never measured
    marker, saved = out_dir / "test-started.json", out_dir / "predictions_test.json"
    if (out_dir / "test.json").exists() or not (marker.is_file() and saved.is_file()):
        raise InvalidInput(f"{out_dir}: no stopped test to score ({marker.name} and {saved.name} "
                           "without test.json)")
    result = orjson.loads((out_dir / "result.json").read_bytes())
    started = orjson.loads(marker.read_bytes())
    finalist = orjson.loads(FINALIST.read_bytes()) if FINALIST.is_file() else {}
    if started["members"] != result["members"] or any(
            finalist.get("runs", {}).get(m["run"]) != m["sha256"] for m in result["members"]):
        raise InvalidInput(f"{marker}: members differ from {out_dir / 'result.json'} or from the "
                           f"finalist's seeds ({FINALIST})")
    images, records, test_hash = test_split()
    predictions = orjson.loads(saved.read_bytes())
    if [p["image_id"] for p in predictions] != [r["image_id"] for r in records]:
        raise InvalidInput(f"{saved}: not one prediction per test image in split order")
    copies = [rooms.RoomNet(ROOM_BACKBONE, pretrained=False) for _ in result["members"]]
    resumed = {"predicted_at": started["started_at"], "predictions": hash_bytes(saved),
               "scored_at": utc_now()}
    write_test(out_dir, result, predictions, records, test_hash,
               efficiency(copies, images, timed=False), resumed=resumed)


def test_split():
    """Test images, records and the hash of the split with its image file."""
    images, records, test_hash = split_data("test")
    return images, records, content_hash([test_hash, hash_bytes(images.filename)])


def write_test(out_dir, result, predictions, records, test_hash, cost, **extra):
    """Official scores with building intervals of the test predictions -> test.json."""
    metrics = official(predictions, records) | released_wd(predictions, records)
    ci95, check = intervals(predictions, records, np.random.default_rng(BOOTSTRAP_SEED))
    if any(abs(check[k] - metrics[k]) > 1e-6 for k in OFFICIAL):
        raise InvalidInput(f"per-image scores do not reproduce the split scores: {check}")
    engine.write_json(out_dir / "test.json", {
        "experiment": EXPERIMENT, "members": result["members"], "images": len(records),
        "test_hash": test_hash, "metrics": metrics, "ci95": ci95, "bootstrap": BOOTSTRAP,
        "tta": ROOM_TTA, "decode": result["decode"], "efficiency": cost,
        "finalist": str(FINALIST.name), "tested_at": utc_now(), **extra,
    })
    print(f"Test ensemble of {EXPERIMENT} ({len(records)} images): "
          + "  ".join(f"{k} {metrics[k]:.1f} [{ci95[k][0]:.1f}, {ci95[k][1]:.1f}]"
                      for k in OFFICIAL))


def main():
    """Tune the ensemble's decode on val (once), then with --test score it on test once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run folders of the finalist's seeds")
    parser.add_argument("--out", type=Path, required=True, help="ensemble folder")
    parser.add_argument("--test", action="store_true", help="score the tuned ensemble on test "
                        "(refused the second time)")
    parser.add_argument("--score-saved", action="store_true", help="score the test predictions "
                        "of a test whose scoring stopped (no model, nothing predicted again)")
    args = parser.parse_args()
    if args.score_saved:
        score_saved(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    models, records = members(args.runs)
    pool = None
    if ROOM_WORKERS:
        pool = ProcessPoolExecutor(ROOM_WORKERS, mp_context=multiprocessing.get_context("spawn"))
    result_path = args.out / "result.json"
    if result_path.is_file():
        result = orjson.loads(result_path.read_bytes())
        if result["members"] != records:
            raise InvalidInput(f"{result_path} was tuned for other members")
    else:
        result = {"experiment": EXPERIMENT, "members": records, "tta": ROOM_TTA}
        result |= tune_on_val(models, args.out, pool) | {"finished_at": utc_now()}
        engine.write_json(result_path, result)
    print(f"Ensemble of {EXPERIMENT}: val " + "  ".join(f"{k} {result['val'][k]:.2f}"
                                                         for k in OFFICIAL))
    if args.test:
        test_once(models, args.out, result, pool)
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
