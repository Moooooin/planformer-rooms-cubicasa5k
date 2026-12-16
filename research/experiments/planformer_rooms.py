"""Train, tune on val and test once the PlanFormer room stage on CubiCasa5K (Raster2Seq)."""

import argparse
import functools
import io
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import orjson
import torch

from research.benchmarks.floorplan_eval import score
from research.datasets.cubicasa5k import ANNOTATIONS, load_split
from trajanos.config import MODEL_DIR
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import content_hash, hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models import registry
from trajanos.models.config import DEVICE
from trajanos.models.planformer import engine, rooms
from trajanos.models.planformer.config import (
    CHECKPOINT_DIR,
    EXPERIMENT,
    EXPERIMENTS,
    ROOM_BACKBONE,
    ROOM_BATCH,
    ROOM_DATASET_DIR,
    ROOM_DECODE,
    ROOM_FRAME,
    ROOM_INPUT,
    ROOM_LAMBDA_BOUNDARY,
    ROOM_TTA,
    ROOM_TUNE,
    ROOM_TUNE_PASSES,
    ROOM_WORKERS,
    RUN_DIR,
    RUN_NAME,
    RUN_SEED,
    STAGES,
)
from trajanos.models.planformer.train import lock_run, pending_validation

MODEL_NAME = "planformer_rooms"  # Registry name; research_only (CubiCasa5K is CC BY-NC-SA)
SELECT = ("room_f1", "room_sem_f1", "corner_f1", "wd_f1")  # Proxy metrics: checkpoint selection
# Official F1s (percent): their mean is the decode-tuning objective; all get test intervals
OFFICIAL = ("room_f1", "corner_f1", "angle_f1", "room_sem_f1", "window_door_f1")
PRINT = ("semantic_miou", "boundary_iou", "opening_iou", *SELECT, "select")
# Note: True scores doors and windows against centre-line GT, the reading of the published 77.8;
# the released code compares rectangle edges (Raster2Seq 35.7), reported as window_door_released
WD_CENTRE_LINES = True
BOOTSTRAP = 2000  # Resamples of test images
CI = (2.5, 97.5)  # Percentiles of the 95 % interval
BOOTSTRAP_SEED = 0
F1_EPS = 1e-5  # As the official compute_f1 (fractions)
NAMES = tuple(k.removesuffix("_f1") for k in OFFICIAL)
PARTS = ("precision", "recall", "f1")


def split_data(split):
    """(images [N, S, S, 3] uint8 memmap at ROOM_INPUT, records in the 256 frame, data hash)."""
    images, _ = load_split(ROOM_DATASET_DIR, split, ROOM_INPUT)
    _, records = load_split(ROOM_DATASET_DIR, split, ROOM_FRAME)
    if len(images) != len(records) or [r["index"] for r in records] != list(range(len(records))):
        raise InvalidInput(f"{ROOM_DATASET_DIR / split}: images and records disagree")
    digest = hash_bytes(ROOM_DATASET_DIR / split / ANNOTATIONS[ROOM_FRAME])
    return images, records, content_hash([split, digest, list(images.shape)])


def with_ids(predictions, records):
    """Predictions keyed by the image_id of their records (the scorer's format)."""
    return [p | {"image_id": r["image_id"]} for p, r in zip(predictions, records, strict=True)]


def official(predictions, records, pool=None):
    """Official P / R / F1 (percent); with a pool, scored in chunks and combined exactly."""
    # The official numbers are means of per-image precision and recall, then the F1 of those
    # means: chunk means weighted by their image counts give the same means
    if pool is None:
        scores = score(predictions, {"images": records}, WD_CENTRE_LINES)
        return {f"{n}_{part}": float(scores[f"{n}_{part}"]) for n in NAMES for part in PARTS}
    bounds = np.linspace(0, len(records), ROOM_WORKERS + 1).astype(int)
    pairs = [(predictions[a:b], {"images": records[a:b]})
             for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]
    chunks = list(pool.map(functools.partial(score, wd_centre_lines=WD_CENTRE_LINES),
                           *zip(*pairs, strict=True)))
    sizes = [len(annotations["images"]) for _, annotations in pairs]
    scores = {}
    for name in NAMES:
        p, r = (float(np.average([c[f"{name}_{part}"] for c in chunks], weights=sizes)) / 100
                for part in ("precision", "recall"))
        scores |= {f"{name}_precision": 100 * p, f"{name}_recall": 100 * r,
                   f"{name}_f1": 100 * 2 * p * r / (p + r + F1_EPS)}
    return scores


def released_wd(predictions, records):
    """Window and door P / R / F1 (percent) of the released protocol (rectangle-edge GT)."""
    scores = score(predictions, {"images": records}, wd_centre_lines=False)
    return {f"window_door_released_{part}": float(scores[f"window_door_{part}"]) for part in PARTS}


def intervals(predictions, records, generator):
    """95 % bootstrap intervals of the OFFICIAL F1s over test images, and the per-image means."""
    # The official evaluation averages per-image precision and recall, then takes the F1: each
    # image is scored alone by the official code, a draw averages resampled images the same way
    pr = np.array([[[s[f"{n}_precision"], s[f"{n}_recall"]] for n in NAMES]
                   for s in (score([p], {"images": [r]}, WD_CENTRE_LINES)
                             for p, r in zip(predictions, records, strict=True))]) / 100
    w = generator.multinomial(len(pr), np.full(len(pr), 1 / len(pr)), size=BOOTSTRAP)
    means = np.tensordot(w / len(pr), pr, axes=1)  # [R, M, 2]
    f1 = 100 * 2 * means[..., 0] * means[..., 1] / (means.sum(axis=-1) + F1_EPS)  # [R, M]
    a, b = pr.mean(axis=0).T  # [M] mean precision, recall of all images
    full = dict(zip(OFFICIAL, (100 * 2 * a * b / (a + b + F1_EPS)).tolist(), strict=True))
    return {k: np.percentile(f1[:, m], CI).tolist() for m, k in enumerate(OFFICIAL)}, full


def train_run(steps, pool):
    """Train (exact resume); returns (model, done), done False after a --steps stop mid-run."""
    # Data, model, optimisation; checkpoints of this run only (latest_checkpoint checks every
    # setting); a checkpoint of other data is refused
    train_images, train_records, train_hash = split_data("train")
    val_images, val_records, val_hash = split_data("val")
    data_hash = content_hash([train_hash, val_hash])
    torch.manual_seed(RUN_SEED)
    model = rooms.RoomNet(ROOM_BACKBONE).to(DEVICE, memory_format=torch.channels_last)
    epochs = STAGES["rooms"]["epochs"]
    items = rooms.epoch_items(len(train_records), epochs, RUN_SEED)
    epoch_items = len(items) // epochs
    if epoch_items == 0:
        raise InvalidInput(f"{len(train_records)} training images, fewer than ROOM_BATCH")
    optimizer, scheduler = rooms.make_optimizer(model, len(items) // ROOM_BATCH)
    _, _, scaler = engine.amp_settings()
    ema = engine.make_ema(model)
    state = engine.new_state("rooms", epoch_items, data_hash)
    pending = False
    path = engine.latest_checkpoint()
    if path is None and (RUN_DIR / "metrics.jsonl").is_file():
        raise InvalidInput("epoch history exists without a checkpoint; restore it before resuming")
    if path is not None:
        state = engine.load_checkpoint(path, model, optimizer, scheduler, scaler, ema)
        if (state["manifest"], state["epoch_items"]) != (data_hash, epoch_items):
            raise InvalidInput(f"checkpoint {path} was trained on other data; move it away")
        pending = pending_validation(state)
        engine.mirror(path, orjson.loads(path.with_suffix(".json").read_bytes()))
        print(f"Resumed {RUN_NAME} at epoch {state['epoch']}, step {state['step']}")

    # Epochs: train, validate (proxy metrics, default decode, no TTA), keep the best on val
    loader = None
    if state["epoch"] < epochs:
        loader = iter(rooms.make_loader(train_images.filename, rooms.as_scored(train_records),
                                        items[state["item"] :], RUN_SEED))
    val_truth = rooms.as_scored(val_records)
    eval_model = ema.module if ema is not None else model
    stop = state["step"] + steps if steps else None
    tick = time.monotonic()
    while pending or state["epoch"] < epochs:
        parts = {} if pending else rooms.train_epoch(model, loader, optimizer, scheduler, scaler,
                                                     state, ema, stop)
        pending = False
        if state["item"] % epoch_items:
            print(f"Stopped at step {state['step']} (--steps); run again to resume")
            return model, False
        metrics = rooms.evaluate(eval_model, val_images, val_truth, ROOM_DECODE, pool)
        metrics["select"] = float(np.mean([metrics[k] for k in SELECT]))
        best = state["best"] is None or metrics["select"] > state["best"]
        if best:
            state["best"] = metrics["select"]
            engine.save_checkpoint(CHECKPOINT_DIR / "best-rooms.pt", model, optimizer, scheduler,
                                   scaler, state, ema)
        record = {
            "experiment": EXPERIMENT, "seed": RUN_SEED, "stage": "rooms",
            "epoch": state["epoch"], "epochs": epochs, "step": state["step"],
            "train": {k: v for k, v in parts.items() if k != "skipped"}, "val": metrics,
            "skipped": parts.get("skipped", 0), "skipped_total": state["skipped"],
            "best": best, "minutes": (time.monotonic() - tick) / 60, "at": utc_now(),
        }
        with open(RUN_DIR / "metrics.jsonl", "ab") as file:
            file.write(orjson.dumps(record) + b"\n")
        print(f"rooms epoch {state['epoch']}/{epochs}  "
              + "  ".join(f"{k} {v:.4f}" for k, v in record["train"].items())
              + "  |  val " + "  ".join(f"{k} {metrics[k]:.4f}" for k in PRINT)
              + f"  |  {record['minutes']:.1f} min" + ("  best" if best else ""))
        tick = time.monotonic()
        if stop is not None and state["step"] >= stop and state["epoch"] < epochs:
            print(f"Stopped at step {state['step']} (--steps); run again to resume")
            return model, False
    return model, True


def finish(model, pool, started_at):
    """Best weights, decode tuned on val with the official metric, registered (research_only)."""
    # Selected weights: the best validation checkpoint (EMA weights if enabled)
    engine.wait_mirror()
    best_path = engine.latest_checkpoint("best-rooms")
    if best_path is None:
        raise InvalidInput("selected checkpoint is missing; restore it before finishing")
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    records = [orjson.loads(line) for line in (RUN_DIR / "metrics.jsonl").read_bytes().split()]
    if best_ckpt["state"]["best"] != max(record["val"]["select"] for record in records):
        raise InvalidInput("selected checkpoint differs from the best validation score")
    weights = best_ckpt["model"]
    if best_ckpt["ema"] is not None:  # AveragedModel keys: "module.<name>" and "n_averaged"
        weights = {k.removeprefix("module."): v for k, v in best_ckpt["ema"].items()
                   if k.startswith("module.")}
    model.load_state_dict(weights)

    # Decode settings: coordinate search on val, objective = mean of the official F1s
    val_images, val_records, val_hash = split_data("val")
    maps = rooms.predict(model, val_images, ROOM_TTA)
    grid = {k: v for k, v in ROOM_TUNE.items() if ROOM_LAMBDA_BOUNDARY > 0 or k != "boundary_t"}

    def objective(settings):
        """Mean official F1 on val of the decode with these settings."""
        scores = official(with_ids(rooms.decode_all(maps, settings, pool), val_records),
                          val_records, pool)
        return float(np.mean([scores[k] for k in OFFICIAL]))

    tick = time.monotonic()
    settings, value, history = rooms.tune(objective, ROOM_DECODE, grid, ROOM_TUNE_PASSES)
    engine.write_json(RUN_DIR / "decode.json", {
        "settings": settings, "objective": value, "metrics": OFFICIAL, "split": "val",
        "tta": ROOM_TTA, "minutes": (time.monotonic() - tick) / 60, "history": history})
    predictions = with_ids(rooms.decode_all(maps, settings, pool), val_records)
    (RUN_DIR / "predictions_val.json").write_bytes(orjson.dumps(predictions))
    metrics = official(predictions, val_records) | released_wd(predictions, val_records)

    # Register: CubiCasa5K is CC BY-NC-SA, so the weights are research_only
    engine.wait_mirror()
    version = f"{RUN_NAME}-{started_at[:19].replace('-', '').replace(':', '')}"
    entry = registry.read_index()["models"].get(MODEL_NAME, {}).get(version)
    if entry is None:  # A session that closed after registering does not register twice
        weights_file = MODEL_DIR / MODEL_NAME / "versions" / f"{version}.pt"
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights_file)
        entry = registry.register_model(MODEL_NAME, version, weights_file, {
            "licence": "research_only", "data_licences": ["research_only"],
            "datasets": [best_ckpt["state"]["manifest"]], "metrics": {"val": metrics},
            "experiment": EXPERIMENT, "seed": RUN_SEED, "backbone": ROOM_BACKBONE,
            "decode": settings, "run_dir": str(RUN_DIR), "config": engine.config_snapshot(),
        })
    engine.write_json(RUN_DIR / "result.json", {
        "version": version, "weights": entry["path"], "sha256": entry["sha256"],
        "licence": entry["licence"], "val": metrics, "decode": settings, "tta": ROOM_TTA,
        "val_hash": val_hash, "finished_at": utc_now(),
    })
    print(f"Final {RUN_NAME}: {MODEL_NAME} {version} ({entry['licence']})  val "
          + "  ".join(f"{k} {metrics[k]:.1f}" for k in OFFICIAL))


def test_once(pool):
    """Score the finished configuration on test exactly once (marker claimed before scoring)."""
    if not (RUN_DIR / "result.json").is_file():
        raise InvalidInput(f"{RUN_DIR} holds no finished run (result.json); train and tune first")
    marker = RUN_DIR / "test-started.json"
    if marker.exists():
        raise InvalidInput(f"{RUN_DIR} was scored on test already ({marker}); the test split is "
                           f"used once per finished configuration")
    result = orjson.loads((RUN_DIR / "result.json").read_bytes())
    data = (MODEL_DIR / result["weights"]).read_bytes()
    if hash_bytes(data) != result["sha256"]:
        raise InvalidInput("registered weights differ from the finished run")
    settings = orjson.loads((RUN_DIR / "decode.json").read_bytes())["settings"]
    if settings != result["decode"]:
        raise InvalidInput("decode.json differs from the finished run")
    images, records, test_hash = split_data("test")
    with marker.open("xb") as file:  # Exclusive: a second scoring fails here at the latest
        file.write(orjson.dumps({"version": result["version"], "sha256": result["sha256"],
                                 "started_at": utc_now()}))

    # The tuned decode of the registered weights, TTA as trained
    model = rooms.RoomNet(ROOM_BACKBONE, pretrained=False).to(DEVICE,
                                                         memory_format=torch.channels_last)
    model.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
    predictions = with_ids(rooms.decode_all(rooms.predict(model, images, ROOM_TTA), settings,
                                            pool), records)
    (RUN_DIR / "predictions_test.json").write_bytes(orjson.dumps(predictions))
    metrics = official(predictions, records) | released_wd(predictions, records)
    ci95, check = intervals(predictions, records, np.random.default_rng(BOOTSTRAP_SEED))
    if any(abs(check[k] - metrics[k]) > 1e-6 for k in OFFICIAL):
        raise InvalidInput(f"per-image scores do not reproduce the split scores: {check}")
    engine.write_json(RUN_DIR / "test.json", {
        "version": result["version"], "experiment": EXPERIMENT, "seed": RUN_SEED,
        "images": len(records), "test_hash": test_hash, "metrics": metrics, "ci95": ci95,
        "bootstrap": BOOTSTRAP, "tta": ROOM_TTA, "decode": settings, "tested_at": utc_now(),
    })
    meta = registry.model_meta(MODEL_NAME, result["version"])
    registry.update_meta(MODEL_NAME, result["version"],
                         {"metrics": meta["metrics"] | {"test": metrics, "test_ci95": ci95}})
    print(f"Test {result['version']} ({len(records)} images): "
          + "  ".join(f"{k} {metrics[k]:.1f} [{ci95[k][0]:.1f}, {ci95[k][1]:.1f}]"
                      for k in OFFICIAL))


def main():
    """Train (resumable), tune the decode on val and register; with --test score test once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="score the finished, tuned "
                        "configuration on the test split (refused the second time)")
    parser.add_argument("--steps", type=int, help="stop this session after this many "
                        "optimiser steps (checkpointed; run again to resume)")
    args = parser.parse_args()

    # One process per run; settings never change within a run (a new one needs a new entry)
    lock_run(CHECKPOINT_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    settings = orjson.loads(orjson.dumps({
        "experiment": EXPERIMENT, "seed": RUN_SEED, "overrides": EXPERIMENTS[EXPERIMENT],
        "stages": ["rooms"], "settings": engine.config_snapshot(),
    }))
    if (RUN_DIR / "settings.json").is_file():
        started = orjson.loads((RUN_DIR / "settings.json").read_bytes())
        changed = sorted(k for k, v in settings["settings"].items()
                         if started["settings"].get(k) != v)
        if changed or any(started[k] != settings[k] for k in ("experiment", "seed", "stages")):
            raise InvalidInput(f"run {RUN_DIR} was started with other settings {changed}; a new "
                               f"configuration needs a new experiment entry (commit)")
    else:
        engine.write_json(RUN_DIR / "settings.json", settings | {"started_at": utc_now()})
    started_at = orjson.loads((RUN_DIR / "settings.json").read_bytes())["started_at"]

    # Decode workers (spawned: numpy and cv2 only, never CUDA)
    pool = None
    if ROOM_WORKERS:
        pool = ProcessPoolExecutor(ROOM_WORKERS, mp_context=multiprocessing.get_context("spawn"))
    if args.test:
        test_once(pool)
    elif (RUN_DIR / "result.json").is_file():
        print(f"{RUN_NAME} is finished, see {RUN_DIR / 'result.json'}; --test scores it once")
    else:
        model, done = train_run(args.steps, pool)
        if done:
            finish(model, pool, started_at)
    engine.wait_mirror()
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
