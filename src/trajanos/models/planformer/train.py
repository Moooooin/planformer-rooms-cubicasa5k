"""Train PlanFormer through RUN_STAGES of EXPERIMENT, resuming automatically; save MODEL_PATH."""

import os
import shutil
import time

import numpy as np
import orjson
import torch

from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import content_hash, hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models import registry, shards
from trajanos.models.planformer import data, engine
from trajanos.models.planformer.cache_features import cache_meta, cache_sheets, weights_hash
from trajanos.models.planformer.config import (
    BACKBONE,
    BACKBONE_LICENCE,
    BACKBONE_WEIGHTS,
    BATCH_SHEETS,
    CACHE_SHEETS,
    CHECKPOINT_DIR,
    DATASET,
    DATASET_DIR,
    EXPERIMENT,
    EXPERIMENTS,
    FEATURE_CACHE,
    FEATURE_DIR,
    MODEL_PATH,
    RUN_DIR,
    RUN_NAME,
    RUN_SEED,
    STAGE_ORDER,
    STAGES,
    TRAIN_FRACTION,
)
from trajanos.models.planformer.model import build_model, stage_heads

RUN_STAGES = STAGE_ORDER[:1]  # Note: PF-26 (M2) runs all of STAGE_ORDER once the M2 heads exist
FROZEN_TESTS = DATA_DIR / "frozen" / "test_sets.json"  # Frozen test cases (research/datasets)
PRINT_METRICS = ("wall_iou", "opening_iou", "junction_f1", "endpoint_f1", "select")


def split_data(stage, split, index, manifest, backbone, weights):
    """(mode, cache, sheets, values, cache id) of one split in a stage."""
    # Every stage trains and validates on the sheets the feature cache holds (cache_sheets), so
    # experiments see equal data; values: the item that loads each sheet (cache row or sheet)
    n = min(CACHE_SHEETS[split], len(index.keys))
    sheets = cache_sheets(len(index.keys), n)
    frozen = backbone is not None and "backbone_top" not in STAGES[stage]["train"]
    if FEATURE_CACHE and frozen and (split == "val" or STAGES[stage]["data"] == "cached"):
        meta = cache_meta(split, manifest, n, weights, backbone.taps)
        cache = data.open_cache(FEATURE_DIR, split, meta)  # Missing: run cache_features.py first
        return "cached", cache, cache.sheets, np.arange(n), content_hash(meta)
    images = split == "train" and STAGES[stage]["data"] == "images"
    return "images" if images else "eval", None, sheets, sheets, None


def lock_run(folder):
    """Claim the run's checkpoint folder for this process; another living trainer is refused."""
    # PID file: a crashed trainer or one of a closed session no longer runs and is taken over
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "train.pid"
    other = int(lock.read_text()) if lock.is_file() else os.getpid()
    if other != os.getpid():
        try:
            os.kill(other, 0)  # Signal 0 only checks that the process exists
            raise SystemExit(f"Process {other} trains this run ({folder}): stop it first")
        except ProcessLookupError:
            pass
    lock.write_text(str(os.getpid()))


def pending_validation(state):
    """Recover a logged epoch's selection, or validate an unlogged boundary checkpoint."""
    boundary = state["epoch"] > 0 and state["item"] % state["epoch_items"] == 0
    history = RUN_DIR / "metrics.jsonl"
    if not history.is_file():
        return boundary
    records = [orjson.loads(line) for line in history.read_bytes().splitlines()]
    records = [record for record in records if record["stage"] == state["stage"]]
    if not records:
        return boundary
    if any((record["experiment"], record["seed"]) != (EXPERIMENT, RUN_SEED) for record in records):
        raise InvalidInput("epoch history belongs to another run")
    last = records[-1]
    if last["step"] > state["step"] or last["epoch"] > state["epoch"]:
        raise InvalidInput("epoch history is ahead of the checkpoint; restore a newer copy")
    if last["step"] != state["step"]:
        return boundary
    if not boundary or last["epoch"] != state["epoch"]:
        raise InvalidInput("epoch history and checkpoint disagree")
    state["best"] = max(record["val"]["select"] for record in records)
    return False


def backbone_parent(backbone):
    """[[BACKBONE, sha256]] of the frozen backbone weights, registered once (BACKBONE_LICENCE)."""
    if backbone is None:
        return []
    if not BACKBONE_WEIGHTS.is_file():  # torchvision keeps its weights in its own cache
        BACKBONE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        torch.save(backbone.vit.state_dict(), BACKBONE_WEIGHTS)
    digest = hash_bytes(BACKBONE_WEIGHTS)
    if digest not in registry.read_index()["models"].get(BACKBONE, {}):
        registry.register_model(BACKBONE, digest, BACKBONE_WEIGHTS, {"licence": BACKBONE_LICENCE})
    return [[BACKBONE, digest]]


if __name__ == "__main__":
    # One trainer per run, then the run folder: experiment, seed and effective settings; a
    # finished run is never trained again
    lock_run(CHECKPOINT_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if (RUN_DIR / "result.json").is_file():
        print(f"{RUN_NAME} is finished, see {RUN_DIR / 'result.json'}")
        raise SystemExit(0)
    settings = orjson.loads(orjson.dumps({
        "experiment": EXPERIMENT, "seed": RUN_SEED, "overrides": EXPERIMENTS[EXPERIMENT],
        "stages": RUN_STAGES, "settings": engine.config_snapshot(),
    }))
    if (RUN_DIR / "settings.json").is_file():  # Resumed: settings change only with a new run
        started = orjson.loads((RUN_DIR / "settings.json").read_bytes())
        changed = sorted(k for k, v in settings["settings"].items()
                         if started["settings"].get(k) != v)
        if changed or any(started[k] != settings[k] for k in ("experiment", "seed", "stages")):
            raise InvalidInput(f"run {RUN_DIR} was started with other settings {changed}; a new "
                               f"configuration needs a new experiment entry (commit)")
    else:
        engine.write_json(RUN_DIR / "settings.json", settings | {"started_at": utc_now()})
    started_at = orjson.loads((RUN_DIR / "settings.json").read_bytes())["started_at"]

    # Data (splits by building from the manifest; a broken copy fails here, not mid-run)
    manifest = shards.read_manifest(DATASET_DIR)
    problems = shards.verify_dataset(DATASET_DIR, ("train", "val"), manifest)
    if problems:
        raise InvalidInput(f"{DATASET_DIR} has {len(problems)} problems, copy it again: "
                           f"{problems[:5]}")
    index = {split: data.index_split(DATASET_DIR, split) for split in ("train", "val")}

    # Frozen test cases never reach training or validation (data/frozen/test_sets.json)
    frozen = orjson.loads(FROZEN_TESTS.read_bytes()) if FROZEN_TESTS.is_file() else {}
    used = set().union(*(data.verify_index(value, manifest, split)
                         for split, value in index.items()))
    leaked = sorted(used.intersection(frozen.get(DATASET, {}).get("cases", ())))
    if leaked:
        raise InvalidInput(f"{len(leaked)} frozen test buildings of {DATASET} are in train or "
                           f"val: {leaked[:5]}")

    # TODO PF-26 (M2): Staged training: heads individually, then joint with selective fine-tuning
    # How: for stage in STAGE_ORDER: model gains the stage's heads (strict=False load of earlier
    # How: weights); set_trainable to STAGES[stage]["train"]; fresh optimizer per stage
    # How: vector and annotation stages on cached features with the dense parts frozen
    # How: joint: data "images" with random views and gpu_augment; backbone_top unfrozen with
    # How: layer-wise decay; all main losses; best by mean of room F1, line F1, dimension F1
    # How: each finished stage's best weights registered as its own version (ablation baseline)
    # Test: TR-PF-02, TU-PF-23

    # TODO PF-33 (M3): Loss-scale probe, auxiliary stage and documented ablations
    # How: before each stage: LOSS_PROBE_STEPS steps without update, mean of every part printed
    # How: and written to the run ledger (research/experiments/tracking.py) with LOSS_WEIGHTS
    # How: "aux" appended to STAGE_ORDER: topology, reprojection, NLL and metric terms switched on
    # How: ablation switches = the STAGES and LOSS_WEIGHTS tables; one run per removed term, same
    # How: data, steps and seeds; results reported per term (plan 4.1: scaling and ablations)
    # How: after training: quality.fit_quality on train / val -> QUALITY_PATH, hash in meta
    # Test: TU-PF-42

    # Resume: the newest checkpoint of this run (local disk or Drive); finished stages never rerun
    path = engine.latest_checkpoint()
    if path is None and (RUN_DIR / "metrics.jsonl").is_file():
        raise InvalidInput("epoch history exists without a checkpoint; restore it before resuming")
    resume = orjson.loads(path.with_suffix(".json").read_bytes())["stage"] if path else None
    for stage in RUN_STAGES[RUN_STAGES.index(resume) if resume else 0 :]:
        # Model: heads of the stages so far
        torch.manual_seed(RUN_SEED)
        model = build_model(stage_heads(RUN_STAGES[: RUN_STAGES.index(stage) + 1]),
                            backbone=BACKBONE)
        weights = weights_hash(model.backbone) if model.backbone is not None else None

        # Data: the cached sheet subset; TRAIN_FRACTION keeps whole buildings at equal steps
        mode, cache, sheets, values, cache_id = split_data(stage, "train", index["train"],
                                                           manifest, model.backbone, weights)
        val_mode, val_cache, _, val_values, _ = split_data(stage, "val", index["val"], manifest,
                                                           model.backbone, weights)
        kept = np.flatnonzero(data.building_subset(index["train"].keys[sheets], TRAIN_FRACTION))
        epochs = round(STAGES[stage]["epochs"] / TRAIN_FRACTION)
        every = round(1 / TRAIN_FRACTION)  # Evaluate at the steps of a full-data run
        epoch_items = len(kept) - len(kept) % BATCH_SHEETS
        if epoch_items == 0:
            raise InvalidInput(f"{len(kept)} training sheets, fewer than BATCH_SHEETS")
        items = data.stage_items(len(kept), epochs, RUN_SEED)
        items[:, 1] = values[kept][items[:, 1]]

        # Optimisation: AdamW with warm-up cosine over the stage's steps, EMA of the weights
        optimizer, scheduler = engine.make_optimizer(model, stage,
                                                     epochs * epoch_items // BATCH_SHEETS)
        _, _, scaler = engine.amp_settings()
        ema = engine.make_ema(model)
        state = engine.new_state(stage, epoch_items, manifest["hash"], cache_id)
        pending = False
        if resume == stage:
            state = engine.load_checkpoint(path, model, optimizer, scheduler, scaler, ema)
            found = (state["manifest"], state["cache"], state["epoch_items"])
            if found != (manifest["hash"], cache_id, epoch_items):
                raise InvalidInput(f"checkpoint {path} was trained on other data {found}; move it "
                                   f"away to start fresh")
            pending = pending_validation(state)
            engine.mirror(path, orjson.loads(path.with_suffix(".json").read_bytes()))
        resume = None

        # Loaders: train items sliced at the resumed item; val workers reused every epoch
        loader = iter(data.make_loader(index["train"], items[state["item"] :], mode, True, cache))
        val_items = np.stack([np.zeros_like(val_values), val_values], axis=1)
        val_loader = data.make_loader(index["val"], val_items, val_mode, False, val_cache)
        eval_model = ema.module if ema is not None else model  # Selected weights: EMA if enabled

        tick = time.monotonic()
        while pending or state["epoch"] < epochs:
            parts = {} if pending else engine.train_epoch(model, loader, optimizer, scheduler,
                                                          scaler, stage, state, ema)
            pending = False
            if state["epoch"] % every and state["epoch"] < epochs:
                continue
            metrics = engine.evaluate(eval_model, val_loader, stage)
            best = state["best"] is None or metrics["select"] > state["best"]
            if best:  # Selection on val only (SELECT[stage])
                state["best"] = metrics["select"]
                engine.save_checkpoint(CHECKPOINT_DIR / f"best-{stage}.pt", model, optimizer,
                                       scheduler, scaler, state, ema)
            record = {
                "experiment": EXPERIMENT, "seed": RUN_SEED, "stage": stage,
                "epoch": state["epoch"], "epochs": epochs, "step": state["step"],
                "train": {k: v for k, v in parts.items() if k != "skipped"}, "val": metrics,
                "skipped": parts.get("skipped", 0), "skipped_total": state["skipped"],
                "best": best, "minutes": (time.monotonic() - tick) / 60, "at": utc_now(),
            }
            with open(RUN_DIR / "metrics.jsonl", "ab") as file:
                file.write(orjson.dumps(record) + b"\n")
            print(f"{stage} epoch {state['epoch']}/{epochs}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in record["train"].items())
                  + "  |  val " + "  ".join(f"{k} {metrics[k]:.4f}" for k in PRINT_METRICS)
                  + f"  |  skipped {record['skipped']}  {record['minutes']:.1f} min"
                  + ("  best" if best else ""))
            tick = time.monotonic()

    # Final weights: the best checkpoint of the last stage (EMA weights if enabled), on val
    engine.wait_mirror()
    best_path = engine.latest_checkpoint(f"best-{stage}")
    if best_path is None:
        raise InvalidInput("selected checkpoint is missing; restore it before finishing")
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    if (best_ckpt["state"]["manifest"] != manifest["hash"]
            or best_ckpt["state"]["best"] != state["best"]):
        raise InvalidInput("selected checkpoint differs from the dataset or best validation score")
    if path is not None:
        engine.mirror(best_path, orjson.loads(best_path.with_suffix(".json").read_bytes()))
    weights_state = best_ckpt["model"]
    if best_ckpt["ema"] is not None:  # AveragedModel keys: "module.<name>" and "n_averaged"
        weights_state = {k.removeprefix("module."): v for k, v in best_ckpt["ema"].items()
                         if k.startswith("module.")}
    model.load_state_dict(weights_state)
    metrics, sweep = engine.evaluate(model, val_loader, stage, validation_sweep=True)
    engine.write_json(RUN_DIR / "val_thresholds.json", sweep)
    # Test split: once per finished configuration by research/experiments/planformer_test_split.py
    # (frozen-test guard of research/datasets; the product never imports research)

    # Save + register: the effective licence is the most restrictive of own, backbone and data
    engine.wait_mirror()
    version = f"{RUN_NAME}-{started_at[:19].replace('-', '').replace(':', '')}"
    entry = registry.read_index()["models"].get("planformer", {}).get(version)
    if entry is None:  # A session that closed after registering does not register twice
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        weights_file = MODEL_PATH.parent / "versions" / f"{version}.pt"  # Never overwritten
        weights_file.parent.mkdir(exist_ok=True)
        shutil.copyfile(MODEL_PATH, weights_file)
        entry = registry.register_model("planformer", version, weights_file, {
            "licence": "product_ok", "data_licences": [manifest["licence"]],
            "datasets": [manifest["hash"]], "parents": backbone_parent(model.backbone),
            "metrics": metrics, "stages": list(RUN_STAGES), "experiment": EXPERIMENT,
            "seed": RUN_SEED, "run_dir": str(RUN_DIR), "config": engine.config_snapshot(),
        })
    engine.write_json(RUN_DIR / "result.json", {
        "version": version, "weights": entry["path"], "sha256": entry["sha256"],
        "licence": entry["licence"], "metrics": metrics, "stages": list(RUN_STAGES),
        "dataset_hash": manifest["hash"], "finished_at": utc_now(),
    })
    print(f"Final {RUN_NAME}: planformer {version} ({entry['licence']})  "
          + "  ".join(f"{k} {metrics[k]:.4f}" for k in PRINT_METRICS))
