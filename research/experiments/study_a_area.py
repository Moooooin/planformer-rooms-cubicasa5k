"""Study A room areas (exploratory, after test scoring): area errors of matched rooms, TARGET."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment

from research.baselines.raster2seq import require_research_mode
from research.benchmarks.floorplan_eval import IOU_THRESHOLD, pred_scene
from research.experiments.planformer_rooms import CI
from research.experiments.study_a_rooms import (
    BOOT_SEED,
    OVERLAP,
    R2S_EVAL,
    cluster_weights,
    clusters,
    load_runs,
    r2s_predictions,
)
from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput
from trajanos.models.planformer.config import ROOM_DATASET_DIR

# Not pre-registered: computed after the single test pass, on the frozen comparison's inputs
TOLERANCES = (0.02, 0.03)  # Relative area errors reported for matched rooms
TARGET = 0.03  # Relative area error of the per-plan figures and the paired comparison
OFFSETS = (0.5, 1.0)  # Outward boundary offsets (px) of the frame's resolution floor
BLOCK = 500  # Bootstrap replicates per weighted-median block (memory: BLOCK x matched rooms)
OUT = DATA_DIR / "runs" / "study_a" / "rooms_area.json"


def polygons(rooms):
    """Valid shapely polygons of point lists (fewer than 3 points -> empty)."""
    shapes = [shapely.Polygon(np.asarray(room, dtype=np.float64)) if len(room) >= 3
              else shapely.Polygon() for room in rooms]
    return shapely.buffer(np.array(shapes, dtype=object), 0)  # Repeated vertices, self-touching


def match(gt, pred):
    """Ground-truth and predicted indices of the one-to-one matches with polygon IoU > 0.5."""
    if not len(gt) or not len(pred):
        return np.zeros(0, int), np.zeros(0, int)
    inter = shapely.area(shapely.intersection(gt[:, None], pred[None, :]))  # [G, P]
    union = shapely.area(gt)[:, None] + shapely.area(pred)[None, :] - inter
    iou = inter / union
    rows, cols = linear_sum_assignment(-iou)
    keep = iou[rows, cols] > IOU_THRESHOLD  # Strict, as the official room match
    return rows[keep], cols[keep]


def image_errors(record, prediction):
    """Relative area errors of the matched GT rooms, GT room count and the plan's union error."""
    gt = polygons([room["polygon"] for room in record["rooms"]])
    gt = gt[shapely.area(gt) > 0]
    pred = polygons(pred_scene(prediction)[0])  # Rooms as the evaluator reads them
    rows, cols = match(gt, pred)
    errors = np.abs(shapely.area(pred[cols]) - shapely.area(gt[rows])) / shapely.area(gt[rows])
    gt_union = shapely.area(shapely.union_all(gt))
    union = abs(shapely.area(shapely.union_all(pred)) - gt_union) / gt_union
    return errors, len(gt), union


def method_errors(predictions, records):
    """Per-room errors with their image index, GT rooms and union error per image (record order)."""
    by_id = {int(p["image_id"]): p for p in predictions}
    missing = [r["image_id"] for r in records if int(r["image_id"]) not in by_id]
    if missing:
        raise InvalidInput(f"{len(missing)} test images without a prediction, e.g. {missing[:5]}")
    parts = [image_errors(r, by_id[int(r["image_id"])]) for r in records]
    errors = np.concatenate([e for e, _, _ in parts])
    image = np.repeat(np.arange(len(parts)), [len(e) for e, _, _ in parts])
    rooms = np.array([n for _, n, _ in parts], dtype=np.float64)
    union = np.array([u for _, _, u in parts])
    return {"errors": errors, "image": image, "rooms": rooms, "union": union}


def quantile(values, weights, q):
    """Lower weighted q-quantile of values per weight row: weights [R, K] -> [R]."""
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[:, order], axis=1)
    index = np.argmax(cum >= q * cum[:, -1:], axis=1)
    return values[order][index]


def stats(raw, weights):
    """Area figures of one method for image weights [R, I] (rows of ones -> the point values)."""
    size = len(raw["rooms"])
    found = np.bincount(raw["image"], minlength=size).astype(np.float64)  # [I]
    within = {t: np.bincount(raw["image"], raw["errors"] <= t, minlength=size) for t in TOLERANCES}
    every = within[TARGET] == raw["rooms"]  # Every GT room of the plan found and within TARGET
    total = weights.sum(axis=1)
    medians = np.concatenate([quantile(raw["errors"], w[:, raw["image"]], 0.5)
                              for w in np.split(weights, range(BLOCK, len(weights), BLOCK))])
    result = {
        "found": weights @ found / (weights @ raw["rooms"]),
        "median_error": medians,
        **{f"matched_within_{t:g}": weights @ within[t] / (weights @ found) for t in TOLERANCES},
        "rooms_within_target": weights @ within[TARGET] / (weights @ raw["rooms"]),
        "plans_union_within_target": weights @ (raw["union"] <= TARGET) / total,
        "plans_all_within_target": weights @ every / total,
    }
    if len(weights) == 1:
        result["p90_error"] = quantile(raw["errors"], weights[:, raw["image"]], 0.9)
        result["matched_rooms"], result["gt_rooms"] = weights @ found, weights @ raw["rooms"]
    return result


def resolution_floor(records):
    """Share of GT rooms whose area changes by more than TARGET per outward offset, and median."""
    gt = polygons([room["polygon"] for r in records for room in r["rooms"]])
    gt = gt[shapely.area(gt) > 0]
    floor = {}
    for offset in OFFSETS:
        change = shapely.area(shapely.buffer(gt, offset, join_style="mitre")) / shapely.area(gt) - 1
        floor[f"{offset:g}"] = {"over_target": float(np.mean(change > TARGET)),
                                "median_change": float(np.median(change))}
    return floor


def point(raw):
    """Point values of one method as plain floats."""
    return {k: float(v[0]) for k, v in stats(raw, np.ones((1, len(raw["rooms"])))).items()}


def analyse(run_dirs, r2s_dir=R2S_EVAL, overlap=OVERLAP):
    """Area figures per seed, seed mean and range, Raster2Seq, paired intervals and the floor."""
    require_research_mode()
    records = json.loads((ROOM_DATASET_DIR / "test" / "annotations.json").read_text())["images"]
    runs = load_runs(run_dirs)
    seeds = {name: method_errors(predictions, records) for name, _, predictions in runs}
    r2s = method_errors(r2s_predictions(r2s_dir), records)

    # Point values: each seed, their mean and range, Raster2Seq
    per_seed = {name: point(raw) for name, raw in seeds.items()}
    r2s_point = point(r2s)
    planformer = {k: {"mean": float(np.mean([s[k] for s in per_seed.values()])),
                      "range": [min(s[k] for s in per_seed.values()),
                                max(s[k] for s in per_seed.values())]}
                  for k in next(iter(per_seed.values()))}

    # Paired: same building clusters, bootstrap seed and replicates as the frozen comparison
    group = clusters(records, json.loads(overlap.read_text())["test_pairs"])
    weights = cluster_weights(group, np.random.default_rng(BOOT_SEED))
    boot_r2s = stats(r2s, weights)
    boot_pf = [stats(raw, weights) for raw in seeds.values()]
    paired = {}
    for k in ("rooms_within_target", "median_error"):
        difference = np.mean([b[k] for b in boot_pf], axis=0) - boot_r2s[k]
        paired[k] = {"planformer": planformer[k]["mean"], "raster2seq": r2s_point[k],
                     "difference": planformer[k]["mean"] - r2s_point[k],
                     "difference_ci95": np.percentile(difference, CI).tolist()}
    return {
        "exploratory": "not pre-registered; computed after the single test pass",
        "runs": list(seeds), "raster2seq_eval": str(r2s_dir), "images": len(records),
        "matching": f"class-agnostic one-to-one (Hungarian) on polygon IoU > {IOU_THRESHOLD}; "
                    "GT polygons as annotated, predictions as the evaluator reads them",
        "tolerances": TOLERANCES, "target": TARGET, "offsets_px": OFFSETS,
        "seeds": per_seed, "planformer": planformer, "raster2seq": r2s_point,
        "paired": paired, "clusters": int(group.max() + 1), "replicates": len(weights),
        "resolution_floor": resolution_floor(records),
    }


def main():
    """Room-area analysis of the finalist's tested seeds and the reproduced Raster2Seq -> OUT."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="PlanFormer room run folders with test.json")
    parser.add_argument("--r2s", type=Path, default=R2S_EVAL, help="Raster2Seq eval folder")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = analyse(args.runs, args.r2s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    # Table: seed mean [range] against Raster2Seq, then the paired intervals and the floor
    print(f"Room areas, exploratory ({result['exploratory']}): {len(result['runs'])} seeds, "
          f"{result['images']} images")
    for k, row in result["planformer"].items():
        low, high = row["range"]
        print(f"  {k:26} PlanFormer {row['mean']:9.4f} [{low:.4f}, {high:.4f}]  "
              f"Raster2Seq {result['raster2seq'][k]:9.4f}")
    for k, row in result["paired"].items():
        low, high = row["difference_ci95"]
        print(f"  paired {k}: difference {row['difference']:+.4f} [{low:+.4f}, {high:+.4f}]")
    for offset, row in result["resolution_floor"].items():
        print(f"  {offset} px outward: {row['over_target']:.3f} of GT rooms change by more than "
              f"{TARGET:.0%} (median {row['median_change']:.4f})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
