"""Study A rooms: tested PlanFormer seeds against the reproduced Raster2Seq, paired by building."""

import argparse
import json
from pathlib import Path

import numpy as np
import orjson

from research.baselines.raster2seq import RUN_DIR as R2S_RUNS
from research.baselines.raster2seq import require_research_mode, to_eval_format
from research.benchmarks.floorplan_eval import score
from research.experiments.planformer_rooms import CI, F1_EPS, NAMES, OFFICIAL, WD_CENTRE_LINES
from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput
from trajanos.models.planformer.config import ROOM_DATASET_DIR

# Frozen protocol (research/studies/study_a.md, OD-06): geometry Room F1 on the 509 test images,
# PlanFormer as the mean of its seeds, non-inferior when the lower bound of the paired 95 %
# interval of the difference is above -MARGIN, superior when it is above 0
PRIMARY = "room_f1"
MARGIN = 1.0  # Room F1 points
BOOT_N = 10_000  # Replicates; each resamples test buildings (all floors of a house together)
BOOT_SEED = 0
R2S_EVAL = R2S_RUNS / "eval_test_all_cpu"  # reproduce_cubicasa() output: jsons/ per image
OUT = DATA_DIR / "runs" / "study_a" / "rooms_compare.json"
FLOORS = 10  # Original ids are house * 10 + floor (coco/annotations/test_image_id_mapping.json)


def per_image(predictions, records):
    """Per-image official precision and recall as fractions [I, M, 2], in record order."""
    by_id = {int(p["image_id"]): p for p in predictions}
    missing = [r["image_id"] for r in records if int(r["image_id"]) not in by_id]
    if missing:
        raise InvalidInput(f"{len(missing)} test images without a prediction, e.g. {missing[:5]}")
    scores = (score([by_id[int(r["image_id"])]], {"images": [r]}, WD_CENTRE_LINES) for r in records)
    return np.array([[[s[f"{n}_precision"], s[f"{n}_recall"]] for n in NAMES]
                     for s in scores]) / 100


def f1(pr, weights):
    """Official F1s (percent) of weighted image means: pr [I, M, 2], weights [R, I] -> [R, M]."""
    means = np.tensordot(weights / weights.sum(axis=1, keepdims=True), pr, axes=1)
    return 100 * 2 * means[..., 0] * means[..., 1] / (means.sum(axis=-1) + F1_EPS)


def buildings(records):
    """Building index per test record, from the official id mapping of the preprocessing."""
    mapping = json.loads((ROOM_DATASET_DIR / "coco" / "annotations" /
                          "test_image_id_mapping.json").read_text())
    house = {int(new): int(original) // FLOORS for original, new in mapping.items()}
    _, index = np.unique([house[int(r["image_id"])] for r in records], return_inverse=True)
    return index


def load_runs(run_dirs):
    """Test predictions per seed, checked: one experiment, one test split, distinct seeds."""
    runs = []
    for run_dir in map(Path, run_dirs):
        test = json.loads((run_dir / "test.json").read_text())
        predictions = orjson.loads((run_dir / "predictions_test.json").read_bytes())
        runs.append((run_dir.name, test, predictions))
    if any(len({t[key] for _, t, _ in runs}) != 1 for key in ("experiment", "test_hash")):
        raise InvalidInput("runs differ in experiment or test split: compare one configuration")
    if len({t["seed"] for _, t, _ in runs}) != len(runs):
        raise InvalidInput("a seed is given twice")
    return runs


def compare(run_dirs, r2s_dir=R2S_EVAL, generator=None):
    """Point values, paired intervals of PlanFormer - Raster2Seq and the frozen decision."""
    require_research_mode()
    generator = generator or np.random.default_rng(BOOT_SEED)
    records = json.loads((ROOM_DATASET_DIR / "test" / "annotations.json").read_text())["images"]
    runs = load_runs(run_dirs)

    # Per-image scores of both methods; each must reproduce its split-level numbers exactly
    r2s = [to_eval_format(json.loads(file.read_text()), int(file.stem))
           for file in sorted((r2s_dir / "jsons").glob("*.json"))]
    reproduction = json.loads((r2s_dir / "reproduction.json").read_text())
    pr_r2s = per_image(r2s, records)
    pr_pf = [per_image(predictions, records) for _, _, predictions in runs]
    ones = np.ones((1, len(records)))
    full_r2s = dict(zip(OFFICIAL, f1(pr_r2s, ones)[0].tolist(), strict=True))
    if abs(full_r2s[PRIMARY] - reproduction["room_f1"]) > 1e-6:
        raise InvalidInput(f"Raster2Seq per-image scores give {full_r2s[PRIMARY]}, "
                           f"reproduction.json {reproduction['room_f1']}")
    for (name, test, _), pr in zip(runs, pr_pf, strict=True):
        full = f1(pr, ones)[0]
        if any(abs(full[m] - test["metrics"][k]) > 1e-6 for m, k in enumerate(OFFICIAL)):
            raise InvalidInput(f"{name}: per-image scores do not reproduce test.json")

    # Paired grouped bootstrap: the same buildings drawn for every method in a replicate
    group = buildings(records)
    count = group.max() + 1
    draws = generator.multinomial(count, np.full(count, 1 / count), size=BOOT_N)  # [R, B]
    weights = draws[:, group].astype(float)  # [R, I]
    boot_r2s = f1(pr_r2s, weights)
    boot_pf = np.mean([f1(pr, weights) for pr in pr_pf], axis=0)  # Mean of seeds per replicate
    seeds = {name: dict(zip(OFFICIAL, f1(pr, ones)[0].tolist(), strict=True))
             for (name, _, _), pr in zip(runs, pr_pf, strict=True)}
    point_pf = {k: float(np.mean([s[k] for s in seeds.values()])) for k in OFFICIAL}
    metrics = {}
    for m, k in enumerate(OFFICIAL):
        per_seed = [s[k] for s in seeds.values()]
        metrics[k] = {
            "planformer": point_pf[k], "seed_range": [min(per_seed), max(per_seed)],
            "planformer_ci95": np.percentile(boot_pf[:, m], CI).tolist(),
            "raster2seq": full_r2s[k],
            "raster2seq_ci95": np.percentile(boot_r2s[:, m], CI).tolist(),
            "difference": point_pf[k] - full_r2s[k],
            "difference_ci95": np.percentile(boot_pf[:, m] - boot_r2s[:, m], CI).tolist(),
        }
    low = metrics[PRIMARY]["difference_ci95"][0]
    return {
        "experiment": runs[0][1]["experiment"], "runs": [name for name, _, _ in runs],
        "seeds": seeds, "metrics": metrics, "primary": PRIMARY, "margin": MARGIN,
        "non_inferior": bool(low > -MARGIN), "superior": bool(low > 0),
        "images": len(records), "buildings": int(count), "replicates": BOOT_N,
        "wd_centre_lines": WD_CENTRE_LINES, "raster2seq_eval": str(r2s_dir),
    }


def main():
    """Compare tested PlanFormer seeds with the reproduced Raster2Seq; write OUT and print."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="PlanFormer room run folders with test.json")
    parser.add_argument("--r2s", type=Path, default=R2S_EVAL, help="Raster2Seq eval folder")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = compare(args.runs, args.r2s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    # Table: every official F1 with intervals, then the decision on the primary metric
    print(f"{result['experiment']}: {len(result['runs'])} seeds, {result['images']} images, "
          f"{result['buildings']} buildings, {BOOT_N} paired replicates")
    for k, row in result["metrics"].items():
        a, b = row["difference_ci95"]
        print(f"  {k:15} PlanFormer {row['planformer']:5.1f}  Raster2Seq {row['raster2seq']:5.1f}"
              f"  difference {row['difference']:+5.2f} [{a:+5.2f}, {b:+5.2f}]")
    verdict = ("superior" if result["superior"] else "non-inferior" if result["non_inferior"]
               else "not shown non-inferior")
    print(f"{PRIMARY}: {verdict} (margin {MARGIN}) -> {args.out}")


if __name__ == "__main__":
    main()
