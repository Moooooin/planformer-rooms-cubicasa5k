"""Study A on val: the candidate's seeds against Raster2Seq's official evaluation on val, paired."""

import argparse
import json
from pathlib import Path

import numpy as np
import orjson

from research.baselines.raster2seq import RUN_DIR as R2S_RUNS
from research.baselines.raster2seq import require_research_mode
from research.experiments.cubicasa_overlap import CANDIDATES, LEAK_F1, lookup_f1, masks, records
from research.experiments.study_a_rooms import BOOT_SEED, f1, paired, per_image, r2s_predictions
from trajanos.config import DATA_DIR
from trajanos.models.planformer.config import ROOM_DATASET_DIR

# Val reference (STA-03): the same comparison as the test one, before any test score. PlanFormer's
# val values are optimistic (best epoch and decode chosen on val); Raster2Seq's are not
R2S_VAL = R2S_RUNS / "eval_val_all_cpu"  # raster2seq.py --split val output
OUT = DATA_DIR / "runs" / "study_a" / "rooms_val_compare.json"


def val_buildings(images):
    """Bootstrap cluster per val image: its house (original id // 10), as for test."""
    path = ROOM_DATASET_DIR / "coco" / "annotations" / "val_image_id_mapping.json"
    house = {v: int(k) // 10 for k, v in json.loads(path.read_text()).items()}
    return np.unique([house[int(image["image_id"])] for image in images], return_inverse=True)[1]


def seen_in_train(images):
    """Ids of val images whose layout a train lookup solves (cubicasa_overlap.py rule)."""
    train = records("train")
    a, b = masks(images), masks(train)
    inter = a @ b.T
    iou = inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1)
    return {image["image_id"] for i, image in enumerate(images)
            if max(lookup_f1(image, train[j]) for j in np.argsort(-iou[i])[:CANDIDATES])
            >= LEAK_F1}


def compare_val(run_dirs, r2s_dir=R2S_VAL):
    """Paired val differences of the seeds' tuned predictions against Raster2Seq, all and unseen."""
    require_research_mode()
    images = records("val")
    reproduction = json.loads((r2s_dir / "reproduction.json").read_text())
    pr_r2s = per_image(r2s_predictions(r2s_dir), images)
    if abs(f1(pr_r2s, np.ones((1, len(images))))[0][0] - reproduction["room_f1"]) > 1e-6:
        raise ValueError("Raster2Seq per-image val scores do not reproduce reproduction.json")
    pr_pf = [per_image(orjson.loads((Path(d) / "predictions_val.json").read_bytes()), images)
             for d in run_dirs]
    group = val_buildings(images)
    generator = np.random.default_rng(BOOT_SEED)
    seen = seen_in_train(images)
    keep = np.array([image["image_id"] not in seen for image in images])
    return {
        "runs": [Path(d).name for d in run_dirs], "images": len(images),
        "raster2seq_room_f1": reproduction["room_f1"],
        "metrics": paired(pr_pf, pr_r2s, group, generator),
        "unseen": {"images": int(keep.sum()),
                   "metrics": paired([p[keep] for p in pr_pf], pr_r2s[keep], group[keep],
                                     generator)},
    }


def main():
    """Write OUT and print the paired val differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run folders with predictions_val.json")
    parser.add_argument("--r2s", type=Path, default=R2S_VAL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = compare_val(args.runs, args.r2s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for label, part in (("all", result), ("unseen", result["unseen"])):
        for k, row in part["metrics"].items():
            low, high = row["difference_ci95"]
            print(f"{label:6} {k:15} PlanFormer {row['planformer']:5.2f}  Raster2Seq "
                  f"{row['raster2seq']:5.2f}  difference {row['difference']:+5.2f} "
                  f"[{low:+5.2f}, {high:+5.2f}]")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
