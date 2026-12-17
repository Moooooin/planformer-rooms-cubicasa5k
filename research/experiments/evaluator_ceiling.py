"""Evaluator ceiling: the official F1s of the ground truth submitted as its own prediction."""

import argparse
import json

import numpy as np

from research.baselines.raster2seq import require_research_mode
from research.benchmarks.floorplan_eval import centre_line, score
from research.experiments.planformer_rooms import OFFICIAL, WD_CENTRE_LINES
from trajanos.config import DATA_DIR
from trajanos.models.planformer.config import ROOM_DATASET_DIR

# No model is involved: the official evaluator scores each split's ground truth against itself.
# Every ground-truth room repeats at least one vertex (17.6 % of the vertices of val and test),
# and a repeated vertex is a corner no prediction can match twice, so Corner and Angle F1 stay
# well below 100 for any method, the published numbers included
SPLITS = ("val", "test")
OUT = DATA_DIR / "runs" / "study_a" / "evaluator_ceiling.json"


def repeated(records):
    """(repeated vertices, vertices, rooms with a repeat, rooms) of the ground-truth rooms."""
    counts = np.zeros(4, int)
    for record in records:
        for room in record["rooms"]:
            xy = np.asarray(room["polygon"], float)
            same = np.abs(xy - np.roll(xy, -1, axis=0)).sum(axis=1) < 1e-9
            counts += (int(same.sum()), len(xy), int(same.any()), 1)
    return counts.tolist()


def ceiling(split):
    """Official F1s of the split's ground truth as the prediction, and its repeated vertices."""
    records = json.loads((ROOM_DATASET_DIR / split / "annotations.json").read_text())["images"]
    # Openings as the method would predict them: the centre line the scorer reads from the GT
    truth = [{"image_id": r["image_id"], "rooms": r["rooms"],
              "openings": [o | {"polygon": np.asarray(centre_line(o["polygon"])).tolist()}
                           for o in r["openings"]]} for r in records]
    scores = score(truth, {"images": records}, WD_CENTRE_LINES)
    dup, vertices, rooms_with, rooms = repeated(records)
    return {"images": len(records), "f1": {k: float(scores[k]) for k in OFFICIAL},
            "repeated_vertices": dup, "vertices": vertices, "rooms_with_repeat": rooms_with,
            "rooms": rooms}


def main():
    """Write OUT and print the ceiling of every split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    require_research_mode()
    result = {split: ceiling(split) for split in SPLITS}
    with open(args.out, "w") as file:
        json.dump(result, file, indent=2)
    for split, row in result.items():
        print(f"{split:5} {row['images']} images: " + "  ".join(
            f"{k} {v:.2f}" for k, v in row["f1"].items())
            + f"  | repeated vertices {100 * row['repeated_vertices'] / row['vertices']:.1f} %")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
