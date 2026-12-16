"""CubiCasa5K test layouts already in train or val, by the official Room F1 of a lookup."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from research.benchmarks.floorplan_eval import score
from research.experiments.planformer_rooms import buildings
from trajanos.config import DATA_DIR
from trajanos.models.planformer.config import ROOM_DATASET_DIR

# A test image counts as seen when the ground truth of one train or val image, submitted as its
# prediction, reaches LEAK_F1 official Room F1: a lookup alone would score like a SOTA method.
# Candidates: the CANDIDATES train or val layouts of highest room-mask IoU at MASK px
LEAK_F1 = 90.0
CANDIDATES = 10
MASK = 64  # Room-interior masks at 1/4 of the 256 frame for the candidate search
OUT = DATA_DIR / "runs" / "study_a" / "cubicasa_overlap.json"


def records(split):
    """Image records with ground-truth rooms and openings of one split (256 frame)."""
    path = ROOM_DATASET_DIR / split / "annotations.json"
    return json.loads(path.read_text())["images"]


def masks(images):
    """Flattened room-interior masks [N, MASK * MASK] (float32, 0 or 1) of image records."""
    out = np.zeros((len(images), MASK, MASK), np.uint8)
    for mask, image in zip(out, images, strict=True):
        for room in image["rooms"]:
            points = np.round(np.asarray(room["polygon"]) * MASK / 256 * 16).astype(np.int32)
            cv2.fillPoly(mask, [points], 1, shift=4)
    return out.reshape(len(images), -1).astype(np.float32)


def lookup_f1(test, other):
    """Official Room F1 (percent) of other's ground truth submitted as test's prediction."""
    prediction = {"image_id": test["image_id"], "rooms": other["rooms"],
                  "openings": other["openings"]}
    return score([prediction], {"images": [test]})["room_f1"]


def overlap():
    """Per test image: closest train or val layout, its mask IoU, lookup Room F1, seen or not."""
    test = records("test")
    pool = [("train", r) for r in records("train")] + [("val", r) for r in records("val")]
    a, b = masks(test), masks([r for _, r in pool])
    inter = a @ b.T
    iou = inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1)
    rows = []
    for i, image in enumerate(test):
        best = max((lookup_f1(image, pool[j][1]), j) for j in np.argsort(-iou[i])[:CANDIDATES])
        split, other = pool[best[1]]
        rows.append({"image_id": image["image_id"], "closest": [split, other["image_id"]],
                     "mask_iou": float(iou[i, best[1]]), "lookup_room_f1": float(best[0]),
                     "seen": bool(best[0] >= LEAK_F1)})
    seen = [r["image_id"] for r in rows if r["seen"]]

    # Test layouts repeated in another test building: one bootstrap cluster (study_a_rooms.py)
    group = buildings(test)
    inter = a @ a.T
    iou = inter / np.maximum(a.sum(1)[:, None] + a.sum(1)[None, :] - inter, 1)
    iou[group[:, None] == group[None, :]] = -1  # Same building: already one cluster
    pairs = sorted({tuple(sorted((test[i]["image_id"], test[j]["image_id"])))
                    for i in range(len(test)) for j in np.argsort(-iou[i])[:CANDIDATES]
                    if iou[i, j] >= 0 and lookup_f1(test[i], test[j]) >= LEAK_F1})
    return {"leak_f1": LEAK_F1, "candidates": CANDIDATES, "mask_px": MASK, "images": len(rows),
            "seen": seen, "unseen": len(rows) - len(seen), "test_pairs": pairs, "rows": rows}


def main():
    """Write OUT and print how many test layouts a lookup already solves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = overlap()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    f1 = sorted((r["lookup_room_f1"] for r in result["rows"]), reverse=True)
    print(f"{len(result['seen'])} of {result['images']} test layouts seen in train or val "
          f"(lookup Room F1 >= {LEAK_F1}); top lookup F1s {[round(v, 1) for v in f1[:12]]}; "
          f"{len(result['test_pairs'])} test pairs share a layout across buildings")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
