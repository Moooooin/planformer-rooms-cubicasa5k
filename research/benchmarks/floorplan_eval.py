"""Score floor-plan predictions with the official Raster2Seq protocol (R2S_DIR, IOU_THRESHOLD)."""

import sys

import numpy as np
from shapely.geometry import Polygon

from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput

R2S_DIR = DATA_DIR / "vendor" / "raster2seq"  # Pinned official checkout (setup_raster2seq.sh)
IMAGE_SIZE = 256  # Evaluation frame in px (eval.py --image_size)
IOU_THRESHOLD = 0.5  # Room match IoU (eval.py --iou_thres)
WD_AS_LINE = True  # evaluate_floor default: openings matched by their first two points
OVERLAP_FILTER = False  # poly2seq -> Evaluator_RPlan(disable_overlapping_filter=True)
# Note: False = GT doors and windows as the released run.sh builds them (--disable_wd2line:
# rectangles, the evaluator compares their first two corners); True = rectangles turned into
# centre lines first (create_coco_cc5k wd2line), the GT behind the published W&D 77.8
WD_CENTRE_LINES = False
MIN_ROOM_CORNERS = 3  # _process_predictions: fewer corners -> not a room
MIN_ROOM_AREA = 100  # px^2 after rounding; smaller rooms are dropped (_process_predictions)
F1_EPS = 1e-5  # util/eval_utils.compute_f1
LIST_KEYS = ("pred2gt_indices", "gt_polys_sorted_indcs")  # Per-scene lists, never summed

# Official metric name -> our name; the official run writes these to results.txt
METRICS = {
    "room": "room", "corner": "corner", "angles": "angle", "room_sem": "room_sem",
    "window_door": "window_door",
}


def f1_score(precision, recall):
    """F1 exactly as the official compute_f1 (with its epsilon in the denominator)."""
    return 2 * precision * recall / (precision + recall + F1_EPS)


def centre_line(polygon):
    """Door or window rectangle -> segment between the midpoints of its short sides (wd2line)."""
    corners = [p for i, p in enumerate(polygon) if i == 0 or p != polygon[i - 1]]  # Repeated corner
    if corners[0] == corners[-1]:
        corners = corners[:-1]
    if len(corners) != 4:
        corners = list(Polygon(corners).minimum_rotated_rectangle.exterior.coords)[:4]
    corners = np.array(corners, dtype=np.float64)
    mids = (corners + np.roll(corners, -1, axis=0)) / 2  # Midpoints of the 4 sides
    if np.sum((mids[0] - mids[2]) ** 2) > np.sum((mids[1] - mids[3]) ** 2):
        return mids[[0, 2]]
    return mids[[1, 3]]


def gt_scene(image, wd_centre_lines):
    """Ground truth of one image as evaluate_floor builds it (int32 by truncation)."""
    rooms = [np.array(room["polygon"]).reshape(-1, 2).astype(np.int32) for room in image["rooms"]]
    openings = [centre_line(o["polygon"]) if wd_centre_lines else np.array(o["polygon"])
                for o in image["openings"]]
    openings = [opening.reshape(-1, 2).astype(np.int32) for opening in openings]
    room_types = [room["category"] for room in image["rooms"]]
    opening_types = [opening["category"] for opening in image["openings"]]
    return rooms, room_types, openings, opening_types


def pred_scene(prediction):
    """Prediction of one image as _process_predictions hands it over (rounded, small rooms out)."""
    rooms, room_types = [], []
    for room in prediction["rooms"]:
        corners = np.around(np.array(room["polygon"], dtype=np.float64)).astype(np.int32)
        if len(corners) >= MIN_ROOM_CORNERS and Polygon(corners).area >= MIN_ROOM_AREA:
            rooms.append(corners)
            room_types.append(room["category"])

    # Openings as given: 2 endpoints, or 4 corners compared by their first two (like the GT)
    openings, opening_types = [], []
    for opening in prediction["openings"]:
        corners = np.around(np.array(opening["polygon"], dtype=np.float64)).astype(np.int32)
        if len(corners) >= 2:
            openings.append(corners)
            opening_types.append(opening["category"])
    return rooms, room_types, openings, opening_types


def load_evaluator():
    """Evaluator_RPlan class from the vendored checkout (sys.path as engine.py sets it)."""
    evaluations_dir = R2S_DIR / "evaluations"
    if not evaluations_dir.is_dir():
        raise InvalidInput(f"no Raster2Seq checkout at {R2S_DIR} (research/baselines/"
                           f"setup_raster2seq.sh)")
    if str(evaluations_dir) not in sys.path:
        sys.path.append(str(evaluations_dir))
    from rplan_eval.Evaluator import Evaluator_RPlan

    return Evaluator_RPlan


def score(predictions, annotations, wd_centre_lines=WD_CENTRE_LINES, iou_thres=IOU_THRESHOLD,
          overlap_filter=OVERLAP_FILTER):
    """Official P/R/F1 in percent per metric, the raw results.txt dict and per-scene room F1."""
    # iou_thres and overlap_filter stay at the protocol values except in robustness checks
    evaluator_class = load_evaluator()
    by_id = {int(p["image_id"]): p for p in predictions}
    images = sorted(annotations["images"], key=lambda image: image["index"])
    unknown = sorted(set(by_id) - {int(image["image_id"]) for image in images})
    if unknown:
        raise InvalidInput(f"predictions for images not in the annotations: {unknown[:10]}")

    # Per scene, in dataset order (a missing prediction scores as an empty one)
    totals, per_scene_room_f1 = None, []
    empty = {"rooms": [], "openings": []}
    for image in images:
        gt_rooms, gt_room_types, gt_openings, gt_opening_types = gt_scene(image, wd_centre_lines)
        rooms, room_types, openings, opening_types = pred_scene(
            by_id.get(int(image["image_id"]), empty)
        )
        evaluator = evaluator_class(
            disable_overlapping_filter=not overlap_filter, iou_thres=iou_thres,
            wd_as_line=WD_AS_LINE,
        )
        scene = evaluator.evaluate_scene(
            room_polys=rooms, gt_polys=gt_rooms, room_types=room_types,
            gt_polys_types=gt_room_types, window_door_lines=openings,
            gt_window_doors_list=gt_openings, window_door_lines_types=opening_types,
            gt_window_doors_type_list=gt_opening_types, img_size=(IMAGE_SIZE, IMAGE_SIZE),
        )
        per_scene_room_f1.append(100 * f1_score(scene["room_prec"], scene["room_rec"]))

        # Sum in scene order like evaluate_floor (the list keys are dropped there)
        scene = {k: v for k, v in scene.items() if k not in LIST_KEYS}
        if totals is None:
            totals = scene
        else:
            for k in totals:
                totals[k] += scene[k]

    # Mean of per-scene precision and recall, then F1 of the means (evaluate_floor + compute_f1)
    official = {k: v / float(len(images)) for k, v in totals.items()}
    for metric in METRICS:
        official[f"{metric}_f1"] = f1_score(official[f"{metric}_prec"], official[f"{metric}_rec"])

    result = {"images": len(images), "wd_centre_lines": wd_centre_lines, "official": official,
              "per_scene_room_f1": per_scene_room_f1}
    for metric, name in METRICS.items():
        result[f"{name}_precision"] = 100 * official[f"{metric}_prec"]
        result[f"{name}_recall"] = 100 * official[f"{metric}_rec"]
        result[f"{name}_f1"] = 100 * official[f"{metric}_f1"]
    return result
