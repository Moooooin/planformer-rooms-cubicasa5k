"""Research-only Raster2Seq wrapper (CC BY-NC checkpoints, ADR-011): inference, protocol, VLM."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from research.benchmarks import floorplan_eval
from research.benchmarks.floorplan_eval import IMAGE_SIZE, R2S_DIR
from research.datasets import registry as data_registry
from trajanos.config import DATA_DIR, PRODUCT_MODE
from trajanos.core.errors import LicenceViolation
from trajanos.core.geometry.polygons import Polygons
from trajanos.core.hashing import hash_bytes
from trajanos.models import registry as model_registry
from trajanos.models.perception_interface.candidates import EDGE_NAMES, make_graph

# Licence: Raster2Seq code and checkpoints (Cornell VAILab, huggingface.co/haopt/Raster2Seq) are
# used only here under research/. Code MIT, checkpoints CC BY-NC 4.0 (LICENSE-CHECKPOINTS at the
# pinned revision), CubiCasa5K data CC BY-NC-SA 4.0. Never imported by src/trajanos; refused
# when PRODUCT_MODE is on; anything trained or distilled from it is registered research_only
# (ADR-011, OD-04). Setup (checkout, venv, patches, checkpoint): setup_raster2seq.sh
LICENCE_CLASS = "research_only"
R2S_CODE_URL = "https://github.com/Cornell-VAILab/Raster2Seq"
R2S_COMMIT = "d938188027cd4f2bed9f95c883e5cc6d80b507f5"  # Pinned commit of the official code
R2S_HF_REPO = "haopt/Raster2Seq"
R2S_REVISION = "58e66d2887a581e4c9750a905872901ea92e4318"  # Pinned checkpoint revision
R2S_CHECKPOINT = "cubicasa5k"  # Hugging Face subfolder: checkpoint.pth + config.json
CHECKPOINT_DIR = R2S_DIR / "checkpoints"  # Snapshot of R2S_HF_REPO at R2S_REVISION
R2S_PYTHON = R2S_DIR / ".venv" / "bin" / "python"  # Separate venv; load_model / predict run there
MODEL_NAME = "raster2seq_cubicasa5k"  # Registry name of the EMA weights (eval.py --ema4eval)
DATASET_DIR = DATA_DIR / "datasets" / "cubicasa5k_r2s"  # coco/ (official) + test/annotations.json
RUN_DIR = DATA_DIR / "runs" / "raster2seq"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Note: "mps" works too
SUBPROCESS_ENV = {"MPLBACKEND": "Agg", "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES"}
EVAL_WORKERS = 0  # eval.py --num_workers; macOS spawn cannot pickle its local collate function
PUBLISHED_ROOM_F1 = 88.7  # CubiCasa5K RoomF1 of the semantic model as published (plan 16.1)
# CubiCasa5K test split as published (precision, recall, F1 in %), floorplan_eval names
PUBLISHED = {
    "room": (89.3, 88.0, 88.7), "corner": (61.0, 57.8, 59.4), "angle": (38.4, 36.4, 37.4),
    "room_sem": (64.4, 63.2, 63.8), "window_door": (78.9, 76.7, 77.8),
}
# CC5K_CLASS_MAPPING_2 index -> name; 11 is the class the model gives <sep> and <eos> tokens
CC5K_CLASSES = {
    0: "Outdoor", 1: "Kitchen", 2: "Living Room", 3: "Bed Room", 4: "Bath", 5: "Entry",
    6: "Storage", 7: "Garage", 8: "Undefined", 9: "Window", 10: "Door", 11: "Separator",
}
VLM_CLI_VERSION = ""  # Note: pinned Gemini CLI version of the official vlm_refinement
VLM_BUDGET = {"calls_per_image": None, "seconds_per_image": None}  # Note: fixed before runs
FINE_TUNE_ALLOWED = False  # Note: True only after written clearance (OD-03 own plans, OD-04)

_MODEL = {}  # "model", "args" -> the official model on DEVICE and its eval.py arguments
# Parameter count in the official venv: the model as eval.py builds it from the given flags
COUNT_SCRIPT = """
import json, sys
from datasets.discrete_tokenizer import DiscreteTokenizer
from eval import get_args_parser
from models import build_model
args = get_args_parser().parse_args(sys.argv[1:])
if args.disable_poly_refine:
    args.with_poly_refine = False
tokenizer = DiscreteTokenizer(args.num_bins, args.seq_len, add_cls=args.add_cls_token)
args.vocab_size = len(tokenizer)
model = build_model(args, train=False, tokenizer=tokenizer)
print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()),
                  "trainable_parameters": sum(p.numel() for p in model.parameters()
                                              if p.requires_grad)}))
"""
# Speed in the official venv (research/benchmarks/speed.py): the model as eval.py builds and
# loads it, the official generate() as predict.py and eval.py --measure_time call it. Seconds per
# image at batch 1 and per batch (eval.py's --batch_size and the given one), from the uint8
# test-mode image in memory to the polygons (input as poly_data.py builds it: (1 / 255) * uint8
# [3, S, S]); then eval.py's own
# --measure_time protocol on the first image (10 warm-ups, 50 runs, CUDA events). Its
# torch.compile wraps forward(), which generate() never calls, so the uncompiled model is timed
SPEED_SCRIPT = """
import json, sys, time
import numpy as np
import torch
from datasets.discrete_tokenizer import DiscreteTokenizer
from engine import generate
from eval import get_args_parser
from models import build_model

images_file, checkpoint, warmup, batch, out = sys.argv[1:6]
warmup, batch = int(warmup), int(batch)
args = get_args_parser().parse_args(sys.argv[6:])
if args.disable_poly_refine:
    args.with_poly_refine = False
device = "cuda" if torch.cuda.is_available() else "cpu"
cuda = device == "cuda"
tokenizer = DiscreteTokenizer(args.num_bins, args.seq_len, add_cls=args.add_cls_token)
args.vocab_size = len(tokenizer)
model = build_model(args, train=False, tokenizer=tokenizer)
model.to(device)
state = torch.load(checkpoint, map_location="cpu", weights_only=False)["ema"]
model.load_state_dict(state, strict=False)
for param in model.parameters():
    param.requires_grad = False
model.eval()
images = np.load(images_file)


def run(rows):
    samples = [(1 / 255) * torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
               for image in rows]
    with torch.no_grad():
        return generate(model, [x.to(device) for x in samples], semantic_rich=True,
                        use_cache=True, per_token_sem_loss=args.per_token_sem_loss,
                        drop_wd=args.drop_wd, poly2seq=True)


def timed(rows):
    if cuda:
        torch.cuda.synchronize()
    tick = time.perf_counter()
    run(rows)
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - tick


def peak():
    return torch.cuda.max_memory_allocated() if cuda else None


for i in range(warmup):
    run(images[i : i + 1])
if cuda:
    torch.cuda.reset_peak_memory_stats()
batch1 = [timed(images[i : i + 1]) for i in range(len(images))]
batch1_peak = peak()
batched = {}
for size in sorted({args.batch_size, batch}):
    run(images[:size])
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    seconds = [timed(images[i : i + size]) for i in range(0, len(images), size)]
    batched[size] = {"seconds": seconds, "peak_bytes": peak()}

image = torch.from_numpy(images[0]).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
official = []
if cuda:
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        _ = model.forward_inference(image)
    with torch.no_grad():
        for rep in range(50):
            starter.record()
            _ = generate(model, image, semantic_rich=args.semantic_classes > 0, use_cache=True,
                         per_token_sem_loss=args.per_token_sem_loss, drop_wd=args.drop_wd,
                         poly2seq=args.poly2seq)
            ender.record()
            torch.cuda.synchronize()
            official.append(starter.elapsed_time(ender))

with open(out, "w") as file:
    json.dump({"torch": torch.__version__, "cuda": torch.version.cuda, "device": device,
               "gpu": torch.cuda.get_device_name() if cuda else None,
               "parameters": sum(p.numel() for p in model.parameters()), "images": len(images),
               "batch1_s": batch1, "batch1_peak_bytes": batch1_peak, "batched": batched,
               "measure_time_ms": official}, file)
"""


def require_research_mode():
    """Raise LicenceViolation when PRODUCT_MODE is on; called first by every function here."""
    if PRODUCT_MODE:
        raise LicenceViolation("raster2seq is research_only (CC BY-NC checkpoints, ADR-011); "
                               "set TRAJANOS_PRODUCT_MODE=0 for research runs")


def official_flags():
    """eval.py flags of the checkpoint's config.json (= tools/eval_cc5k.sh) without the paths."""
    config = json.loads((CHECKPOINT_DIR / R2S_CHECKPOINT / "config.json").read_text())
    flags = []
    for key, value in config["inference_args"].items():
        if key not in ("dataset_root", "eval_set", "output_dir"):
            flags.append(f"--{key}" if value is True else f"--{key}={value}")
    return flags


def count_parameters():
    """All and trainable parameters of the official model, counted in its venv (COUNT_SCRIPT)."""
    out = subprocess.run([str(R2S_PYTHON.absolute()), "-c", COUNT_SCRIPT, *official_flags()],
                         cwd=R2S_DIR, check=True, capture_output=True, text=True,
                         env=os.environ | SUBPROCESS_ENV)
    return json.loads(out.stdout.strip().splitlines()[-1])


def measure_speed(images_file, warmup, batch, out):
    """Official model's timings on uint8 images [N, S, S, 3] in its venv (SPEED_SCRIPT), as dict."""
    require_research_mode()
    checkpoint = (CHECKPOINT_DIR / R2S_CHECKPOINT / "checkpoint.pth").resolve()
    paths = [str(Path(images_file).resolve()), str(checkpoint)]
    subprocess.run([str(R2S_PYTHON.absolute()), "-c", SPEED_SCRIPT, *paths, str(warmup),
                    str(batch), str(Path(out).resolve()), *official_flags()],
                   cwd=R2S_DIR, check=True, env=os.environ | SUBPROCESS_ENV)
    return json.loads(Path(out).read_text())


def register_weights():
    """Registry version of the pinned EMA weights, extracted from the checkpoint once."""
    version = R2S_REVISION[:12]
    if version in model_registry.read_index()["models"].get(MODEL_NAME, {}):
        return version

    # The pinned file also holds the training args (a Namespace) -> full unpickling, once
    checkpoint_path = CHECKPOINT_DIR / R2S_CHECKPOINT / "checkpoint.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    path = model_registry.MODEL_DIR / "raster2seq" / f"{R2S_CHECKPOINT}_{version}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(checkpoint["ema"]), path)  # No "module." keys -> eval.py's renaming is a no-op
    meta = {"licence": LICENCE_CLASS, "source": R2S_HF_REPO, "revision": R2S_REVISION,
            "commit": R2S_COMMIT, "data_licences": ["research_only"], "datasets": ["cubicasa5k"]}
    model_registry.register_model(MODEL_NAME, version, path, meta)
    return version


def load_model():
    """Official model with the pinned checkpoint, loaded once per process."""
    require_research_mode()
    if "model" in _MODEL:
        return _MODEL["model"]

    # Official packages (models, datasets, util, engine) first on the path, as when run from R2S_DIR
    if str(R2S_DIR.resolve()) not in sys.path:
        sys.path.insert(0, str(R2S_DIR.resolve()))
    from datasets.discrete_tokenizer import DiscreteTokenizer
    from eval import get_args_parser
    from models import build_model

    # Build as predict.py does: eval.py arguments, tokenizer, model, EMA weights, no grad
    args = get_args_parser().parse_args(official_flags())
    if args.disable_poly_refine:
        args.with_poly_refine = False
    tokenizer = DiscreteTokenizer(args.num_bins, args.seq_len, add_cls=args.add_cls_token)
    args.vocab_size = len(tokenizer)
    model = build_model(args, train=False, tokenizer=tokenizer)
    state = model_registry.load_weights(MODEL_NAME, register_weights())
    model.load_state_dict(state, strict=False)  # kv-cache buffers are not model keys (as eval.py)
    for param in model.parameters():
        param.requires_grad = False

    _MODEL["model"] = model.to(DEVICE).eval()
    _MODEL["args"] = args
    return _MODEL["model"]


def predict(case, settings):
    """Study A prediction of the original Raster2Seq on one sheet image."""
    require_research_mode()
    from research.baselines import methods  # Here, since methods imports this module

    model = load_model()
    from datasets.transforms import ResizeAndPad
    from detectron2.data import transforms as T
    from engine import generate

    # Preprocessing of the official predict.py: RGB, ResizeAndPad(256, white), (1 / 255) * uint8
    start = time.perf_counter()
    args = _MODEL["args"]
    image = np.array(Image.fromarray(np.asarray(case["image"])).convert("RGB"))
    aug_input = T.AugInput(image)
    T.AugmentationList([ResizeAndPad((args.image_size, args.image_size), pad_value=255)])(aug_input)
    x = (1 / 255) * torch.as_tensor(np.ascontiguousarray(aug_input.image.transpose(2, 0, 1)))

    # Official decoding, then its --save_pred format (polygons in the 256 frame, class ids)
    with torch.inference_mode():
        outputs = generate(model, x[None].to(DEVICE), semantic_rich=True, use_cache=True,
                           per_token_sem_loss=args.per_token_sem_loss, poly2seq=True)
    output = [{"segmentation": poly.astype(float).tolist(), "category_id": int(label)}
              for poly, label in zip(outputs["room"][0], outputs["labels"][0], strict=True)]

    converted = to_polygons(output, case["sheet"])
    return methods.make_prediction(
        rooms=converted["rooms"], walls=converted["walls"], openings=converted["openings"],
        seconds=time.perf_counter() - start, notes=[f"raster2seq@{R2S_COMMIT}", LICENCE_CLASS],
    )


def room_edges(xy, offsets):
    """Closed-ring edges [V, 4] (x0 y0 x1 y1) of ragged rings and the ring of each edge."""
    following = np.arange(1, len(xy) + 1)
    following[offsets[1:] - 1] = offsets[:-1]  # Last vertex of a ring -> its first
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return np.concatenate([xy, xy[following]], axis=1), ring


def to_polygons(output, sheet):
    """Room Polygons and classes in the sheet frame from the official output format."""
    # Undo ResizeAndPad: 256 frame -> sheet px (int resized size, padding pad // 2 top and left)
    width, height = sheet["size"]
    scale = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    new_w, new_h = int(width * scale), int(height * scale)
    offset = np.array([(IMAGE_SIZE - new_w) // 2, (IMAGE_SIZE - new_h) // 2])
    factor = np.array([width / new_w, height / new_h])

    # 2 points -> opening (wd_as_line), 3 or more -> room (as _process_predictions splits them)
    rooms = [item for item in output if len(item["segmentation"]) >= 3]
    openings = [item for item in output if len(item["segmentation"]) == 2]
    sizes = [len(item["segmentation"]) for item in rooms]
    xy = np.array([p for item in rooms for p in item["segmentation"]], dtype=np.float64)
    xy = (xy.reshape(-1, 2) - offset) * factor  # [V, 2]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)  # [Nr + 1]
    opening_xy = np.array([item["segmentation"] for item in openings], dtype=np.float64)
    opening_xy = (opening_xy.reshape(-1, 2, 2) - offset) * factor  # [No, 2, 2]

    return {
        "rooms": Polygons(xy, offsets, np.full(len(rooms), -1, dtype=np.int64)),
        "room_classes": [CC5K_CLASSES[item["category_id"]] for item in rooms],
        "walls": room_edges(xy, offsets)[0],  # Room edges; Raster2Seq predicts no walls
        "openings": opening_xy.reshape(-1, 4),
        "opening_classes": [CC5K_CLASSES[item["category_id"]] for item in openings],
    }


def to_candidate_graph(rooms, sheet):
    """CandidateGraph from Raster2Seq rooms, so research can feed it to the reconstruction."""
    # Research use only; the product never receives such a graph. Room edges bound their room
    walls, ring = room_edges(rooms.xy, rooms.offsets)
    return make_graph(
        sheet, f"raster2seq@{R2S_COMMIT}", room_xy=rooms.xy, room_offsets=rooms.offsets,
        room_score=np.ones(len(rooms.offsets) - 1), wall_seg=walls, wall_score=np.ones(len(walls)),
        edge_type=np.full(len(walls), EDGE_NAMES.index("bounds")), edge_src=np.arange(len(walls)),
        edge_dst=ring, edge_score=np.ones(len(walls)),
    )


def to_eval_format(output, image_id):
    """One image of official --save_pred output as a floorplan_eval prediction (256 frame)."""
    items = [{"polygon": item["segmentation"], "category": item["category_id"]} for item in output]
    return {"image_id": image_id, "rooms": [item for item in items if len(item["polygon"]) >= 3],
            "openings": [item for item in items if len(item["polygon"]) == 2]}


def reproduce_cubicasa(num_images=-1, device=DEVICE, split="test"):
    """Reproduce the published CubiCasa5K protocol; our reproduced RoomF1 with metadata."""
    # split "val": the same official evaluation on val, the like-for-like reference for val
    # results (published values exist for test only)
    require_research_mode()
    data_registry.dataset("cubicasa5k", "evaluation")  # Use and licence checks
    subset = "all" if num_images < 0 else num_images
    out_dir = (RUN_DIR / f"eval_{split}_{subset}_{device}").resolve()
    annotations_path = DATASET_DIR / split / "annotations.json"

    # Official evaluation (tools/eval_cc5k.sh) in its venv, with the pinned checkpoint file
    command = [
        str(R2S_PYTHON.absolute()), "eval.py", *official_flags(),
        f"--dataset_root={(DATASET_DIR / 'coco').resolve()}", f"--eval_set={split}",
        f"--checkpoint={(CHECKPOINT_DIR / R2S_CHECKPOINT / 'checkpoint.pth').resolve()}",
        f"--output_dir={out_dir}", f"--device={device}", f"--num_subset_images={num_images}",
        f"--num_workers={EVAL_WORKERS}",
    ]
    print(" ".join(command))
    start = time.perf_counter()
    subprocess.run(command, cwd=R2S_DIR, check=True, env=os.environ | SUBPROCESS_ENV)
    seconds = time.perf_counter() - start
    official = json.loads((out_dir / "results.txt").read_text())

    # The same saved predictions through our scorer, on the same (first num_images) test images
    predictions = [to_eval_format(json.loads(file.read_text()), int(file.stem))
                   for file in sorted((out_dir / "jsons").glob("*.json"))]
    (out_dir / "predictions.json").write_text(json.dumps(predictions))  # All images, one file
    annotations = json.loads(annotations_path.read_text())
    if num_images > 0:
        annotations["images"] = sorted(annotations["images"], key=lambda i: i["index"])[:num_images]
    ours = floorplan_eval.score(predictions, annotations)
    centre = floorplan_eval.score(predictions, annotations, wd_centre_lines=True)
    max_diff = float(max(abs(ours["official"][k] - official[k]) for k in official))

    # Side by side: official run, our scoring of its predictions, published
    result = {
        "room_f1": ours["room_f1"], "split": split,
        "published": PUBLISHED_ROOM_F1 if split == "test" else None,
        "official_room_f1": 100 * official["room_f1"], "max_abs_diff": max_diff,
        "identical": bool(max_diff == 0.0), "images": ours["images"], "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "seconds": seconds, **count_parameters(), "commit": R2S_COMMIT, "revision": R2S_REVISION,
        "preprocessing_hash": hash_bytes(DATASET_DIR / "coco" / "annotations" / f"{split}.json"),
        "annotations_hash": hash_bytes(annotations_path), "output_dir": str(out_dir),
        "metrics": {},
        "window_door_centre_lines": [centre[f"window_door_{k}"] for k in ("precision", "recall",
                                                                            "f1")],
    }
    official_names = {ours_name: name for name, ours_name in floorplan_eval.METRICS.items()}
    for metric, (p, r, f1) in PUBLISHED.items():
        name = official_names[metric]
        result["metrics"][metric] = {
            "official": [100 * official[f"{name}_{kind}"] for kind in ("prec", "rec", "f1")],
            "ours": [ours[f"{metric}_{kind}"] for kind in ("precision", "recall", "f1")],
            "published": [p, r, f1] if split == "test" else None,
        }
    (out_dir / "reproduction.json").write_text(json.dumps(result, indent=2))
    return result


def refine_vlm(case, settings):
    """Official VLM refinement as a separate Study A variant (raster2seq_vlm)."""
    # TODO BASE-10 (M3): Official VLM refinement variant
    # How: require_research_mode(); prediction = predict(case, settings); then the official
    # How: vlm_refinement step per its README (Gemini CLI at VLM_CLI_VERSION) via subprocess.run
    # How: with the budget VLM_BUDGET; only public or rights-cleared images, never real plans
    # How: without written permission (ADR-015, OD-08)
    # How: notes record CLI version, calls and seconds; no assumption that the published 88.7
    # How: includes refinement or that refinement helps
    # Test: TU-BASE-13
    raise NotImplementedError


def fine_tune(train_cases, settings):
    """Fair fine-tune on own plans with the PlanFormer compute budget; refused without clearance."""
    # TODO BASE-11 (M3): Fair fine-tune, gated by rights
    # How: require_research_mode(); FINE_TUNE_ALLOWED False -> core.errors.LicenceViolation
    # How: official training script with its documented hyperparameters, same data splits and
    # How: GPU hours as PlanFormer (Study A fairness), seeds from the experiment config
    # How: checkpoint registered research_only via models.registry.register_model
    # Test: TU-BASE-14
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Official CubiCasa5K evaluation of Raster2Seq")
    parser.add_argument("--images", type=int, default=-1, help="First N images, -1 = all")
    parser.add_argument("--device", default=DEVICE, help="cpu, mps or cuda")
    parser.add_argument("--split", default="test", choices=("test", "val"))
    cli = parser.parse_args()

    # The venv first matches setup_raster2seq.sh (idempotent: kept checkout, patches, checkpoint),
    # so a venv built by an older version of the script gets its pinned packages before the run;
    # online for its checkpoint check (the training processes of a session run Hub-offline)
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"} | {"R2S_DIR": str(R2S_DIR)}
    subprocess.run(["bash", os.path.join(os.path.dirname(__file__), "setup_raster2seq.sh")],
                   check=True, env=env)
    result = reproduce_cubicasa(cli.images, cli.device, cli.split)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, indent=2))
    for metric, rows in result["metrics"].items():
        line = "  ".join(f"{k} {'/'.join(f'{v:.2f}' for v in rows[k])}" for k in rows)
        print(f"{metric:12s} {line}")
