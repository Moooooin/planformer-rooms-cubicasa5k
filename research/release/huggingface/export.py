"""Export a finished, tested PlanFormer room run as a Hugging Face folder under OUT_DIR."""

import argparse
import ast
import importlib
import io
import json
import shutil
import types
from pathlib import Path

import cv2
import numpy as np
import safetensors
import scipy
import torch
import torchvision
import yaml
from safetensors.torch import save_file

from research.baselines.raster2seq import R2S_CODE_URL, R2S_COMMIT
from research.datasets.cubicasa5k import load_split
from research.experiments.planformer_rooms import CI, OFFICIAL
from trajanos.config import DATA_DIR, MODEL_DIR
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models.planformer import engine, rooms
from trajanos.models.planformer.config import DINOV3_CONVNEXT_HUB, ROOM_DATASET_DIR

# Paths (the release folder is written locally only; publishing is the owner's step)
OUT_DIR = DATA_DIR / "release" / "huggingface"  # One folder per exported version
COMPARE = DATA_DIR / "runs" / "study_a" / "rooms_compare.json"  # study_a_rooms.py output
OVERLAP = DATA_DIR / "runs" / "study_a" / "cubicasa_overlap.json"  # cubicasa_overlap.py output
STANDALONE = Path(__file__).with_name("planformer_rooms.py")  # Inference code of the release
RUN_FILES = ("settings.json", "result.json", "decode.json", "test.json")

# Authorship (the Hub repository is chosen by the owner at export: --repo)
TITLE = "PlanFormer rooms"
AUTHOR = ("Leupold", "Mark-Daniel")  # Family name, given names (as on the paper)
CODE_URL = "https://github.com/Moooooin/planformer-rooms-cubicasa5k"  # Public research code

# Header grid of the card: test plans, ground truth and these weights' test predictions
GRID = "images/rooms_grid.png"
GRID_IMAGES = 4  # Columns, drawn at random with GRID_SEED: not picked by score or by hand
GRID_SEED = 0
BINARY = (".safetensors", ".png")  # Files the local-path check does not read as text

# config.json: settings that rebuild RoomNet and its decode; DINOv3 ones as the backbone's entry
SETTINGS = ("ROOM_BACKBONE", "ROOM_FRAME", "ROOM_INPUT", "ROOM_UPSAMPLE", "ROOM_STEM_DIM",
            "ROOM_DEC_DIMS", "ROOM_CATEGORIES", "ROOM_OPENINGS", "ROOM_LAMBDA_BOUNDARY",
            "ROOM_BATCH", "PIXEL_MEAN", "PIXEL_STD", "AMP")
DINOV3_SETTINGS = ("EMBED_DIM", "BACKBONE_TAPS", "DINOV3_ARCH", "DINOV3_HUB")  # Per backbone
DINOV3_SHARED = ("PATCH",)
DINOV3_CONVNEXT_SETTINGS = ("DINOV3_CONVNEXT_HUB",)  # Per backbone; architecture in the code
EQUIVALENCE_IMAGES = 16  # First val images both implementations must turn into identical output
MATCH = 1e-6  # rooms_compare.json per-seed values = test.json metrics (as study_a_rooms.py checks)

# Standalone code: module-level imports from IMPORTS only, LAZY ones inside functions
IMPORTS = ("cv2", "json", "math", "numpy", "pathlib", "safetensors", "scipy", "torch",
           "torchvision")
LAZY = ("huggingface_hub", "transformers")  # DINOv3 backbones; loading by Hub repository id
REQUIREMENTS = {"torch": torch, "torchvision": torchvision, "numpy": np, "opencv-python": cv2,
                "scipy": scipy, "safetensors": safetensors}  # pip name -> module (its version)

# Licence and card text (CubiCasa5K is CC BY-NC-SA 4.0, so the weights are non-commercial)
LICENCE_ID = "cc-by-nc-sa-4.0"  # Hub licence id
LICENCE_SPDX = "CC-BY-NC-SA-4.0"
LICENCE_NAME = ("Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International "
                "(CC BY-NC-SA 4.0)")
LICENCE_SHORT = "CC BY-NC-SA 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode"
DINOV3_LICENCE_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"
DATASET_ID = "cubicasa5k"  # Note: front-matter dataset id; replace by a Hub mirror's id if any
BACKBONES = {  # ROOM_BACKBONE -> (card name, Hub tag)
    "convnext_tiny": ("ConvNeXt-T (torchvision, ImageNet-1k initialisation)", "convnext"),
    "convnext_small": ("ConvNeXt-S (torchvision, ImageNet-1k initialisation)", "convnext"),
    "dinov3_convnext_tiny": ("DINOv3 ConvNeXt-T", "dinov3"),
    "dinov3_vits16": ("DINOv3 ViT-S/16", "dinov3"),
    "dinov3_vitb16": ("DINOv3 ViT-B/16", "dinov3"),
    "none": ("a small CNN trained from scratch", "cnn"),
}
NOTICES = {  # ROOM_BACKBONE (DINOv3 ones: "dinov3") -> notice of the encoder's initial weights
    "convnext_tiny": "The encoder was initialised with torchvision's ConvNeXt-T ImageNet-1k "
                     "weights (ConvNeXt_Tiny_Weights.IMAGENET1K_V1), distributed with "
                     "torchvision under the BSD 3-Clause licence; ImageNet's terms of access "
                     "cover the images they were trained on. The fine-tuned encoder is part of "
                     "model.safetensors; the ConvNeXt code comes from torchvision at runtime.",
    "convnext_small": "The encoder was initialised with torchvision's ConvNeXt-S ImageNet-1k "
                      "weights (ConvNeXt_Small_Weights.IMAGENET1K_V1), distributed with "
                      "torchvision under the BSD 3-Clause licence; ImageNet's terms of access "
                      "cover the images they were trained on. The fine-tuned encoder is part of "
                      "model.safetensors; the ConvNeXt code comes from torchvision at runtime.",
    "dinov3": "The encoder was initialised with Meta's DINOv3 weights ({repo} at revision "
              "{revision}), licensed under the DINOv3 License ({url}). The fine-tuned encoder "
              "in model.safetensors is derived from them, so the DINOv3 License applies to it "
              "in addition to CC BY-NC-SA 4.0. The {code} code comes from transformers at "
              "runtime.",
    "none": "The encoder was trained from scratch; no third-party weights are included.",
}
DINOV3_CODE = {"dinov3_vits16": "ViT", "dinov3_vitb16": "ViT",
               "dinov3_convnext_tiny": "ConvNeXt"}  # transformers model of each DINOv3 encoder
REFERENCES = {
    "cubicasa5k": "Kalervo et al. 2019, CubiCasa5K: A Dataset and an Improved Multi-Task Model "
                  "for Floorplan Image Analysis (Zenodo 2613548)",
    "raster2seq": "Raster2Seq (arXiv 2602.09016)",
}
METRIC_NAMES = {"room_f1": "Room F1", "corner_f1": "Corner F1", "angle_f1": "Angle F1",
                "room_sem_f1": "Room Semantic F1", "window_door_f1": "Window & door F1"}
CHECK_LABELS = {"overlap_filter": "Raster2Seq's overlap filter switched on",
                "room_iou_0.75": "stricter room match (unofficial)",
                "raster2seq_cuda": "Raster2Seq's evaluation run on a GPU instead of the CPU"}
VARIANT_LABELS = {"no_tta": "one view instead of the eight dihedral views",
                  "default_decode": "untuned default decode instead of the val-tuned one"}


def read_run(run_dir):
    """The run's result files and epoch minutes, checked to describe one finished, tested run."""
    run_dir = Path(run_dir)
    missing = [name for name in RUN_FILES if not (run_dir / name).is_file()]
    if missing:
        raise InvalidInput(f"{run_dir} lacks {missing}: export needs a finished, tested run")
    run = {name.removesuffix(".json"): json.loads((run_dir / name).read_text())
           for name in RUN_FILES}
    result, test, decode, started = run["result"], run["test"], run["decode"], run["settings"]
    if (test["version"] != result["version"] or test["seed"] != started["seed"]
            or test["experiment"] != started["experiment"]):
        raise InvalidInput(f"{run_dir}: settings.json, result.json and test.json describe "
                           f"different runs")
    if (decode["settings"] != result["decode"] or result["decode"] != test["decode"]
            or decode["tta"] != result["tta"] or result["tta"] != test["tta"]):
        raise InvalidInput(f"{run_dir}: decode settings or TTA differ between decode.json, "
                           f"result.json and test.json")
    metrics = run_dir / "metrics.jsonl"
    lines = metrics.read_text().splitlines() if metrics.is_file() else []
    minutes = [json.loads(line)["minutes"] for line in lines if line]
    return run | {"name": run_dir.name, "minutes": minutes}


def backbone_settings(backbone):
    """(settings kept as the backbone's entry, shared settings, its DINOv3 Hub setting or None)."""
    if backbone in rooms.DINOV3:
        return DINOV3_SETTINGS, DINOV3_SHARED, "DINOV3_HUB"
    if backbone in DINOV3_CONVNEXT_HUB:
        return DINOV3_CONVNEXT_SETTINGS, (), "DINOV3_CONVNEXT_HUB"
    return (), (), None  # torchvision ConvNeXt, "none": architecture and taps in the code


def release_config(run):
    """config.json: the settings that rebuild RoomNet and run its decode, TTA and provenance."""
    settings, result = run["settings"]["settings"], run["result"]
    backbone = settings["ROOM_BACKBONE"]
    own, shared, hub_setting = backbone_settings(backbone)
    chosen = {k: settings[k] for k in SETTINGS}
    chosen |= {k: settings[k][backbone] for k in own}
    chosen |= {k: settings[k] for k in shared}
    hub = None
    if hub_setting:
        hub = dict(zip(("repo", "revision"), settings[hub_setting][backbone], strict=True))
    return {
        "model": "planformer_rooms", "version": result["version"],
        "experiment": run["settings"]["experiment"], "seed": run["settings"]["seed"],
        "backbone": backbone, "dinov3_hub": hub, "settings": chosen,
        "decode": run["decode"]["settings"], "tta": result["tta"],
        "registered_sha256": result["sha256"], "licence": LICENCE_ID,
    }


def imported(nodes):
    """Top-level package names of the import statements among nodes (relative ones as ".")."""
    names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or ".").split(".")[0] if not node.level else ".")
    return names


def check_imports(path):
    """Refuse release code importing beyond IMPORTS (module level) and LAZY (in functions)."""
    tree = ast.parse(path.read_text())
    wrong = (imported(tree.body) - set(IMPORTS)) | (
        imported(ast.walk(tree)) - set(IMPORTS) - set(LAZY))
    if wrong:
        raise InvalidInput(f"{path.name} imports {sorted(wrong)}: the release runs without "
                           f"trajanos on {IMPORTS} (+ {LAZY} inside functions)")


def notice(config):
    """Third-party notice of the encoder's initial weights (DINOv3: repository and licence)."""
    hub, backbone = config["dinov3_hub"], config["backbone"]
    if hub:
        return NOTICES["dinov3"].format(**hub, url=DINOV3_LICENCE_URL, code=DINOV3_CODE[backbone])
    return NOTICES[backbone]


def num(v, digits=1, sign=False):
    """Number as card text: fixed digits, an explicit sign for differences."""
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def interval(pair, digits=1, sign=False):
    """Interval [low, high] as card text."""
    return f"[{num(pair[0], digits, sign)}, {num(pair[1], digits, sign)}]"


def verdict(part):
    """Claim of the frozen protocol for one analysis of rooms_compare.json."""
    if part["superior"]:
        return "superior (PlanFormer outperforms Raster2Seq)"
    if part["non_inferior"]:
        return "non-inferior (on par with Raster2Seq)"
    return "not shown to be non-inferior"


def gpu_hours(run):
    """Recorded training hours of a run (sum of its epoch minutes), None without metrics.jsonl."""
    return sum(run["minutes"]) / 60 if run["minutes"] else None


def model_card(run, seeds, compare, overlap, config):
    """README.md: Hub front matter and model card, every number from the run and study files."""
    settings, test, result = run["settings"]["settings"], run["test"], run["result"]
    metrics, ci95, cost = test["metrics"], test["ci95"], test["efficiency"]
    frame, backbone = settings["ROOM_FRAME"], settings["ROOM_BACKBONE"]
    categories = settings["ROOM_CATEGORIES"]
    name, tag = BACKBONES[backbone]
    hub = config["dinov3_hub"]
    primary = compare["primary"]
    main = compare["metrics"][primary]
    level = f"{CI[1] - CI[0]:g} %"
    n_seeds = len(compare["runs"])
    by_name = {seed["name"]: seed for seed in seeds}
    seen, images = len(overlap["seen"]), overlap["images"]

    # Front matter: licence, tags, data and the test metrics of these weights (model-index)
    front = {
        "license": LICENCE_ID, "library_name": "pytorch", "pipeline_tag": "image-segmentation",
        "language": "en",
        "tags": ["floor-plans", "room-segmentation", "vectorization", "cubicasa5k",
                 "raster2seq-protocol", tag, "research-only"],
        "datasets": [DATASET_ID], "metrics": ["f1"],
    }
    if hub:
        front["base_model"] = hub["repo"]
    front["model-index"] = [{"name": TITLE, "results": [{
        "task": {"type": "image-segmentation", "name": "Floor-plan room reconstruction"},
        "dataset": {"type": DATASET_ID, "name": "CubiCasa5K (Raster2Seq preprocessing)",
                    "split": "test"},
        "metrics": [{"type": "f1", "name": METRIC_NAMES[k], "value": round(metrics[k], 2),
                     "verified": False} for k in OFFICIAL],
    }]}]
    yaml_text = yaml.safe_dump(front, sort_keys=False, allow_unicode=True)

    terms = LICENCE_SHORT  # The data's licence; DINOv3-derived weights add their own
    if hub:
        terms += f" and, for its encoder, the [DINOv3 License]({DINOV3_LICENCE_URL})"
    intro = (
        f"`{TITLE}` is the dense room stage of PlanFormer: it turns a {frame} × {frame} "
        f"floor-plan raster into room polygons with {len(categories)} room types and window and "
        f"door segments. It is trained on CubiCasa5K, built on {name} with "
        f"~{num(cost['parameters'] / 1e6)}M parameters, and released for **research only** "
        f"under {terms}. Training, evaluation and the protocol history are on "
        f"[GitHub]({CODE_URL}).")
    header = (f"![PlanFormer rooms grid]({GRID})\n\n*Randomly drawn CubiCasa5K test images. "
              f"Rows: plan, ground truth, and the rooms, windows and doors these weights predict.*")

    tta_feature = (
        f"**Eight-view test-time augmentation**: probabilities are averaged over the flips and "
        f"quarter turns before decoding (one view: {METRIC_NAMES[primary]} "
        f"{num(test['variants']['no_tta'][primary])})" if config["tta"]
        else "**One view**: no test-time augmentation")
    seconds = cost["predict_s_per_image_tta" if config["tta"] else "predict_s_per_image_no_tta"]
    features = "\n".join([
        f"1. **Rooms, types and openings in one pass**: room polygons typed as "
        f"{', '.join(categories)}, plus windows and doors as segments, in the {frame} px frame "
        f"of the Raster2Seq protocol.",
        f"2. **Test {METRIC_NAMES[primary]} {num(metrics[primary])} "
        f"{interval(ci95[primary])}** for these weights (seed {test['seed']}) on the "
        f"{test['images']} CubiCasa5K test images, scored by the official Raster2Seq code. The "
        f"finalist's {n_seeds} seeds average **{num(main['planformer'])}** against "
        f"{num(main['raster2seq'])} for the reproduced Raster2Seq: difference "
        f"{num(main['difference'], 2, True)} {interval(main['difference_ci95'], 2, True)}, "
        f"{verdict(compare)}.",
        "3. **Selected and tuned on val only**: configuration, checkpoint and decode settings "
        "were chosen on the validation split, and each seed was scored on test once.",
        f"4. {tta_feature}.",
        f"5. **Self-contained inference**: `planformer_rooms.py` needs torch, torchvision, numpy, "
        f"opencv-python, scipy and safetensors (transformers for DINOv3); "
        f"{num(cost['gflops_per_view'])} GFLOPs per view; on a {cost['gpu']} the network takes "
        f"{num(seconds, 3)} s per image at batch {cost['batch']}, decoding not included.",
    ])

    decode_rows = "\n".join(f"| `{k}` | {v:g} |" for k, v in config["decode"].items())
    method = (
        f"**Dense maps.** The encoder ({name}) reads the image upsampled by a factor of "
        f"{settings['ROOM_UPSAMPLE']}, so walls of one or two pixels survive its first "
        f"downsampling; an RGB stem at half the input resolution and a UNet decoder bring its "
        f"features back to the {frame} px frame. "
        f"Per pixel the head predicts the room class (background or one of the "
        f"{len(categories)} types), the room boundary, window and door masks, a corner heatmap "
        f"and the sub-pixel offsets of the corners.\n\n"
        f"**Decode.** Room interiors are the room pixels off the boundary; their connected "
        f"components (split by a distance-transform watershed where enabled) grow back into the "
        f"room pixels and take the majority type. Each component's outer contour is simplified "
        f"(Douglas-Peucker), snapped to corner peaks, cleaned of collinear vertices and "
        f"straightened near the axes. Every window or door component becomes the long axis of "
        f"its minimum-area rectangle. The decode settings were tuned on val:\n\n"
        f"| setting | value |\n|---|---:|\n{decode_rows}\n\n"
        f"**Test-time augmentation.** With TTA the probabilities of the eight dihedral "
        f"transforms of the input are mapped back (the offsets flip and swap with the image) and "
        f"averaged before the decode.")

    install = "torch torchvision numpy opencv-python scipy safetensors huggingface_hub"
    install += " transformers" if hub else ""
    usage = (
        f"```bash\npip install {install}\n```\n\n"
        f"```python\nimport cv2\nimport numpy as np\n"
        f"from huggingface_hub import hf_hub_download\n\n"
        f"hf_hub_download(\"{config['hub_repo']}\", \"planformer_rooms.py\", local_dir=\".\")\n"
        f"from planformer_rooms import load, predict_polygons, to_frame\n\n"
        f"model = load(\"{config['hub_repo']}\")  # config.json + model.safetensors\n"
        f"plan = cv2.cvtColor(cv2.imread(\"plan.png\"), cv2.COLOR_BGR2RGB)\n"
        f"frame, scale, offset = to_frame(plan, {settings['ROOM_INPUT']})  # Aspect kept, white "
        f"padding\n"
        f"for result in predict_polygons(model, frame[np.newaxis]):\n"
        f"    for room in result[\"rooms\"]:\n"
        f"        print(room[\"label\"], room[\"polygon\"])  # Vertices in the {frame} px frame\n"
        f"```\n\n"
        f"Inputs are RGB uint8 images `[N, {settings['ROOM_INPUT']}, {settings['ROOM_INPUT']}, "
        f"{len(settings['PIXEL_MEAN'])}]` in the frame of the official Raster2Seq "
        f"preprocessing (`ResizeAndPad`: aspect kept, white padding, the odd pixel at the "
        f"bottom and right). `to_frame` approximates it with OpenCV (the official resize is "
        f"PIL bicubic) and returns the scale and offset "
        f"that map a vertex back: `original = (vertex - offset) / scale`. Each result holds "
        f"`rooms` (integer vertices, `category` as the index into "
        f"`config.json` `ROOM_CATEGORIES`, `label`) and `openings` (two endpoints, category "
        f"{' or '.join(str(c) for c in settings['ROOM_OPENINGS'])} for window or door). "
        f"`predict_polygons(model, images, tta=False)` runs one view; `predict_maps` returns the "
        f"dense uint8 maps. On CUDA the network runs under bfloat16 autocast (float16 without "
        f"bfloat16 support) as in the test run; CPU and MPS run in float32, so their results "
        f"can differ slightly.")

    files = "\n".join([
        "| file | content |", "|---|---|",
        f"| `model.safetensors` | Weights of version `{result['version']}` (registered `.pt`: "
        f"`{result['sha256']}`) |",
        "| `config.json` | Architecture, decode and TTA settings, provenance |",
        "| `planformer_rooms.py` | Model code, decode, `load`, `predict_polygons`, `to_frame` |",
        "| `eval/metrics.json` | Test metrics of these weights, the frozen Study A comparison |",
        f"| `{GRID}` | The test images above, with these weights' test predictions |",
        "| `requirements.txt` | Package versions the export was checked with |",
        "| `LICENSE`, `CITATION.cff` | Licence with third-party notices, citation |",
    ])

    uses = "\n".join([
        "# Intended Use", "",
        "- Research on floor-plan vectorisation: comparisons under the Raster2Seq protocol on "
        "CubiCasa5K, ablations and a baseline for new methods.",
        "- Room polygons as candidates that a person or a checking program verifies.", "",
        "# Out-of-Scope Use", "",
        "- Any commercial use: the licence is non-commercial, as is the training data.",
        "- Safety-critical or legally binding uses: building permits, area or dimension "
        "certificates, construction, fire safety or escape routes.",
        f"- Measurements in metres: the model works in pixels of a {frame} px frame and knows "
        f"no drawing scale.",
        "- Images that are not floor plans, and plans far from CubiCasa5K's drawing style, "
        "without a new evaluation.",
    ])

    data = (
        f"# Training Data\n\n"
        f"CubiCasa5K ({REFERENCES['cubicasa5k']}) with its official train / val / test split, "
        f"exported by the official Raster2Seq preprocessing, so both methods read the same "
        f"images and ground truth. The weights were trained on train; the checkpoint, the "
        f"configuration and the decode were selected on val; test was scored once per seed.\n\n"
        f"## Overlap between test and training layouts\n\n"
        f"**{seen} of {images}** test layouts also occur in train or val: the ground truth of a "
        f"train or val image, submitted as the prediction, reaches official Room F1 ≥ "
        f"{overlap['leak_f1']:g}. Both methods train on the same split, so these images help "
        f"both; the unseen-layout comparison below leaves them out ({overlap['unseen']} images). "
        f"Pairs of test images in different buildings that share a layout: "
        f"{len(overlap['test_pairs'])}; the buildings of a pair form one bootstrap cluster.")

    # Evaluation: these weights, the mean of the finalist's seeds and the reproduced Raster2Seq
    rows = []
    for k in OFFICIAL:
        row = compare["metrics"][k]
        mean, r2s = num(row["planformer"]), num(row["raster2seq"])
        if row["planformer"] >= row["raster2seq"]:
            mean = f"**{mean}**"
        else:
            r2s = f"**{r2s}**"
        rows.append(
            f"| {METRIC_NAMES[k]} | {num(metrics[k])} {interval(ci95[k])} | {mean} "
            f"{interval(row['planformer_ci95'])} | {r2s} {interval(row['raster2seq_ci95'])} | "
            f"{num(row['difference'], 2, True)} {interval(row['difference_ci95'], 2, True)} |")
    wd = "centre-line" if compare["wd_centre_lines"] else "rectangle-edge"
    evaluation = (
        f"# Evaluation\n\n"
        f"All {compare['images']} CubiCasa5K test images, scored by the official evaluation code "
        f"of the pinned Raster2Seq checkout ({R2S_CODE_URL}, commit `{R2S_COMMIT}`) in the "
        f"{frame} px frame. Room, Corner and Angle F1 are geometric; Room Semantic F1 also needs "
        f"the room type; window and door F1 uses {wd} ground truth. Precision and recall are "
        f"averaged per image and F1 is taken from those means. Intervals are {level} percentile "
        f"intervals of a paired bootstrap ({compare['replicates']} replicates) over "
        f"{compare['clusters']} clusters of the {compare['buildings']} test buildings: the "
        f"floors of a house are drawn together, and buildings that share a layout form one "
        f"cluster. PlanFormer is the mean of its {n_seeds} seeds in every replicate. The "
        f"intervals of these weights alone come from `test.json` ({test['bootstrap']} "
        f"replicates over buildings).\n\n"
        f"| Metric | These weights (seed {test['seed']}) | PlanFormer, mean of {n_seeds} seeds | "
        f"Raster2Seq (reproduced) | Difference |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(rows) + "\n\n"
        f"**Decision of the frozen protocol.** The primary metric is {METRIC_NAMES[primary]} "
        f"with a non-inferiority margin of {num(compare['margin'])} points. The lower bound of the "
        f"paired interval of the difference is {num(main['difference_ci95'][0], 2, True)}: "
        f"{verdict(compare)}. Raster2Seq's published value is {compare['published']:g}; "
        f"PlanFormer's own {level} interval "
        f"{'lies above' if compare['above_published'] else 'does not lie above'} it. "
        f"Window and door F1 with the released code's rectangle-edge ground truth: "
        f"{num(metrics['window_door_released_f1'])} for these weights.")

    # Per seed: point values of the comparison (= test.json), with intervals where seeds are given
    seed_rows = []
    for run_name in compare["runs"]:
        part = compare["seeds"][run_name]
        cells = [num(part["metrics"][k]["planformer"]) for k in OFFICIAL]
        if run_name in by_name:
            ci = by_name[run_name]["test"]["ci95"]
            cells = [f"{cell} {interval(ci[k])}" for cell, k in zip(cells, OFFICIAL, strict=True)]
        hours = gpu_hours(by_name[run_name]) if run_name in by_name else None
        seed_rows.append(f"| `{run_name}` | " + " | ".join(cells) + " | "
                         + ("yes" if part["non_inferior"] else "no") + " | "
                         + (num(hours) if hours is not None else "not given") + " |")
    spread = (
        "| Standard deviation | " + " | ".join(num(compare["metrics"][k]["seed_sd"], 2)
                                            for k in OFFICIAL) + " | | |\n"
        "| Range | " + " | ".join(f"{num(compare['metrics'][k]['seed_range'][0])} to "
                               f"{num(compare['metrics'][k]['seed_range'][1])}"
                               for k in OFFICIAL) + " | | |")
    seeds_text = (
        f"## Per-seed spread\n\n"
        f"Each seed of the finalist (`{compare['experiment']}`) on all test images; these weights "
        f"are `{run['name']}`. Non-inferior alone: the same paired test for that seed.\n\n"
        "| Run | " + " | ".join(METRIC_NAMES[k] for k in OFFICIAL)
        + " | Non-inferior alone | GPU hours |\n|---|" + "---:|" * (len(OFFICIAL) + 2) + "\n"
        + "\n".join(seed_rows) + "\n" + spread)

    unseen = compare["unseen"]["metrics"][primary]
    check_rows = "\n".join(
        f"| {CHECK_LABELS.get(k, k)} | {num(v['planformer'])} | {num(v['raster2seq'])} | "
        f"{num(v['difference'], 2, True)} {interval(v['difference_ci95'], 2, True)} |"
        for k, v in compare["checks"].items())
    variant_rows = "\n".join(
        f"| {VARIANT_LABELS.get(k, k)} | {num(test['variants'][k][primary])} | "
        f"{num(compare['variants_room_f1'][k])} | "
        f"{num(compare['variants'][k]['difference'], 2, True)} "
        f"{interval(compare['variants'][k]['difference_ci95'], 2, True)} |"
        for k in test["variants"])
    secondary = (
        f"## Unseen layouts\n\n"
        f"On the {compare['unseen']['images']} test images whose layout is not in train or val, "
        f"PlanFormer reaches {METRIC_NAMES[primary]} {num(unseen['planformer'])} and Raster2Seq "
        f"{num(unseen['raster2seq'])}: difference {num(unseen['difference'], 2, True)} "
        f"{interval(unseen['difference_ci95'], 2, True)}, {verdict(compare['unseen'])}.\n\n"
        f"## Evaluator options\n\n"
        f"Both methods on the same predictions, {METRIC_NAMES[primary]}, mean of the seeds:\n\n"
        f"| Option | PlanFormer | Raster2Seq | Difference |\n|---|---:|---:|---:|\n"
        f"{check_rows}\n\n"
        f"## Inference variants\n\n"
        f"The same weights with one inference step changed, {METRIC_NAMES[primary]}:\n\n"
        f"| Variant | These weights | Mean of {n_seeds} seeds | Difference to Raster2Seq "
        f"[95 % CI] |\n|---|---:|---:|---:|\n"
        f"{variant_rows}\n\n"
        f"## Efficiency\n\n"
        f"{cost['parameters']} parameters and {num(cost['gflops_per_view'])} GFLOPs per view. "
        f"On a {cost['gpu']} at batch {cost['batch']}, the network takes "
        f"{num(cost['predict_s_per_image_tta'], 3)} s per image with TTA and "
        f"{num(cost['predict_s_per_image_no_tta'], 3)} s with one view; the decode takes "
        f"{num(cost['decode_s_per_image'], 3)} s per image with "
        f"{cost['decode_workers']} worker processes.")

    # Training and its recorded cost
    s = settings
    layer_decay = (f", ViT block b at {s['ROOM_LAYER_DECAY']:g}^(last - b) on top"
                   if backbone in rooms.DINOV3 else "")
    training = (
        f"# Training\n\n"
        f"1. **Room stage** (one stage, end to end): cross-entropy + "
        f"{s['ROOM_DICE']:g} × Dice over the room classes (weight "
        f"{s['ROOM_LAMBDA_SEMANTIC']:g}), BCE + Dice of the boundary "
        f"({s['ROOM_LAMBDA_BOUNDARY']:g}) and of the window and door masks "
        f"({s['ROOM_LAMBDA_OPENING']:g}), a penalty-reduced focal loss of the corner heatmap "
        f"(α {s['FOCAL_ALPHA']:g}, β {s['FOCAL_BETA']:g}, Gaussian σ {s['ROOM_CORNER_SIGMA']:g} "
        f"px, weight {s['ROOM_LAMBDA_CORNER']:g}) and an L1 loss of the corner offsets "
        f"({s['ROOM_LAMBDA_OFFSET']:g}). AdamW, learning rate {s['ROOM_LR']:g} for decoder and "
        f"head, × {s['ROOM_BACKBONE_LR']:g} for the pretrained encoder{layer_decay}; weight "
        f"decay {s['WEIGHT_DECAY']:g}, {s['ROOM_WARMUP_STEPS']} warm-up steps, then cosine; "
        f"batch {s['ROOM_BATCH']}, {s['STAGES']['rooms']['epochs']} epochs, gradient norm "
        f"clipped at {s['ROOM_CLIP_NORM']:g}, EMA of the weights ({s['EMA_DECAY']:g}).\n\n"
        f"Augmentation: a random flip and quarter turn of image and polygons"
        f"{'' if s['ROOM_DIHEDRAL'] else ' (off)'} and a photometric jitter of up to "
        f"{s['ROOM_JITTER']:g} in saturation, contrast, brightness and gamma. The epoch with the "
        f"best mean of the stand-in val metrics gives the weights; the decode settings come from "
        f"a coordinate search on val ({s['ROOM_TUNE_PASSES']} passes) whose objective, the mean "
        f"of the five official F1s, reached {num(run['decode']['objective'])}.")

    hours, decode_hours = gpu_hours(run), run["decode"]["minutes"] / 60
    if hours is None:
        cost_text = ("The run folder holds no epoch timings (`metrics.jsonl`), so its GPU hours "
                     "are not reported.")
    else:
        cost_text = (f"Training these weights took **{num(hours)} GPU hours**: the sum of the "
                     f"recorded epoch times (training and validation) over "
                     f"{len(run['minutes'])} epochs.")
    cost_text += f" Tuning the decode on val took {num(decode_hours)} hours more."
    totals = [gpu_hours(seed) for seed in seeds]
    if seeds and None not in totals:
        cost_text += (f" The finalist's {len(seeds)} seeds took {num(sum(totals))} GPU hours of "
                      f"training together.")
    cost_text += (f" The test run used a {cost['gpu']}. Energy use and emissions were not "
                  f"measured.")

    limitations = "\n".join([
        "# Limitations", "",
        "- Trained and evaluated on CubiCasa5K only; other drawing styles, scans, photos and "
        "hand drawings are untested.",
        f"- The {frame} px frame limits the geometry: thin walls, small rooms and short openings "
        f"sit at the resolution limit, and there is no scale.",
        f"- {seen} of {images} test layouts occur in train or val, so the all-image numbers "
        f"are slightly optimistic for new layouts (see Unseen layouts).",
        "- The decode settings are tuned on CubiCasa5K val and may need retuning elsewhere.",
        "- No overlap filter: touching rooms may share edge pixels, and rooms can overlap.",
        f"- Window and door F1 depends on the reading of the ground truth: "
        f"{num(metrics['window_door_f1'])} with centre lines, "
        f"{num(metrics['window_door_released_f1'])} with the released rectangle edges.",
        "- The maps are probabilities from one training run per seed; they are not calibrated.",
    ])

    licence = (
        f"# License\n\n"
        f"Weights, configuration and code are licensed under {LICENCE_NAME} ({LICENCE_URL}), "
        f"because the training data, CubiCasa5K, is. Use them "
        f"for non-commercial research, credit CubiCasa5K and this work, and share adaptations "
        f"under the same licence. {notice(config)} See `LICENSE` for the notices.")

    year = test["tested_at"][:4]
    citation = (
        f"# Citation\n\n"
        f"```\n@misc{{{AUTHOR[0].lower()}{year}planformerrooms,\n"
        f"  author    = {{{AUTHOR[0]}, {AUTHOR[1]}}},\n"
        f"  title     = {{{TITLE}: Room Polygons, Types and Openings from Floor-Plan Rasters}},\n"
        f"  year      = {{{year}}},\n"
        f"  publisher = {{Hugging Face}},\n"
        f"  url       = {{https://huggingface.co/{config['hub_repo']}}}\n}}\n```\n\n"
        f"Please also cite CubiCasa5K ({REFERENCES['cubicasa5k']}) and, for the protocol and "
        f"the baseline, {REFERENCES['raster2seq']}.")

    return "\n\n".join([
        f"---\n{yaml_text}---", header, intro, "# Key Features\n\n" + features,
        "# How the room stage works\n\n" + method, "# Usage\n\n" + usage,
        "## Files\n\n" + files, uses, data, evaluation, seeds_text, secondary, training,
        "## Environmental cost\n\n" + cost_text, limitations, licence, citation,
    ]) + "\n"


def licence_file(run, config):
    """LICENSE: the CC BY-NC-SA 4.0 reference, the data attribution and third-party notices."""
    return (
        f"{TITLE}: weights, configuration and code in this repository\n"
        f"Copyright (c) {run['test']['tested_at'][:4]} {AUTHOR[1]} {AUTHOR[0]}\n\n"
        f"Licensed under the {LICENCE_NAME}.\n"
        f"Full licence text: {LICENCE_URL}\n\n"
        f"You may share and adapt this material for non-commercial purposes only, with "
        f"attribution, and must distribute adaptations under the same licence. The weights are "
        f"trained on CubiCasa5K ({REFERENCES['cubicasa5k']}), which is licensed CC BY-NC-SA "
        f"4.0.\n\n"
        f"Third-party notices\n\n"
        f"- {notice(config)}\n"
        f"- Evaluation: the test metrics come from the official Raster2Seq evaluation code "
        f"({R2S_CODE_URL}, commit {R2S_COMMIT}); no Raster2Seq code or weights are included.\n"
        f"- planformer_rooms.py: model and decode code of the PlanFormer room stage, under the "
        f"licence above; it runs with torch and torchvision (BSD-3-Clause), numpy and scipy "
        f"(BSD-3-Clause), opencv-python (Apache-2.0), safetensors (Apache-2.0) and, for DINOv3 "
        f"encoders, transformers (Apache-2.0), none of which is included.\n")


def citation_file(run, config):
    """CITATION.cff of the release."""
    record = {
        "cff-version": "1.2.0",
        "message": "If you use these weights, please cite them as below.",
        "type": "software",
        "title": TITLE,
        "abstract": "Dense room stage of PlanFormer: room polygons with types, windows and doors "
                    "from floor-plan rasters, trained on CubiCasa5K.",
        "authors": [{"family-names": AUTHOR[0], "given-names": AUTHOR[1]}],
        "version": config["version"],
        "date-released": utc_now()[:10],
        "license": LICENCE_SPDX,
        "url": f"https://huggingface.co/{config['hub_repo']}",
        "repository-code": CODE_URL,
        "keywords": ["floor plans", "room segmentation", "vectorization", "CubiCasa5K"],
    }
    return yaml.safe_dump(record, sort_keys=False, allow_unicode=True)


def requirements_file(config):
    """requirements.txt: the package versions the equivalence check ran with, as minimums."""
    modules = REQUIREMENTS | {"huggingface_hub": importlib.import_module("huggingface_hub")}
    if config["dinov3_hub"]:
        modules["transformers"] = importlib.import_module("transformers")
    return "".join(f"{name}>={module.__version__.split('+')[0]}\n"
                   for name, module in modules.items())


def eval_record(run, compare, overlap):
    """eval/metrics.json: test.json, the comparison and the overlap counts, without local paths."""
    comparison = {k: v for k, v in compare.items() if k not in ("run_dirs", "raster2seq_eval")}
    if comparison.get("ensemble"):  # Its folder is a local path too
        comparison["ensemble"] = {k: v for k, v in comparison["ensemble"].items() if k != "folder"}
    return {
        "test": run["test"],
        "comparison": comparison,
        "overlap": {"images": overlap["images"], "seen_in_train_or_val": len(overlap["seen"]),
                    "unseen": overlap["unseen"], "test_pairs": len(overlap["test_pairs"]),
                    "leak_f1": overlap["leak_f1"]},
    }


def standalone(path):
    """A planformer_rooms.py file as a module of its own (no sys.modules entry, no __pycache__)."""
    module = types.ModuleType("planformer_rooms_release")
    module.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
    return module


def polygons(predictions):
    """Rooms and openings of predictions as comparable (polygon, category) lists."""
    return [{key: [(item["polygon"], item["category"]) for item in p[key]]
             for key in ("rooms", "openings")} for p in predictions]


def equivalence(folder, state, config, images):
    """Refuse unless the exported folder and trajanos give identical maps and polygons."""
    # trajanos: RoomNet of the current settings (checked against the run's), registered weights
    model = rooms.RoomNet(config["backbone"], pretrained=False).to(
        rooms.DEVICE, memory_format=torch.channels_last)
    model.load_state_dict(state)
    maps = rooms.predict(model, images, config["tta"])
    expected = polygons(rooms.decode_all(maps, config["decode"]))

    # Release: planformer_rooms.py, config.json and model.safetensors of the exported folder
    module = standalone(folder / "planformer_rooms.py")
    release = module.load(folder, rooms.DEVICE)
    release_maps = module.predict_maps(release, images)
    found = polygons([module.decode(m, release.config) for m in release_maps])

    maps_differ = [i for i in range(len(images)) if not np.array_equal(maps[i], release_maps[i])]
    polygons_differ = [i for i, (a, b) in enumerate(zip(expected, found, strict=True)) if a != b]
    if maps_differ or polygons_differ:
        raise InvalidInput(f"the standalone release differs from trajanos on val images: maps "
                           f"{maps_differ}, polygons {polygons_differ}; kept {folder} for review")
    return sum(len(p["rooms"]) + len(p["openings"]) for p in found)


def header_grid(run_dir, path, size):
    """The card's header grid from the run's test predictions (made at its single test pass)."""
    from research.figures import rooms as figures
    from research.figures import style

    predictions = Path(run_dir) / "predictions_test.json"
    if not predictions.is_file():
        raise InvalidInput(f"{predictions} is missing: the card's grid shows the test predictions")
    images, records = load_split(ROOM_DATASET_DIR, "test", size)
    picks = sorted(np.random.default_rng(GRID_SEED).choice(len(records), GRID_IMAGES,
                                                           replace=False))
    style.apply()
    figures.plot_card(images, records, json.loads(predictions.read_text()), picks, path)


def export(run_dir, seed_dirs=(), out_dir=OUT_DIR, repo=None):
    """Hub folder of a finished, tested run: weights, config, code, card, licence, citation."""
    if not repo or repo.count("/") != 1:
        raise InvalidInput(f"repo {repo!r}: give the Hub repository <owner>/<name> to publish to")
    # The frozen comparison and the overlap facts come first: no card without them
    for path, made_by in ((COMPARE, "study_a_rooms.py"), (OVERLAP, "cubicasa_overlap.py")):
        if not path.is_file():
            raise InvalidInput(f"{path} is missing ({made_by}): a model card without the frozen "
                               f"Study A comparison is not released")
    compare, overlap = json.loads(COMPARE.read_text()), json.loads(OVERLAP.read_text())

    # Run and seeds: tested, part of the comparison, all seeds or none
    run = read_run(run_dir)
    seeds = [read_run(d) for d in seed_dirs]
    if run["name"] not in compare["runs"] or run["test"]["experiment"] != compare["experiment"]:
        raise InvalidInput(f"{run['name']} is not a run of the comparison {compare['runs']}")
    if seeds and sorted(seed["name"] for seed in seeds) != sorted(compare["runs"]):
        raise InvalidInput(f"--all-seeds needs exactly the compared runs {compare['runs']}")
    for part in [run, *seeds]:
        point = compare["seeds"][part["name"]]["metrics"]
        if any(abs(point[k]["planformer"] - part["test"]["metrics"][k]) > MATCH for k in OFFICIAL):
            raise InvalidInput(f"rooms_compare.json differs from {part['name']}/test.json; run "
                               f"study_a_rooms.py again")

    # Weights: the registered bytes, as finished and tested
    result = run["result"]
    data = (MODEL_DIR / result["weights"]).read_bytes()
    if hash_bytes(data) != result["sha256"]:
        raise InvalidInput(f"{MODEL_DIR / result['weights']} does not match the sha256 of "
                           f"result.json ({result['sha256']}); refusing to export")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)

    # The trajanos side of the equivalence check rebuilds RoomNet from the current settings
    current, settings = engine.config_snapshot(), run["settings"]["settings"]
    own, shared, _ = backbone_settings(settings["ROOM_BACKBONE"])
    differ = [k for k in SETTINGS + own + shared if settings[k] != current[k]]
    if differ:
        raise InvalidInput(f"{differ} of the run differ from the current settings: export with "
                           f"TRAJANOS_EXPERIMENT={run['settings']['experiment']}")
    config = release_config(run) | {"hub_repo": repo}
    check_imports(STANDALONE)
    folder = Path(out_dir) / result["version"]
    if folder.exists():
        raise InvalidInput(f"{folder} exists; move it away to export again")

    # Folder: built next to its final place, renamed only after the equivalence check
    partial = folder.with_name(folder.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    (partial / "eval").mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in state.items()}, partial / "model.safetensors",
              metadata={"format": "pt", "version": result["version"],
                        "registered_sha256": result["sha256"]})
    config["sha256"] = hash_bytes(partial / "model.safetensors")
    (partial / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(STANDALONE, partial / "planformer_rooms.py")
    (partial / "README.md").write_text(model_card(run, seeds, compare, overlap, config))
    (partial / "LICENSE").write_text(licence_file(run, config))
    (partial / "CITATION.cff").write_text(citation_file(run, config))
    (partial / "requirements.txt").write_text(requirements_file(config))
    (partial / "eval" / "metrics.json").write_text(
        json.dumps(eval_record(run, compare, overlap), indent=2, sort_keys=True) + "\n")
    header_grid(run_dir, partial / GRID, settings["ROOM_INPUT"])

    # Checks: no local paths in the text files, identical output of both implementations
    local = [str(p.resolve()) for p in (Path.home(), DATA_DIR, MODEL_DIR, Path(run_dir))]
    leaks = [f.name for f in partial.rglob("*") if f.suffix not in BINARY and f.is_file()
             and any(path in f.read_text() for path in local)]
    if leaks:
        raise InvalidInput(f"{leaks} hold local paths; kept {partial} for review")
    images = np.asarray(load_split(ROOM_DATASET_DIR, "val", settings["ROOM_INPUT"])[0][
        :EQUIVALENCE_IMAGES])
    objects = equivalence(partial, state, config, images)
    partial.rename(folder)
    print(f"{result['version']}: identical maps and polygons on {len(images)} val images "
          f"({objects} rooms and openings) -> {folder}")
    return folder


def main():
    """Export one tested run; with --all-seeds the card lists every seed's intervals and hours."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run folder with result.json, decode.json, "
                        "test.json and settings.json (the weights to release)")
    parser.add_argument("--all-seeds", type=Path, nargs="+", default=(),
                        help="Run folders of every seed of the finalist")
    parser.add_argument("--repo", required=True, help="Hub repository <owner>/<name> (yours)")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    folder = export(args.run, args.all_seeds, args.out, args.repo)
    print(f"Review {folder}, then publish it yourself (research/release/huggingface/README.md)")


if __name__ == "__main__":
    main()
