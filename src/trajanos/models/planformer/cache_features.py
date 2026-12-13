"""Cache frozen-backbone features of CACHE_SHEETS sheets per split in FEATURE_DIR (memmaps)."""

import functools
import hashlib
import shutil
import time

import numpy as np
import orjson
import torch
from torch.utils.data import DataLoader

from trajanos.core.errors import InvalidInput
from trajanos.models import shards
from trajanos.models.config import DEVICE, SEED
from trajanos.models.planformer import data
from trajanos.models.planformer.backbone import Backbone
from trajanos.models.planformer.config import (
    BACKBONE,
    CACHE_CROPS,
    CACHE_MAX_GB,
    CACHE_SHEETS,
    CACHE_SPLITS,
    DATASET_DIR,
    EMBED_DIM,
    FEATURE_CACHE,
    FEATURE_DIR,
    IMAGE_SIZE,
    NUM_WORKERS,
    PATCH,
    RUN_DIR,
    STAGES,
)
from trajanos.models.planformer.engine import amp_settings, write_json

CACHE_BATCH = 16  # Views per backbone forward
PROGRESS_EVERY = 50  # Batches between progress records (a closed session resumes from there)


def weights_hash(backbone):
    """sha256 of the backbone weights (state-dict tensors in name order), part of the cache meta."""
    digest = hashlib.sha256()
    for name, tensor in sorted(backbone.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return f"sha256:{digest.hexdigest()}"


def cache_meta(split, manifest, sheets, weights, layers):
    """Identity of a split cache: backbone, weights hash, layers, view size, dataset, subset."""
    return {"backbone": BACKBONE, "weights": weights, "layers": list(layers),
            "image_size": IMAGE_SIZE, "manifest": manifest["hash"], "split": split,
            "sheets": sheets, "crops": CACHE_CROPS, "seed": SEED}


def view_bytes(meta):
    """Bytes of the float16 feature rows of a split cache."""
    views = meta["sheets"] * (1 + meta["crops"])
    per_view = len(meta["layers"]) * EMBED_DIM[meta["backbone"]] * (IMAGE_SIZE // PATCH) ** 2
    return views * per_view * 2


def check_space(metas):
    """Raise InvalidInput if the caches exceed CACHE_MAX_GB or 80 % of the free local disk."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    total = sum(view_bytes(meta) for meta in metas.values()) / 1e9
    reused = sum((FEATURE_DIR / f"{split}.npy").stat().st_blocks * 512 for split in metas
                 if (FEATURE_DIR / f"{split}.npy").is_file()) / 1e9  # Rewritten in place
    free = shutil.disk_usage(FEATURE_DIR).free / 1e9
    if total > CACHE_MAX_GB or total - reused > 0.8 * free:
        raise InvalidInput(f"feature cache needs {total:.1f} GB ({reused:.1f} GB present), limit "
                           f"{CACHE_MAX_GB} GB, free {free:.1f} GB in {FEATURE_DIR}")


def cache_sheets(n, sheets):
    """SheetIndex rows of the cached subset: the first of a fixed permutation, in shard order."""
    return np.sort(np.random.default_rng([SEED, 7]).permutation(n)[:sheets])


def render_sheets(sheets, index, crops):
    """Collate run in the workers: views [B * (1 + crops), S, S] uint8 and rows [.., 6] float64."""
    # Row: SheetIndex row, view box in sheet px, quarter turn; fixed views from [SEED, sheet]
    views, rows = [], []
    for i in sheets:
        image = data.read_sheet(index, i, ("image",))["image"]
        boxes, rot, scale = data.view_boxes(image, np.random.default_rng([SEED, i]), crops)
        for box, k, s in zip(boxes, rot, scale, strict=True):
            views.append(data.render_view(image, box, k, s))
            rows.append([i, *box, k])
    return torch.from_numpy(np.stack(views)), np.array(rows, np.float64)


def cache_split(split, index, meta, backbone):
    """Build or resume the cache of one split in FEATURE_DIR; returns the views computed now."""
    paths = {name: FEATURE_DIR / f"{split}{name}" for name in
             (".npy", "-views.npy", "-progress.json", "-meta.json")}
    if paths["-meta.json"].is_file() and orjson.loads(paths["-meta.json"].read_bytes()) == meta:
        return 0  # Complete and of the same backbone, weights and data

    # Resume from the progress record of the same meta, else start over
    progress = paths["-progress.json"]
    record = orjson.loads(progress.read_bytes()) if progress.is_file() else {}
    done = record["done"] if record.get("meta") == meta else 0
    paths["-meta.json"].unlink(missing_ok=True)
    per_sheet = 1 + meta["crops"]
    side = IMAGE_SIZE // PATCH
    shape = (meta["sheets"] * per_sheet, len(meta["layers"]), EMBED_DIM[meta["backbone"]], side,
             side)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    if done:
        feat = np.lib.format.open_memmap(paths[".npy"], mode="r+")
        rows = np.lib.format.open_memmap(paths["-views.npy"], mode="r+")
    else:
        feat = np.lib.format.open_memmap(paths[".npy"], "w+", np.float16, shape)
        rows = np.lib.format.open_memmap(paths["-views.npy"], "w+", np.float64, (shape[0], 6))
        write_json(progress, {"done": 0, "meta": meta})

    # Workers decode and render while the GPU runs; features leave it as float16 in one copy
    sheets = cache_sheets(len(index.keys), meta["sheets"])[done // per_sheet :]
    loader = DataLoader(
        sheets,
        batch_size=max(1, CACHE_BATCH // per_sheet),
        num_workers=NUM_WORKERS,
        collate_fn=functools.partial(render_sheets, index=index, crops=meta["crops"]),
        pin_memory=DEVICE.type == "cuda",
        worker_init_fn=data.init_worker,
    )
    enabled, dtype, _ = amp_settings()
    start, computed = time.perf_counter(), 0
    with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=dtype, enabled=enabled):
        for b, (views, view_rows) in enumerate(loader):
            x = views.to(DEVICE, non_blocking=True)[:, None].float().div_(255)
            maps, _ = backbone(x.contiguous(memory_format=torch.channels_last))
            f = torch.stack(maps, dim=1).half().cpu().numpy()  # [B, layers, C, S / 16, S / 16]
            feat[done : done + len(f)] = f
            rows[done : done + len(f)] = view_rows
            done, computed = done + len(f), computed + len(f)
            if (b + 1) % PROGRESS_EVERY == 0:  # Rows before the record: a crash never skips one
                feat.flush()
                rows.flush()
                write_json(progress, {"done": done, "meta": meta})

    feat.flush()
    rows.flush()
    write_json(progress, {"done": done, "meta": meta})
    write_json(paths["-meta.json"], meta)  # Written last: the cache is complete
    seconds = time.perf_counter() - start
    print(f"Cache {split}: {shape[0]} views, {feat.nbytes / 1e9:.1f} GB, {seconds / 60:.1f} min, "
          f"{computed / max(seconds, 1e-9):.1f} views/s")
    return computed


if __name__ == "__main__":
    if (RUN_DIR / "result.json").is_file():
        print(f"Training finished in {RUN_DIR}; no feature cache needed")
        raise SystemExit(0)

    # Nothing to cache without a backbone, or when the frozen backbone runs live (FEATURE_CACHE)
    if BACKBONE == "none" or not FEATURE_CACHE:
        print(f"No feature cache for BACKBONE {BACKBONE} with FEATURE_CACHE {FEATURE_CACHE}")
        raise SystemExit(0)

    # Model (the frozen backbone of the dense stage)
    backbone = Backbone().to(DEVICE, memory_format=torch.channels_last).eval()
    weights = weights_hash(backbone)

    # Data (fixed sheet subset per split; its identity is in the meta)
    manifest = shards.read_manifest(DATASET_DIR)
    indexes = {split: data.index_split(DATASET_DIR, split) for split in CACHE_SPLITS
               if split != "train" or STAGES["dense"]["data"] == "cached"}
    metas = {split: cache_meta(split, manifest, min(CACHE_SHEETS[split], len(index.keys)),
                               weights, backbone.taps) for split, index in indexes.items()}

    # Check (refuse to start rather than fill the disk)
    check_space(metas)

    # Cache (a closed session continues from the progress record of each split)
    for split in indexes:
        cache_split(split, indexes[split], metas[split], backbone)
