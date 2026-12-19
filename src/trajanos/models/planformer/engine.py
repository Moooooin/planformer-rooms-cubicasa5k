"""Training epoch, evaluation, shared decode and atomic checkpoints for train, infer and tests."""

import math
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import orjson
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.optim.swa_utils import AveragedModel

from trajanos.core.errors import InvalidInput, NumericalFailure
from trajanos.core.hashing import hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models.config import DEVICE, SEED
from trajanos.models.planformer import config
from trajanos.models.planformer.backbone import set_trainable
from trajanos.models.planformer.config import (
    AMP,
    AUGMENT,
    BACKBONE_LR_SCALE,
    CHECKPOINT_DIR,
    CHECKPOINT_MINUTES,
    CLIP_NORM,
    CORNER_MIN,
    DEC_LAYERS,
    DRIVE_DIR,
    EMA_DECAY,
    EMA_WARMUP,
    LAYER_DECAY,
    LR,
    MASK_THRESHOLD,
    MAX_NONFINITE,
    MAX_PEAKS,
    MIRROR_DIR,
    NMS_KERNEL,
    PEAK_MIN,
    PEAK_STRIDE,
    PEAK_TOL,
    PRINT_STEPS,
    ROOM_GRID,
    ROOM_IOU,
    SCORE_MIN,
    SELECT,
    STAGES,
    VAL_MASK_THRESHOLDS,
    VAL_PEAK_THRESHOLDS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from trajanos.models.planformer.data import gpu_augment
from trajanos.models.planformer.losses import total_loss
from trajanos.models.planformer.matching import match_all
from trajanos.models.shards import TARGET_STRIDE

# Training state of a stage (plain values, saved in every checkpoint): stage, epoch (finished
# epochs), step (optimiser steps = scheduler steps), item (rows of data.stage_items done),
# epoch_items (rows per epoch), best (best selection metric or None), skipped (non-finite steps),
# bad_run (consecutive non-finite steps), manifest (dataset hash), cache (feature-cache meta hash
# or None); objects such as state["teacher"] (distillation) are never saved
STATE_KEYS = ("stage", "epoch", "step", "item", "epoch_items", "best", "skipped", "bad_run",
              "manifest", "cache")
# Query groups the matching pairs for each loss term, and the output field of each group
MATCH_GROUPS = {"vector": ("poly", "line"), "annotation": ("anno",), "topology": ("line",),
                "association": ("line", "anno"), "nll": ("poly", "line"), "metric": ("line",)}
GROUP_OUTPUT = {"poly": "poly_xy", "line": "line_seg", "anno": "anno_box"}
NO_DECAY = ("embed", "query", "token")  # Parameter names without weight decay (besides 1-D)

_MIRROR = {"thread": None, "pending": {}, "lock": threading.Lock(), "error": None}
# pending {file name: (open file of that version, sidecar)}, newest version per name


def new_state(stage, epoch_items, manifest=None, cache=None):
    """Training state at the start of a stage (STATE_KEYS)."""
    return {"stage": stage, "epoch": 0, "step": 0, "item": 0, "epoch_items": epoch_items,
            "best": None, "skipped": 0, "bad_run": 0, "manifest": manifest, "cache": cache}


def amp_settings():
    """(enabled, dtype, scaler) of the autocast: bf16 if supported, fp16 + GradScaler on a T4."""
    # Autocast covers the vision model only; losses, matching and the solver run in float32 /
    # float64 (plan 4: bf16 for vision, never for proofs); CPU and MPS stay exact float32
    if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return AMP, torch.bfloat16, torch.amp.GradScaler("cuda", enabled=False)
    if DEVICE.type == "cuda":
        return AMP, torch.float16, torch.amp.GradScaler("cuda", enabled=AMP)
    return False, torch.float32, torch.amp.GradScaler("cpu", enabled=False)


def to_device(batch):
    """Batch with every tensor on DEVICE (non_blocking) and the views as float [N, 1, S, S]."""
    # float64 fields stay on the CPU under MPS (no float64 there; the metric solve runs on the CPU)
    moved = {
        field: value.to(DEVICE, non_blocking=True)
        for field, value in batch._asdict().items()
        if isinstance(value, torch.Tensor)
        and not (value.dtype == torch.float64 and DEVICE.type == "mps")
    }
    batch = batch._replace(**moved)
    image = batch.image.float().div_(255).contiguous(memory_format=torch.channels_last)
    return batch._replace(image=image)  # uint8 crossed the bus: 4x fewer bytes than float


def stage_groups(stage, outputs):
    """Query groups to match in a stage: those its loss terms need, among the heads that ran."""
    needed = {group for term in STAGES[stage]["losses"] for group in MATCH_GROUPS.get(term, ())}
    return tuple(group for group, field in GROUP_OUTPUT.items()
                 if group in needed and getattr(outputs, field) is not None)


def forward_losses(model, batch, x, stage, teacher=None):
    """(outputs, loss, parts) of one device batch: autocast forward, matching, total_loss."""
    enabled, dtype, _ = amp_settings()
    with torch.autocast(DEVICE.type, dtype=dtype, enabled=enabled):
        out = model(x, batch.view, batch.box, batch.rot, batch.sheet, batch.scale, batch.features)
    groups = stage_groups(stage, out)
    matches = match_all(out, batch, groups, range(DEC_LAYERS)) if groups else None
    loss, parts = total_loss(out, batch, matches, stage, teacher=teacher)
    return out, loss, parts


def item_seed(epoch_item):
    """Seed of the augmentation of a batch from its first (epoch, sheet) item (exact resume)."""
    return int(np.random.SeedSequence([SEED, *epoch_item[0].tolist()]).generate_state(1)[0])


def train_epoch(model, loader, optimizer, scheduler, scaler, stage, state, ema=None):
    """Train over loader items until the epoch boundary; returns the mean of every loss part."""
    # loader: an iterator over the stage's batches, kept across epochs (persistent workers); the
    # epoch ends after state["epoch_items"] rows; checkpoint every CHECKPOINT_MINUTES and at the end
    trainable = set_trainable(model, STAGES[stage]["train"])
    augment = AUGMENT and STAGES[stage]["data"] == "images"  # Cached views stay un-augmented
    generator = torch.Generator(DEVICE)
    sums, steps, skipped, saved = {}, 0, 0, time.monotonic()
    for batch in loader:
        b = to_device(batch)
        x = b.image
        if augment:
            generator.manual_seed(item_seed(batch.epoch_item))
            x = gpu_augment(x, generator)
        _, loss, parts = forward_losses(model, b, x, stage, state.get("teacher"))

        # Backpropagation: loss scaling only for float16, clipping on the unscaled gradients
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable, CLIP_NORM)
        loss_ok, norm_ok = torch.stack([loss.isfinite(), norm.isfinite().to(loss.device)]).tolist()
        finite = loss_ok and (norm_ok or scaler.is_enabled())  # The scaler skips fp16 overflow
        if finite:
            scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        # Non-finite steps are skipped and counted, never trained on; too many in a row abort
        if finite:
            state["bad_run"] = 0
            if ema is not None:
                ema.update_parameters(model)
            sums |= {k: sums.get(k, 0) + v for k, v in parts.items()}
            steps += 1
        else:
            state["skipped"] += 1
            state["bad_run"] += 1
            skipped += 1
            if state["bad_run"] >= MAX_NONFINITE:
                raise NumericalFailure(f"{MAX_NONFINITE} consecutive non-finite steps in stage "
                                       f"{stage} at step {state['step']}; last checkpoint kept")

        state["step"] += 1
        state["item"] += len(batch.keys)
        end = state["item"] % state["epoch_items"] == 0
        state["epoch"] += end
        if state["step"] % PRINT_STEPS == 0:  # One host sync per PRINT_STEPS steps
            means = {k: v.item() / max(steps, 1) for k, v in sums.items()}
            print(f"  Step {state['step']}  " + "  ".join(f"{k} {v:.4f}" for k, v in means.items())
                  + f"  skipped {skipped}")
        if end or time.monotonic() - saved >= CHECKPOINT_MINUTES * 60:
            save_checkpoint(CHECKPOINT_DIR / "last.pt", model, optimizer, scheduler, scaler, state,
                            ema)
            saved = time.monotonic()
        if end:
            break

    means = dict(zip(sums, (torch.stack(list(sums.values())) / max(steps, 1)).tolist(),
                     strict=True)) if sums else {}
    return means | {"skipped": skipped}


def mask_counts(masks, true, threshold):
    """Threshold predictions only; truth always requires at least half the cell area."""
    pred = masks > threshold
    counts = torch.stack([(pred & true).sum((2, 3)), pred.sum((2, 3)), true.sum((2, 3))])
    return dict(zip(("inter", "mask_pred", "mask_true"), counts.cpu().numpy(), strict=True))


def peak_counts(found, peaks, threshold):
    """Re-match peaks after filtering: a discarded detection cannot claim a true point."""
    tp, n_pred, n_true = (np.zeros((len(peaks), 2), np.int64) for _ in range(3))
    for v, (p_view, t_view) in enumerate(zip(found, peaks, strict=True)):
        for c in (0, 1):
            p = p_view[(p_view[:, 2] > threshold) & (p_view[:, 3] == c), :2]
            t = t_view[t_view[:, 2] == c, :2]
            cost = np.linalg.norm(p[:, None] - t[None], axis=2)  # [Np, Nt] cells
            tp[v, c] = len(matched_pairs(cost, PEAK_TOL)[0])
            n_pred[v, c] = len(p)
            n_true[v, c] = len(t)
    return {"peak_tp": tp, "peak_pred": n_pred, "peak_true": n_true}


def dense_counts(dense, peak, batch, sweep=None):
    """Per-view counts and, optionally, validation totals at alternative thresholds."""
    masks, xy, score, channel = decode_dense(dense, peak)
    true = batch.dense[:, :2] >= 128
    found = torch.cat([xy, score[..., None], channel[..., None].to(xy.dtype)], dim=2).cpu().numpy()
    peaks = batch.peaks.cpu().numpy()
    baseline = mask_counts(masks, true, MASK_THRESHOLD) | peak_counts(found, peaks, 0)
    if sweep is not None:
        for threshold in VAL_MASK_THRESHOLDS:
            counts = mask_counts(masks, true, threshold)
            add_counts(sweep.setdefault(("mask", threshold), {}), counts)
        for threshold in VAL_PEAK_THRESHOLDS:
            if threshold >= PEAK_MIN:
                counts = peak_counts(found, peaks, threshold)
                add_counts(sweep.setdefault(("peak", threshold), {}), counts)
    return baseline


def add_counts(total, counts):
    """Accumulate counts over views before forming any ratios."""
    for key, values in counts.items():
        total[key] = total.get(key, 0) + values.sum(axis=0)


def matched_pairs(cost, limit):
    """(rows, cols) of a maximum matching among pairs with cost <= limit (Hungarian)."""
    if cost.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    rows, cols = linear_sum_assignment(np.where(cost <= limit, cost, 1e9))  # Most pairs first
    ok = cost[rows, cols] <= limit
    return rows[ok], cols[ok]


def room_rings(poly_logit, poly_corner):
    """Shared room rule on the last decoder layer: kept [G, Q], vertices [G, Q, V], type, score."""
    prob = poly_logit[-1].float().softmax(dim=-1)[..., :-1]  # "none" is the last logit
    score, room_type = prob.max(dim=-1)
    vertex = torch.sigmoid(poly_corner[-1].float()) > CORNER_MIN
    keep = (score > SCORE_MIN) & (vertex.sum(dim=-1) >= 3)
    return keep, vertex, room_type, score


def polygon_masks(xy, valid, size):
    """Masks [B, size * size] of polygons xy [B, V, 2] in [0, 1] over their valid vertices."""
    # Valid vertices first (ring order kept); edge j runs to the next valid vertex, cyclic
    order = torch.argsort((~valid).int(), dim=1, stable=True)
    a = xy.float().gather(1, order[..., None].expand(-1, -1, 2))
    k = valid.sum(dim=1, keepdim=True).clamp(min=1)  # [B, 1]
    j = torch.arange(xy.shape[1], device=xy.device)
    b = a.gather(1, ((j + 1) % k)[..., None].expand(-1, -1, 2))
    edge = j < k  # [B, V]

    # Crossing number at the cell centres, one edge slot at a time ([B, size^2] memory)
    c = (torch.arange(size, device=xy.device, dtype=torch.float32) + 0.5) / size
    py, px = (g.reshape(1, -1) for g in torch.meshgrid(c, c, indexing="ij"))  # [1, M]
    inside = torch.zeros(len(xy), size * size, dtype=torch.bool, device=xy.device)
    for v in range(xy.shape[1]):
        ax, ay, bx, by = a[:, v, 0:1], a[:, v, 1:2], b[:, v, 0:1], b[:, v, 1:2]
        crosses = (ay > py) != (by > py)
        inside ^= crosses & (px < (bx - ax) * (py - ay) / (by - ay) + ax) & edge[:, v : v + 1]
    return inside


def room_counts(outputs, batch):
    """Integer counts [G] per global view: room matches at ROOM_IOU and correct types."""
    keep, vertex, room_type, _ = room_rings(outputs.poly_logit, outputs.poly_corner)
    g, q, v, _ = outputs.poly_xy[-1].shape
    pred = polygon_masks(outputs.poly_xy[-1].flatten(0, 1), vertex.flatten(0, 1), ROOM_GRID)
    true_xy = batch.room_xy.flatten(0, 1)  # Collinear padding lies on the edges: all V used
    true = polygon_masks(true_xy, torch.ones(true_xy.shape[:2], dtype=torch.bool,
                                             device=true_xy.device), ROOM_GRID)
    pred, true = pred.view(g, q, -1).float(), true.view(g, -1, ROOM_GRID**2).float()
    inter = pred @ true.transpose(1, 2)  # [G, Q, R] cells
    union = pred.sum(dim=2)[..., None] + true.sum(dim=2)[:, None] - inter
    iou = (inter / union.clamp(min=1)).cpu().numpy()

    keep, room_type = keep.cpu().numpy(), room_type.cpu().numpy()
    true_type = batch.room_type.cpu().numpy()
    counts = {name: np.zeros(g, np.int64) for name in
              ("room_tp", "room_pred", "room_true", "room_type_ok")}
    for view in range(g):
        rows, cols = np.flatnonzero(keep[view]), np.flatnonzero(true_type[view] >= 0)
        r, c = matched_pairs(1 - iou[view][np.ix_(rows, cols)], 1 - ROOM_IOU)
        counts["room_tp"][view], counts["room_pred"][view] = len(r), len(rows)
        counts["room_true"][view] = len(cols)
        counts["room_type_ok"][view] = (room_type[view][rows[r]] == true_type[view][cols[c]]).sum()
    return counts


def f1_metrics(name, tp, n_pred, n_true):
    """Precision, recall and F1 of matched counts, keyed by name (scalars or arrays)."""
    return {f"{name}_precision": tp / np.maximum(n_pred, 1),
            f"{name}_recall": tp / np.maximum(n_true, 1),
            f"{name}_f1": 2 * tp / np.maximum(n_pred + n_true, 1)}


def count_metrics(counts):
    """Task metrics of summed counts; arrays with a leading dim (bootstrap draws) give arrays."""
    metrics = {}
    if "inter" in counts:
        for c, name in enumerate(("wall", "opening")):
            hits, pred, true = (counts[key][..., c] for key in ("inter", "mask_pred", "mask_true"))
            metrics[f"{name}_iou"] = hits / np.maximum(pred + true - hits, 1)
            metrics |= f1_metrics(name, hits, pred, true)
    if "peak_tp" in counts:
        for c, name in enumerate(("junction", "endpoint")):
            metrics |= f1_metrics(name, *(counts[k][..., c] for k in
                                          ("peak_tp", "peak_pred", "peak_true")))
    if "room_tp" in counts:
        metrics |= f1_metrics("room", counts["room_tp"], counts["room_pred"], counts["room_true"])
        metrics["room_type_acc"] = counts["room_type_ok"] / np.maximum(counts["room_tp"], 1)
    return metrics


@torch.inference_mode()
def evaluate(model, loader, stage, sheets=False, *, validation_sweep=False):
    """Stage metrics, optionally with per-sheet counts or a validation-only threshold profile."""
    if sheets and validation_sweep:
        raise InvalidInput("threshold sweeps are not part of per-sheet test evaluation")
    sweep = {} if validation_sweep else None
    # Losses: mean over batches; metrics: integer counts per sheet, summed over the split, then
    # the ratios (count_metrics); "select" = mean of SELECT[stage] (dense: wall IoU, junction F1)
    model.eval()
    sums, total, per_sheet, batches = {}, {}, {}, 0
    for batch in loader:
        b = to_device(batch)
        out, _, parts = forward_losses(model, b, b.image, stage)
        sums |= {k: sums.get(k, 0) + v for k, v in parts.items()}
        batches += 1

        # Counts per view: summed over the split, and per sheet that owns the view if asked
        owners = []
        if out.dense is not None:
            owners.append((batch.view == 1, dense_counts(out.dense, out.peak, b, sweep)))
        if out.poly_xy is not None:
            owners.append((batch.view == 0, room_counts(out, b)))
        for rows, counts in owners:
            add_counts(total, counts)
            if sheets:
                for v, key in enumerate(np.array(batch.keys)[batch.sheet[rows].numpy()]):
                    sheet = per_sheet.setdefault(key, {})
                    sheet |= {k: sheet.get(k, 0) + values[v] for k, values in counts.items()}

    # One transfer of the device loss sums; ratios of the summed counts
    metrics = dict(zip(sums, (torch.stack(list(sums.values())) / max(batches, 1)).tolist(),
                       strict=True)) if sums else {}
    metrics |= {k: float(v) for k, v in count_metrics(total).items()}
    metrics["select"] = sum(metrics[name] for name in SELECT[stage]) / len(SELECT[stage])
    if sweep is not None:
        profile = []
        for (kind, threshold), row in sweep.items():
            scores = {key: float(value) for key, value in count_metrics(row).items()}
            profile.append({"kind": kind, "threshold": threshold, "metrics": scores})
        return metrics, profile
    return (metrics, per_sheet) if sheets else metrics


def make_optimizer(model, stage, total_steps):
    """AdamW over trainable parameters with layer-wise decay, and its warm-up cosine schedule."""
    set_trainable(model, STAGES[stage]["train"])
    blocks = len(model.backbone.vit.blocks) if model.backbone is not None else 0

    # Groups by (lr, decay): backbone block b at LR * BACKBONE_LR_SCALE * LAYER_DECAY^(top - b)
    # (its final norm counts as the top block); no weight decay for norms, biases, embeddings,
    # tokens and queries
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = LR * STAGES[stage]["lr"]
        if name.startswith("backbone."):
            parts = name.split(".")
            b = int(parts[parts.index("blocks") + 1]) if "blocks" in parts else blocks - 1
            lr *= BACKBONE_LR_SCALE * LAYER_DECAY ** (blocks - 1 - b)
        decay = p.ndim > 1 and not any(word in name for word in NO_DECAY)
        groups.setdefault((lr, decay), []).append(p)
    param_groups = [{"params": params, "lr": lr, "weight_decay": WEIGHT_DECAY if decay else 0.0}
                    for (lr, decay), params in groups.items()]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY,
                                  fused=DEVICE.type == "cuda")

    # Linear warm-up over WARMUP_STEPS, then cosine to 0 at total_steps
    warmup = min(WARMUP_STEPS, total_steps)

    def schedule(step):
        """LR factor of a step."""
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


@torch.no_grad()
def ema_update(ema_params, params, n_averaged):
    """In-place EMA step (as torch's get_ema_multi_avg_fn) with the EMA_WARMUP decay ramp."""
    n = int(n_averaged)  # Updates so far, saved with the EMA -> exact on resume
    decay = min(EMA_DECAY, (1 + n) / (EMA_WARMUP + n))
    if torch.is_floating_point(ema_params[0]) or torch.is_complex(ema_params[0]):
        torch._foreach_lerp_(ema_params, params, 1 - decay)
    else:
        for p_ema, p_model in zip(ema_params, params, strict=True):
            p_ema.copy_(p_ema * decay + p_model * (1 - decay))


def make_ema(model):
    """Exponential moving average of the weights (EMA_DECAY, buffers included), None if off."""
    if EMA_DECAY == 0:
        return None
    return AveragedModel(model, multi_avg_fn=ema_update, use_buffers=True)


def config_snapshot():
    """Plain-type copy of the UPPER_CASE settings of planformer/config.py (paths as text)."""
    settings = {k: v for k, v in vars(config).items() if k.isupper()}
    return orjson.loads(orjson.dumps(settings, default=str))


# Settings added to config.py after runs had started (17 Dec 2026). At its default each leaves a
# run that does not set it unchanged, so a run started before it existed still resumes and tests;
# an experiment that sets one is a new run and has the key in its own snapshot
LATER_SETTINGS = ("DINOV3_CONVNEXT_HUB", "ROOM_SCAN_P", "ROOM_SCAN", "ROOM_DEGRADE")


def changed_settings(saved, current):
    """Settings of a run's snapshot that differ now (sorted names); [] = the same run."""
    # Experiment table: only the run's own entry (other entries never reach the run); a later
    # setting missing from an older snapshot counts while the run's own entry leaves it alone
    name = current["EXPERIMENT"]
    own = current["EXPERIMENTS"].get(name, {})
    changed = []
    for key in sorted(saved.keys() | current.keys()):
        if key == "EXPERIMENTS":
            if saved.get(key, {}).get(name) != own:
                changed.append(key)
        elif key not in saved and key in LATER_SETTINGS and key not in own:
            continue
        elif saved.get(key) != current.get(key):
            changed.append(key)
    return changed


def write_json(path, record):
    """Write a JSON record atomically (temp file + os.replace)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(orjson.dumps(record, option=orjson.OPT_SORT_KEYS))
    os.replace(tmp, path)


def save_checkpoint(path, model, optimizer, scheduler, scaler, state, ema=None):
    """Write the full training state atomically to local disk, then mirror it in the background."""
    # Per-item seeds (data.load_batch, item_seed) make data order, views and augmentation part
    # of the item count, so no numpy RNG state is stored (everything loads with weights_only)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = config_snapshot()
    rng = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    ckpt = {
        "model": model.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "state": {k: state[k] for k in STATE_KEYS},
        "rng": rng,
        "config": snapshot,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    sidecar = {"stage": state["stage"], "epoch": state["epoch"], "step": state["step"],
               "sha256": hash_bytes(path), "saved_at": utc_now(),
               "config": snapshot}
    write_json(path.with_suffix(".json"), sidecar)
    mirror(path, sidecar)


def mirror(path, sidecar):
    """Queue a copy of a checkpoint to MIRROR_DIR on Drive; one thread copies, never blocking."""
    if not DRIVE_DIR.exists():
        if DRIVE_DIR.is_symlink():
            raise InvalidInput("checkpoint Drive mount is unavailable; reconnect before resuming")
        return
    with _MIRROR["lock"]:
        check_mirror()
        old = _MIRROR["pending"].pop(path.name, None)
        if old is not None:
            old[0].close()
        _MIRROR["pending"][path.name] = (open(path, "rb"), sidecar)  # Holds this version's file
        thread = _MIRROR["thread"]
        if thread is None or not thread.is_alive():  # A failed copy left a dead thread behind
            _MIRROR["thread"] = threading.Thread(target=run_mirror, name="checkpoint-mirror")
            _MIRROR["thread"].start()


def run_mirror():
    """Copy queued checkpoints and their sidecars to MIRROR_DIR (temp name + os.replace)."""
    try:
        MIRROR_DIR.mkdir(parents=True, exist_ok=True)
        while True:
            with _MIRROR["lock"]:
                if not _MIRROR["pending"]:
                    _MIRROR["thread"] = None
                    return
                name, (src, sidecar) = _MIRROR["pending"].popitem()
            dst = MIRROR_DIR / name
            tmp = dst.with_name(name + ".tmp")
            with src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 16 << 20)
            if hash_bytes(tmp) != sidecar["sha256"]:
                raise InvalidInput(f"checkpoint copy failed verification: {name}")
            os.replace(tmp, dst)
            write_json(dst.with_suffix(".json"), sidecar)
    except Exception as error:
        with _MIRROR["lock"]:
            _MIRROR["error"] = error
            for source, _ in _MIRROR["pending"].values():
                source.close()
            _MIRROR["pending"].clear()
            _MIRROR["thread"] = None


def check_mirror():
    """Propagate a background failure to the trainer; caller holds the mirror lock."""
    if _MIRROR["error"] is not None:
        raise InvalidInput("checkpoint mirror failed; check Drive and resume from the local "
                           "checkpoint in a new training process") from _MIRROR["error"]


def wait_mirror():
    """Block until the Drive copies have finished (before a session may close)."""
    while True:
        with _MIRROR["lock"]:
            check_mirror()
            thread = _MIRROR["thread"]
            if thread is None:
                return
        thread.join()


def latest_checkpoint(name="last"):
    """Path of the newest checkpoint name (local or mirror), copied to local disk, or None."""
    # Newest by (stage order, step); valid = the sidecar's sha256 matches; local wins a tie
    found = []
    present = False
    for rank, folder in enumerate((MIRROR_DIR, CHECKPOINT_DIR)):
        sidecar = folder / f"{name}.json"
        present |= sidecar.is_file() or (folder / f"{name}.pt").is_file()
        if sidecar.is_file() and (folder / f"{name}.pt").is_file():
            try:
                meta = orjson.loads(sidecar.read_bytes())
            except orjson.JSONDecodeError:
                continue
            if (not isinstance(meta, dict) or meta.get("stage") not in tuple(STAGES)
                    or not isinstance(meta.get("step"), int)
                    or not isinstance(meta.get("config"), dict)
                    or not isinstance(meta.get("sha256"), str)):
                continue
            found.append(((list(STAGES).index(meta["stage"]), meta["step"], rank), folder, meta))

    path = CHECKPOINT_DIR / f"{name}.pt"
    for _, folder, meta in sorted(found, key=lambda f: f[0], reverse=True):
        if folder == CHECKPOINT_DIR:
            if hash_bytes(path) != meta["sha256"]:
                print(f"Checkpoint {path} does not match its sidecar, skipped")
                continue
        else:  # Mirror newer: copied and checked before it replaces the local checkpoint
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            shutil.copyfile(folder / f"{name}.pt", tmp)
            if hash_bytes(tmp) != meta["sha256"]:
                print(f"Mirror checkpoint {folder / name}.pt does not match its sidecar, skipped")
                tmp.unlink()
                continue

        # Resume with other settings is refused, not guessed: one run is one configuration
        # (a stray process of another configuration may have written into this folder)
        changed = changed_settings(meta["config"], config_snapshot())
        if changed:
            raise InvalidInput(f"checkpoint {path} was trained with other settings {changed[:8]}; "
                               f"move it away to start fresh")
        if folder != CHECKPOINT_DIR:
            os.replace(tmp, path)
            write_json(path.with_suffix(".json"), meta)
        return path
    if present:
        raise InvalidInput(f"no verified {name} checkpoint; restore a valid copy before resuming")
    return None


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, ema=None):
    """Restore the training state in place; returns the state dict (stage, epoch, step, ...)."""
    # The caller slices data.stage_items at state["item"] so the epoch continues exactly
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    for part, target in (("ema", ema), ("optimizer", optimizer), ("scheduler", scheduler),
                         ("scaler", scaler)):
        if target is not None:
            target.load_state_dict(ckpt[part])  # Optimizer states move to the parameter device
    torch.set_rng_state(ckpt["rng"]["torch"])
    if "cuda" in ckpt["rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
    return ckpt["state"]


def decode_dense(dense, peak, k=None):
    """Masks [N, 2, h, w] and peaks per view (xy in target cells [N, k, 2], score, channel)."""
    masks = torch.sigmoid(dense.float())
    hm = torch.sigmoid(peak[:, :2].float())  # [N, 2, H, W] heatmaps on the PEAK_STRIDE grid

    # Peaks: local maxima of the max-pool window above PEAK_MIN, top k per view (padding score 0)
    keep = (hm == F.max_pool2d(hm, NMS_KERNEL, 1, NMS_KERNEL // 2)) & (hm > PEAK_MIN)
    scores = torch.where(keep, hm, 0).flatten(1)  # [N, 2 H W]
    score, index = scores.topk(min(k or MAX_PEAKS, scores.shape[1]), dim=1)  # [N, k]

    # Cell of each peak + its sub-cell offset (channel c: dx at 2 + 2c, dy at 3 + 2c)
    h, w = hm.shape[-2:]
    channel, cell = index // (h * w), index % (h * w)
    row, col = cell // w, cell % w
    n = torch.arange(len(peak), device=peak.device)[:, None, None]  # [N, 1, 1]
    c = 2 + 2 * channel[..., None] + torch.arange(2, device=peak.device)  # [N, k, 2]
    offset = torch.sigmoid(peak[n, c, row[..., None], col[..., None]].float())  # [N, k, 2]
    xy = torch.stack([col, row], dim=-1) + offset  # Cell (x, y) covers [x, x + 1) x [y, y + 1)
    return masks, xy * (PEAK_STRIDE / TARGET_STRIDE), score, channel


def decode(outputs, batch):
    """Candidate tensors per view in sheet px: dense masks and peaks, rooms, lines, annotations."""
    # TODO PF-25 (M2): Shared decode of vector, annotation and relation outputs
    # How: last decoder layer only; class prob = softmax, score = max over real classes
    # How: rooms: room_rings (the rule evaluate uses), rings of the kept vertices
    # How: lines: score > SCORE_MIN -> wall faces and openings (type door / window)
    # How: annotations: dimensions -> seg from the box axis, ext from the ext offsets; texts and
    # How: symbols -> boxes; dim_text = argmax_t sigmoid(labels logit) if > EDGE_MIN else -1
    # How: relations: sigmoid(rel_logit) > EDGE_MIN between kept queries -> (type, src, dst, score)
    # How: all coordinates: view [0, 1] -> view px -> sheet px by the inverse data.view_transform
    # How: returns per view a dict of device tensors; to_graph moves them to the host once
    # How: evaluate gains line F1 (endpoint distance <= 5 px), dimension, text and symbol F1 (box
    # How: centre <= 5 px and class) and relation F1 per type from these candidates, counted
    # How: like the room F1 (matched_pairs) so SELECT of the vector and later stages resolves
    # Fast: one masked selection per field, no per-query Python
    # Test: TU-PF-41
    raise NotImplementedError


def to_graph(parts, sheet, source):
    """CandidateGraph from decoded (and stitched) candidate tensors of one sheet."""
    # How: one .cpu().numpy() per field; candidates.make_graph(sheet, source, **arrays)
    # How: geometric edges added here: "connects" (junction within JUNCTION_WALL_PX of a wall-face
    # How: end, scipy.spatial.cKDTree) and "bounds" (room edge within BOUNDS_PX of a parallel wall
    # How: face, overlap > 50 %); learned edges from decode; "contradicts" is left to relations
    # How: evidence: per node type one region ref f"{document}#{sheet}@{x0:.0f},{y0:.0f},{x1:.0f},
    # How: {y1:.0f}" (sheet px bbox); modules/capture swaps them for evidence ids
    # How: ocr_text / ocr_logp / ocr_value_* empty ([Nt, 0]) unless infer filled them
    # Fast: one KD-tree query per geometric edge type
    # Test: TU-PF-41
    raise NotImplementedError


def door_parts(dense, opening_seg):
    """Hinge end and swing side per door candidate from the opening head's maps."""
    # TODO PF-39 (M2): Door hinge and swing head (openings as parts, ADR-019)
    # How: two extra dense channels: hinge heatmap (at the hinge jamb) and swing side (signed
    # How:   map of the leaf's quarter disc), targets from the generator truth (GEN-30)
    # How: per door segment: hinge = the end with the higher heatmap peak; opening_swing = sign of
    # How:   the mean swing map on the left minus the right half-disc; low margin -> 0 (unknown)
    # How: windows keep 0; widths never come from here but from opening_sizes (PI-19)
    # Fast: two map samples per door, vectorised over doors
    # Test: TU-PF-83
    raise NotImplementedError
