"""Study A speed: PlanFormer and Raster2Seq end to end on one GPU, at batch 1 and batched."""

import argparse
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import torch

from research.baselines import raster2seq
from research.experiments.planformer_rooms import split_data
from research.experiments.planformer_rooms_ensemble import members
from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput
from trajanos.core.telemetry import utc_now
from trajanos.models.config import DEVICE
from trajanos.models.planformer import engine, rooms
from trajanos.models.planformer.config import (
    ROOM_BATCH,
    ROOM_FRAME,
    ROOM_INPUT,
    ROOM_TTA,
    ROOM_WORKERS,
)

# Both methods start from the same uint8 test image in memory (images_256.npy: the official
# Raster2Seq test-mode input) and end with the polygons the scorer reads; disk reads and scoring
# are outside the timed span. Batch 1: one image at a time, decode in this process; batched:
# each method's pipeline at ROOM_BATCH (PlanFormer decodes in ROOM_WORKERS processes)
WARMUP = 10  # Untimed images before each timed pass (kernels, cuDNN autotuning, allocator)
OUT = DATA_DIR / "runs" / "study_a" / "speed.json"
R2S_PREDICTIONS = raster2seq.RUN_DIR / "eval_test_all_cuda" / "predictions.json"  # Its scored
# test predictions in test order (the same official model on a GPU): output lengths


def sync():
    """Wait for the GPU, so a timed span ends with its work."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def reset_peak():
    """Start a new peak of allocated GPU memory."""
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak():
    """Peak allocated GPU memory in bytes since reset_peak (None off CUDA)."""
    return torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else None


def summary(seconds):
    """Mean, median and 95th percentile of per-image seconds, in ms."""
    ms = 1000 * np.asarray(seconds)
    return {"mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95))}


def batch1(model, images, settings, tta):
    """Per image at batch 1: seconds end to end and of the network alone (decode = the rest)."""
    for image in images[:WARMUP]:
        rooms.decode(rooms.predict(model, image[None], tta)[0], settings)
    reset_peak()
    total, network = [], []
    for i in range(len(images)):
        sync()
        tick = time.perf_counter()
        maps = rooms.predict(model, images[i : i + 1], tta)  # uint8 maps on the host -> synced
        mid = time.perf_counter()
        rooms.decode(maps[0], settings)
        total.append(time.perf_counter() - tick)
        network.append(mid - tick)
    return {**summary(total), "network": summary(network), "peak_bytes": peak()}


def batched(model, images, settings, pool):
    """Test pipeline over all images: predict at ROOM_BATCH (ROOM_TTA views), decode in the pool."""
    rooms.decode_all(rooms.predict(model, images[:ROOM_BATCH], ROOM_TTA), settings, pool)
    reset_peak()
    sync()
    tick = time.perf_counter()
    maps = rooms.predict(model, images, ROOM_TTA)
    mid = time.perf_counter()
    rooms.decode_all(maps, settings, pool)
    seconds = time.perf_counter() - tick
    return {"images_per_s": len(images) / seconds, "seconds": seconds, "predict_s": mid - tick,
            "decode_s": seconds - (mid - tick), "batch": ROOM_BATCH, "workers": ROOM_WORKERS,
            "peak_bytes": peak()}


def raw_file(out):
    """Raster2Seq's raw per-image times next to the speed file (measure_speed output)."""
    return out.with_name(f"{out.stem}_raster2seq.json")


def output_length(prediction):
    """Corners plus polygons (rooms, doors and windows) of one Raster2Seq test prediction."""
    shapes = prediction["rooms"] + prediction["openings"]
    return sum(len(shape["polygon"]) + 1 for shape in shapes)


def r2s_lengths(raw, predictions):
    """Raster2Seq's output length and batch-1 ms per test image (None unless both align)."""
    if raw is None or predictions is None or len(predictions) != len(raw["batch1_s"]):
        return None
    return np.array([output_length(p) for p in predictions]), 1000 * np.asarray(raw["batch1_s"])


def length_fit(raw, predictions):
    """Linear fit of Raster2Seq's batch-1 ms on its output length (None unless both align)."""
    pairs = r2s_lengths(raw, predictions)
    if pairs is None:
        return None
    lengths, ms = pairs
    slope, intercept = np.polyfit(lengths, ms, 1)
    return {"r": float(np.corrcoef(lengths, ms)[0, 1]), "ms_per_item": float(slope),
            "intercept_ms": float(intercept), "protocol": int(lengths[0]),
            "median": float(np.median(lengths)),
            "share_shorter": float((lengths < lengths[0]).mean())}  # The protocol times image 0


def hardware():
    """GPU, driver and CPU of this session."""
    gpu, driver = DEVICE.type, None
    if DEVICE.type == "cuda":
        query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        out = subprocess.run(query, capture_output=True, text=True, check=True).stdout
        gpu, driver = out.splitlines()[0].split(", ")
    cpuinfo = Path("/proc/cpuinfo")
    lines = cpuinfo.read_text().splitlines() if cpuinfo.is_file() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return {"gpu": gpu, "driver": driver, "cpu": names[0] if names else None,
            "cpus": multiprocessing.cpu_count()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run folders of the finalist's seeds")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--images", type=int, default=0, help="First N test images, 0 = all")
    args = parser.parse_args()
    if ROOM_INPUT != ROOM_FRAME:
        raise InvalidInput("both methods are timed on the 256 input (images_256.npy)")

    # Test images in memory (no disk reads while timed), the finalist's checked seeds
    images, records, test_hash = split_data("test")
    count = args.images or len(images)
    images = np.ascontiguousarray(images[:count])  # Memmap -> RAM, [N, 256, 256, 3] uint8
    models, seeds = members(args.runs)
    decodes = [orjson.loads((Path(run) / "result.json").read_bytes())["decode"]
               for run in args.runs]

    # Raster2Seq first, in its venv on this GPU; its process has ended before PlanFormer starts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subset = DATA_DIR / "runs" / "study_a" / "speed_images.npy"  # Local disk, never Drive
    subset.parent.mkdir(parents=True, exist_ok=True)
    np.save(subset, images)
    r2s = raster2seq.measure_speed(subset, min(WARMUP, count), ROOM_BATCH, raw_file(args.out))
    subset.unlink()
    r2s_out = {"torch": r2s["torch"], "cuda": r2s["cuda"], "gpu": r2s["gpu"],
               "parameters": r2s["parameters"], "commit": raster2seq.R2S_COMMIT,
               "revision": raster2seq.R2S_REVISION,
               "batch1": {**summary(r2s["batch1_s"]), "peak_bytes": r2s["batch1_peak_bytes"]},
               "batched": {size: {"images_per_s": count / sum(row["seconds"]),
                                  "seconds": sum(row["seconds"]), "batch": int(size),
                                  "peak_bytes": row["peak_bytes"]}
                           for size, row in r2s["batched"].items()},
               "measure_time_ms": ({"mean": float(np.mean(r2s["measure_time_ms"])),
                                    "std": float(np.std(r2s["measure_time_ms"]))}
                                   if r2s["measure_time_ms"] else None)}
    print(f"Raster2Seq: batch 1 {r2s_out['batch1']['mean_ms']:.1f} ms/image (median "
          f"{r2s_out['batch1']['median_ms']:.1f}), " + ", ".join(
              f"batch {size} {row['images_per_s']:.2f} images/s"
              for size, row in r2s_out["batched"].items()))

    # PlanFormer: every seed at batch 1 (ROOM_TTA views and one view), then batched
    pool = None
    if ROOM_WORKERS:
        pool = ProcessPoolExecutor(ROOM_WORKERS, mp_context=multiprocessing.get_context("spawn"))
    runs = {}
    for model, seed, settings in zip(models, seeds, decodes, strict=True):
        runs[seed["run"]] = {"sha256": seed["sha256"], "decode": settings,
                             "batch1_views": batch1(model, images, settings, ROOM_TTA),
                             "batch1_one_view": batch1(model, images, settings, False),
                             "batched": batched(model, images, settings, pool)}
        views, one = runs[seed["run"]]["batch1_views"], runs[seed["run"]]["batch1_one_view"]
        print(f"{seed['run']}: batch 1 {views['mean_ms']:.1f} ms/image (network "
              f"{views['network']['mean_ms']:.1f}), one view {one['mean_ms']:.1f}, batch "
              f"{ROOM_BATCH} {runs[seed['run']]['batched']['images_per_s']:.1f} images/s")
    if pool is not None:
        pool.shutdown()

    engine.write_json(args.out, {
        "images": count, "test_hash": test_hash, "warmup": WARMUP, "tta": ROOM_TTA,
        "hardware": hardware(), "planformer": {"torch": torch.__version__,
                                               "cuda": torch.version.cuda, "runs": runs},
        "raster2seq": r2s_out, "measured_at": utc_now(),
    })
    print(f"{args.out} written")
