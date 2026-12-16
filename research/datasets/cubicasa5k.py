"""Build CubiCasa5K as Raster2Seq evaluates it (official run.sh + export) and load its splits."""

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# TRAJANOS_DATA_DIR as trajanos.config (Colab: the local disk), else the repo's data/ folder; the
# Raster2Seq checkout lives there (research/baselines/setup_raster2seq.sh, floorplan_eval.R2S_DIR)
DATA_DIR = Path(os.environ.get("TRAJANOS_DATA_DIR", REPO / "data"))
R2S_DIR = DATA_DIR / "vendor" / "raster2seq"  # Official code at R2S_COMMIT (gitignored)
R2S_PYTHON = R2S_DIR / ".venv" / "bin" / "python"  # Separate venv (research/baselines)
R2S_COMMIT = "d938188027cd4f2bed9f95c883e5cc6d80b507f5"
PREPROCESS = R2S_DIR / "data_preprocess" / "cubicasa5k"  # run.sh and its scripts
PATCHES = Path(__file__).with_name("cubicasa5k_patches.md")  # Its diff blocks, applied once
OUT_DIR = DATA_DIR / "datasets" / "cubicasa5k_r2s"
RAW_DIR = DATA_DIR / "raw" / "cubicasa5k" / "cubicasa5k"  # Unzipped root with train.txt
ZIP_NAME = "cubicasa5k.zip"  # Zenodo record 2613548, next to the unzipped root
ZIP_SIZE = 5_469_495_706  # Bytes
ZIP_MD5 = "0ce0b203d1e3c125b51087b219bd23b9"  # Listed by the Zenodo record
SPLITS = ("train", "val", "test")
PLAN_FILES = ("F1_scaled.png", "model.svg")  # Read per plan folder by create_coco_cc5k.py
ANNOTATIONS = {256: "annotations.json", 512: "annotations_512.json"}  # Image size -> GT file
WORKERS = 16  # Official default (Pool(16) in both scripts); results do not depend on it
OPENINGS = (9, 10)  # Window, Door (CC5K_CLASS_MAPPING_2); 0-8 are room types
VERIFY = {"train": 100, "val": 100, "test": None}  # Re-checked images per split; None -> all
TRANSFORM = ("official test-mode dataset (datasets/poly_data.py build with the eval_cc5k.sh "
             "args): ResizeAndPad((S, S), pad_value=255), aspect kept, bicubic, int new size, "
             "padding pad // 2 top/left; model input (1 / 255) * uint8, stored as that uint8")
GT_NOTE = ("instances.gt_masks.polygons[i][0] as evaluate_floor receives them (float); "
           "evaluate_floor casts them with astype(np.int32) before scoring")

# eval.py arguments the dataset build reads (tools/eval_cc5k.sh, else eval.py defaults)
EVAL_ARGS = {"dataset_name": "cubicasa", "semantic_classes": 12, "image_norm": False,
             "poly2seq": True, "num_bins": 32, "seq_len": 512, "add_cls_token": False,
             "per_token_sem_loss": True, "wd_only": False}

# Subprocess environment: debug figures without a display, fork-safe macOS, one thread per worker
VENDOR_ENV = {"MPLBACKEND": "Agg", "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
              "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def load_split(root, split, size=256):
    """Images [N, size, size, 3] uint8 RGB (read-only memmap) and the records in that frame."""
    folder = Path(root) / split
    images = np.load(folder / f"images_{size}.npy", mmap_mode="r")
    records = json.loads((folder / ANNOTATIONS[size]).read_text())["images"]
    return images, records


def zip_sha256(zip_path, out):
    """SHA-256 of the release zip after its Zenodo MD5 check; cached in out/source.json."""
    stat = zip_path.stat()
    key = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    cache = out / "source.json"
    if cache.is_file():
        cached = json.loads(cache.read_text())
        if cached["key"] == key:
            return cached["sha256"]

    # One pass, both digests
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with zip_path.open("rb") as f:
        for chunk in iter(functools.partial(f.read, 1 << 24), b""):
            sha256.update(chunk)
            md5.update(chunk)
    if md5.hexdigest() != ZIP_MD5:
        raise ValueError(f"{zip_path} has MD5 {md5.hexdigest()}, Zenodo lists {ZIP_MD5}")
    cache.write_text(json.dumps({"key": key, "sha256": sha256.hexdigest(), "md5": ZIP_MD5,
                                 "zip": str(zip_path)}) + "\n")
    return sha256.hexdigest()


def png_counts(folder):
    """PNG files per split folder of a COCO-style dataset."""
    return {split: sum(1 for _ in (folder / split).glob("*.png")) for split in SPLITS}


def vendor(args, log, workers=1, keep_aux=True):
    """Run this module in the Raster2Seq venv with args, output to log; raise if it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **VENDOR_ENV, "R2S_WORKERS": str(workers),
           "R2S_KEEP_AUX": str(int(keep_aux))}
    with log.open("w") as f:
        result = subprocess.run([str(R2S_PYTHON), "-m", "research.datasets.cubicasa5k", *args],
                                cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:3])} failed (exit {result.returncode}), see {log}")


def apply_patches():
    """Apply each diff block of PATCHES to the official checkout once; print one line."""
    blocks = PATCHES.read_text().split("```diff\n")[1:]
    diff = R2S_DIR / ".trajanos_cubicasa5k.diff"
    new = 0
    for block in blocks:
        diff.write_text(block.split("```")[0])
        command = ["patch", "-d", str(R2S_DIR), "-p1", "--silent", "-i", str(diff)]
        # A reverse dry run that succeeds -> this block is applied already
        applied = subprocess.run([*command, "-R", "--dry-run", "--force"], capture_output=True)
        if applied.returncode:
            subprocess.run([*command, "--forward"], check=True)
            new += 1
    print(f"patches: {len(blocks)} from {PATCHES.name}, {new} newly applied")


def step_done(name, out, folder):
    """Marker of a finished step whose PNG counts still match the folder, else None."""
    marker = out / "steps" / f"{name}.json"
    if not marker.is_file():
        return None
    done = json.loads(marker.read_text())
    return done if done["counts"] == png_counts(folder) else None


def run_step(name, out, folder, commands, workers, force, expected=None, keep_aux=True):
    """Run official scripts into folder unless its marker matches the PNGs there; True if run."""
    done = step_done(name, out, folder)
    if done is not None and not force:
        print(f"{name}: done earlier ({done['counts']} PNGs, {done['seconds']:.0f} s), skipped")
        return False

    # A missing or stale marker -> the step starts over from an empty folder
    start = time.perf_counter()
    marker = out / "steps" / f"{name}.json"
    marker.unlink(missing_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    for script, script_args in commands:
        vendor(["_official", script, *script_args], out / "logs" / f"{name}_{script}.log",
               workers, keep_aux)
    counts = png_counts(folder)
    if expected is not None and counts != expected:
        raise RuntimeError(f"{name}: {counts} PNGs, expected {expected}")

    seconds = time.perf_counter() - start
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"counts": counts, "seconds": seconds}) + "\n")
    print(f"{name}: {counts} PNGs in {seconds:.0f} s")
    return True


def exported(out, split, zip_hash, images):
    """Source block of an exported split if complete, from this zip and image count, else None."""
    folder = out / split
    files = [folder / f"images_{size}.npy" for size in ANNOTATIONS]
    files += [folder / name for name in ANNOTATIONS.values()]
    if not all(file.is_file() for file in files):
        return None
    source = json.loads((folder / ANNOTATIONS[256]).read_text())["source"]
    shapes = [np.load(folder / f"images_{size}.npy", mmap_mode="r").shape[0]
              for size in ANNOTATIONS]
    if source["zip_sha256"] != zip_hash or shapes != [images] * len(ANNOTATIONS):
        return None
    return source


def build(raw, out, workers, keep_aux=False):
    """CubiCasa5K release -> official preprocessed COCO dataset in out/coco -> npy + json export."""
    raw, out = raw.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    total = time.perf_counter()

    # Release: unzipped root and the complete zip next to it
    zip_path = raw.parent / ZIP_NAME
    if not (raw / "test.txt").is_file() or zip_path.stat().st_size != ZIP_SIZE:
        raise FileNotFoundError(f"need {raw}/test.txt and {zip_path} of {ZIP_SIZE} bytes")
    lists = {split: (raw / f"{split}.txt").read_text().split() for split in SPLITS}
    missing = [name for names in lists.values() for name in names
               if not all((raw / name.strip("/") / file).is_file() for file in PLAN_FILES)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} plan folders incomplete (unzip running?), "
                                f"e.g. {missing[:3]}")
    zip_hash = zip_sha256(zip_path, out)
    folders = {split: len(names) for split, names in lists.items()}
    print(f"release: {zip_path.name} sha256 {zip_hash}, official split {folders}")
    apply_patches()

    # Official run.sh step 1: one image + json per plan folder (FloorplanSVG, F1_scaled.png);
    # its plan masks in coco_v4/<split>_aux feed step 2 -> rerun it if step 2 must run without them
    coco_v4, coco = out / "coco_v4", out / "coco"
    masks = all((coco_v4 / f"{split}_aux").is_dir() for split in SPLITS)
    ran = run_step("coco_v4", out, coco_v4, [
        ("create_coco_cc5k.py", [f"--data_root={raw}/", f"--output={coco_v4}/",
                                 "--disable_wd2line"])],
        workers, step_done("refine", out, coco) is None and not masks, folders)

    # Official run.sh steps 2 + 3: split multi-plan images, then merge the jsons per split
    ran = run_step("refine", out, coco, [
        ("floorplan_extraction.py", ["--data_root", f"{coco_v4}/", "--output", f"{coco}/"]),
        ("combine_json.py", ["--input", f"{coco}/", "--output", f"{coco}/annotations/"])],
        workers, ran, keep_aux=keep_aux)

    # Debug figures and step 1 masks (<split>_aux): never read after step 2
    if not keep_aux:
        for folder in (coco_v4, coco):
            for split in SPLITS:
                shutil.rmtree(folder / f"{split}_aux", ignore_errors=True)

    # Export: the official test-mode dataset per split at every size, then re-checked
    counts = {}
    for split in SPLITS:
        images = len(json.loads((coco / "annotations" / f"{split}.json").read_text())["images"])
        source = None if ran else exported(out, split, zip_hash, images)
        if source is not None:
            counts[split] = source["counts"]
            print(f"export {split}: done earlier ({source['counts']}), skipped")
            continue
        start = time.perf_counter()
        vendor(["_export", str(coco), str(out), split, zip_hash],
               out / "logs" / f"export_{split}.log")
        source = exported(out, split, zip_hash, images)
        counts[split] = source["counts"]
        print(f"export {split}: {source['counts']}, {source['verified']} images re-checked "
              f"bit-exact, 512 vs 2x256 max offset {source['offset_512']:.3f} px, "
              f"{time.perf_counter() - start:.0f} s")

    # Summary as scored, + PNGs of window/door-only regions that no annotation lists
    pngs = png_counts(coco)
    scored = ", ".join(f"{split} {c['images']}/{c['rooms']}/{c['openings']}"
                       for split, c in counts.items())
    strays = ", ".join(f"{split} {pngs[split] - c['images']}" for split, c in counts.items())
    print(f"cubicasa5k: {out} in {time.perf_counter() - total:.0f} s; images/rooms/openings "
          f"{scored}; stray PNGs never loaded {strays}")


def run_official(script, script_args, workers):
    """Run one official preprocessing script as run.sh does, with workers processes (R2S venv)."""
    import multiprocessing
    import runpy

    import matplotlib.cm
    import matplotlib.pyplot as plt

    # Runtime shims, no geometry change (research/datasets/cubicasa5k_patches.md)
    matplotlib.cm.get_cmap = plt.get_cmap  # Removed in matplotlib 3.9; debug figures only
    context = multiprocessing.get_context("fork")  # Pool workers are defined under __main__

    def pool(processes, **kwargs):
        """Pool(16) of the scripts -> a fork pool of workers processes."""
        return context.Pool(workers, **kwargs)

    multiprocessing.Pool = pool

    # Without --keep-aux: no per-crop debug figures (58 GB in floorplan_extraction.py's *_aux/)
    def skip_figure(*args, **kwargs):
        """Debug figure not drawn."""

    if script == "floorplan_extraction.py" and os.environ["R2S_KEEP_AUX"] == "0":
        sys.path.insert(0, str(R2S_DIR))
        import util.plot_utils

        util.plot_utils.plot_semantic_rich_floorplan_opencv = skip_figure

    # As `cd data_preprocess/cubicasa5k && python script ...`
    os.chdir(PREPROCESS)
    sys.path.insert(0, str(PREPROCESS))
    sys.argv = [script, *script_args]
    runpy.run_path(str(PREPROCESS / script), run_name="__main__")


def gt_record(index, record):
    """Image record of one official dataset item: rooms and openings as evaluate_floor gets them."""
    instances = record["instances"]
    polygons = instances.gt_masks.polygons if instances.has("gt_masks") else []
    rooms, openings = [], []
    for polygon, category in zip(polygons, instances.gt_classes.tolist(), strict=True):
        item = {"polygon": polygon[0].reshape(-1, 2).tolist(), "category": category}
        (openings if category in OPENINGS else rooms).append(item)
    return {"index": index, "image_id": record["image_id"],
            "file_name": Path(record["file_name"]).name, "rooms": rooms, "openings": openings}


def official_dataset(coco, split, size):
    """Official dataset of one split at one image size as eval.py builds it, in test mode."""
    if str(R2S_DIR) not in sys.path:
        sys.path.insert(0, str(R2S_DIR))
    from datasets.poly_data import build as build_poly
    from datasets.poly_data import make_poly_transforms

    # Train and val with the test-mode transform too (train mode adds random flips + rotations)
    dataset = build_poly(split, argparse.Namespace(**EVAL_ARGS, dataset_root=str(coco),
                                                   image_size=size))
    transforms = make_poly_transforms(EVAL_ARGS["dataset_name"], "test", image_size=size)
    dataset._transforms = dataset.prepare.augmentations = transforms
    return dataset


def export_split(coco, out, split, zip_hash):
    """Images and GT of one split through the official dataset -> npy + json, then re-checked."""
    import torch

    # Images and GT records per size; the npy files are complete before any json is written
    folder = out / split
    folder.mkdir(parents=True, exist_ok=True)
    for name in ANNOTATIONS.values():
        (folder / name).unlink(missing_ok=True)
    frames = {}
    for size in ANNOTATIONS:
        dataset = official_dataset(coco, split, size)
        tmp = folder / f"images_{size}.tmp.npy"
        images = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                           shape=(len(dataset), size, size, 3))
        records = []
        for index in range(len(dataset)):
            record = dataset[index]
            # The model input is (1 / 255) * uint8 [3, S, S] -> that uint8 back, as [S, S, 3]
            images[index] = (record["image"] * 255).round().to(torch.uint8).permute(1, 2, 0)
            records.append(gt_record(index, record))
        images.flush()
        del images
        os.replace(tmp, folder / f"images_{size}.npy")
        frames[size] = records
        print(f"{split} {size}: {len(records)} images written")

    # 512 frame vs twice the 256 frame (int resize sizes and pad // 2 -> not exactly 2x) as the
    # largest point-to-nearest-point distance: resort_corners may pick another start corner
    offset = 0.0
    for small, large in zip(frames[256], frames[512], strict=True):
        for kind in ("rooms", "openings"):
            for a, b in zip(small[kind], large[kind], strict=True):
                gaps = np.linalg.norm(2 * np.array(a["polygon"])[:, None]
                                      - np.array(b["polygon"])[None], axis=2)
                offset = max(offset, float(gaps.min(axis=0).max()), float(gaps.min(axis=1).max()))

    # Annotations json per size
    verified = len(frames[256]) if VERIFY[split] is None else min(VERIFY[split], len(frames[256]))
    for size, records in frames.items():
        counts = {"images": len(records), "rooms": sum(len(r["rooms"]) for r in records),
                  "openings": sum(len(r["openings"]) for r in records)}
        source = {"r2s_commit": R2S_COMMIT, "zip_sha256": zip_hash, "counts": counts,
                  "frame": size, "transform": TRANSFORM, "gt": GT_NOTE, "verified": verified,
                  "offset_512": offset}
        text = json.dumps({"split": split, "source": source, "images": records})
        (folder / ANNOTATIONS[size]).write_text(text + "\n")

    # Re-check through load_split: a fresh official dataset gives exactly the stored image and GT
    for size in ANNOTATIONS:
        dataset = official_dataset(coco, split, size)
        images, records = load_split(out, split, size)
        for index in range(verified):
            record = dataset[index]
            stored = torch.as_tensor(np.ascontiguousarray(images[index].transpose(2, 0, 1)))
            same_image = torch.equal((1 / 255) * stored, record["image"])
            if not same_image or gt_record(index, record) != records[index]:
                for name in ANNOTATIONS.values():
                    (folder / name).unlink()
                raise ValueError(f"{split} {size}: item {index} differs from the official loader")
    print(f"{split}: {verified} images re-checked, 512 vs 2x256 max offset {offset:.3f} px")


def main(argv=None):
    """Build the dataset into --out from the unzipped release --raw with --workers processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="Unzipped release root")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Dataset folder")
    parser.add_argument("--workers", type=int, default=WORKERS, help="Preprocessing processes")
    parser.add_argument("--keep-aux", action="store_true",
                        help="Keep the official debug figures and step 1 masks (<split>_aux/)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    build(args.raw, args.out, args.workers, args.keep_aux)


if __name__ == "__main__":
    # Internal entries, run by vendor() inside the Raster2Seq venv
    if sys.argv[1:2] == ["_official"]:
        run_official(sys.argv[2], sys.argv[3:], int(os.environ["R2S_WORKERS"]))
    elif sys.argv[1:2] == ["_export"]:
        export_split(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        main()
