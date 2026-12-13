"""Dataset shard format: SHARD_SIZE sheets per tar (PNG, dense targets, labels) and MANIFEST."""

import io
import math
import os
import re
import shutil
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import orjson

from trajanos.core.errors import InvalidInput, NotFound
from trajanos.core.hashing import content_hash, hash_bytes
from trajanos.core.telemetry import utc_now
from trajanos.models.perception_interface.candidates import EDGE_NAMES, EDGE_TYPES

SHARD_SIZE = 256  # Sheets per shard: 100-300 MB, long sequential reads, few files on Drive
SHARD_NAME = "shard-{split}-{index:05d}.tar"
MANIFEST = "manifest.json"
FORMAT_VERSION = 1  # Bumped on any change of members, targets or label keys; readers check it
SPLITS = ("train", "val", "calibration", "test")
SPLIT_FRACTIONS = {"train": 0.8, "val": 0.05, "calibration": 0.05, "test": 0.1}
SPLIT_SALT = "trajanos-split-v1"  # Note: a new salt reshuffles every building; never after freezing
PNG_LEVEL = 3  # cv2.IMWRITE_PNG_COMPRESSION: line drawings compress well already at low levels
COPY_THREADS = 8  # Parallel copies from Drive: its FUSE mount is latency-bound, not bandwidth-bound

# Members of one sheet, in this order, named "<key>.<member>"; key = "<building>_<sheet>_<variant>"
# (lowercase letters, digits and "_" only, no dots, so WebDataset-style readers split it correctly)
MEMBERS = ("png", "targets.npz", "labels.json")
SAMPLE_FIELDS = {"png": "image", "targets.npz": "targets", "labels.json": "labels"}
# A sheet has all MEMBERS or only LABELS_ONLY: candidate-level datasets (solver studies, DAGN)
# carry no raster and no dense targets; their samples have image = targets = None
LABELS_ONLY = ("labels.json",)
KEY_PATTERN = r"^[a-z0-9_]+$"

# png: [H, W] uint8 grayscale sheet raster, sheet_px frame (y down), white = 255
# targets.npz: one [ceil(H / TARGET_STRIDE), ceil(W / TARGET_STRIDE)] uint8 array per DENSE_TARGETS
# wall, opening: covered area fraction of the cell * 255 (anti-aliased masks)
# junction, endpoint: round(255 * exp(-d^2 / (2 HEATMAP_SIGMA^2))), max over points, d in cells;
# the cell that contains a point holds exactly 255 and no other cell does (peak = value 255)
TARGET_STRIDE = 4
DENSE_TARGETS = ("wall", "opening", "junction", "endpoint")
HEATMAP_SIGMA = 1.5  # Target cells; the generator renders with it, data.py reads the peaks by it

# Label vocabularies (the generator writes these names, PlanFormer classifies into them)
OPENING_TYPES = ("door", "window")  # Index = CandidateGraph.opening_type
ROOM_TYPES = ("living", "bedroom", "kitchen", "bath", "wc", "corridor", "storage", "utility",
              "balcony", "terrace", "garage", "stair", "other")
TEXT_KINDS = ("dimension", "room_name", "area", "level", "title", "other")
SYMBOL_CLASSES = ("stair", "north_arrow", "section_mark", "level_mark", "sanitary", "kitchen",
                  "column", "other")

# labels.json: vector labels of one sheet in sheet_px of the PNG; exact values are strings
# sheet: {"key", "building", "split", "dpi", "size": [w, h], "plot_scale", "plan_type", "style",
#         "scale_m_per_px", "format": FORMAT_VERSION}
# walls: [[x0, y0, x1, y1]] wall-face lines (both faces of every wall, like CandidateGraph.wall_seg)
# openings: [{"seg": [x0, y0, x1, y1], "type": OPENING_TYPES}] opening span on the wall axis
# junctions: [[x, y]] corners, T- and X-joints of wall faces
# endpoints: [[x, y]] free ends of wall faces (jambs, wall ends)
# rooms: [{"ring": [[x, y]], "holes": [[[x, y]]], "type": ROOM_TYPES}] ring counter-clockwise
# dimensions: [{"seg": [x0, y0, x1, y1], "ext": [[x0, y0, x1, y1], [..]], "text": text index or -1,
#               "value_m": "3.26", "chain": chain id}] ext[0] at seg start, ext[1] at seg end
# texts: [{"box": [cx, cy, w, h, angle], "string": "3,26", "kind": TEXT_KINDS}] angle in rad,
#        reading direction, (-pi, pi]
# symbols: [{"box": [cx, cy, w, h, angle], "class": SYMBOL_CLASSES}]
# relations: {edge name: [[src, dst]]} names, directions and node types as
#            perception_interface.candidates.EDGE_TYPES (indices into the lists above)
LABEL_KEYS = ("sheet", "walls", "openings", "junctions", "endpoints", "rooms", "dimensions",
              "texts", "symbols", "relations")
# Label lists whose items carry a class name: (list, item field, vocabulary)
CLASS_FIELDS = (("openings", "type", OPENING_TYPES), ("rooms", "type", ROOM_TYPES),
                ("texts", "kind", TEXT_KINDS), ("symbols", "class", SYMBOL_CLASSES))

# manifest.json of one dataset folder (also written for other shard folders, e.g. DAGN graphs)
# {"format", "dataset", "created_at", "code": tool version, "generator": {"config_hash", "seed"},
#  "licence": one of models.registry.LICENCE, "fractions", "salt",
#  "files": {name: {"sha256": "sha256:<hex>", "bytes", "split", "sheets"}},
#  "buildings": {building id: split}, "counts": {split: sheets},
#  "hash": core.hashing.content_hash({"files", "buildings"}) = the dataset identity (frozen test)}
# File names: "<prefix>-<split>-<index>.<ext>" or "<split>/..." (nested, e.g. DAGN graph shards)
FILE_KEYS = ("sha256", "bytes", "split", "sheets")


def sheet_key(building, sheet, variant=0):
    """Member key of one sheet: building id, sheet number and corruption variant."""
    key = f"{building}_s{sheet:02d}_v{variant:02d}".lower()
    if not re.fullmatch(KEY_PATTERN, key):
        raise InvalidInput(f"sheet key {key!r} must match {KEY_PATTERN}")
    return key


def key_buildings(keys):
    """Building id of every sheet key [N] (the part of sheet_key before sheet and variant)."""
    return np.array([str(key).rsplit("_", 2)[0] for key in keys], dtype=str)


def encode_sample(sample):
    """Encoded sample {"key", "payloads": {member: bytes}} of a sample dict (write_shard input)."""
    validate_sample(sample)
    key = sample["key"]
    option = orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY
    labels = orjson.dumps(sample["labels"], option=option)
    if sample.get("image") is None:
        return {"key": key, "payloads": {"labels.json": labels}}

    png = cv2.imencode(".png", sample["image"], [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])[1]

    # npz by hand with a fixed time stamp: np.savez_compressed stamps the current time
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in DENSE_TARGETS:
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with zf.open(info, "w") as file:
                target = np.ascontiguousarray(sample["targets"][name])  # Bytes from values only
                np.lib.format.write_array(file, target, allow_pickle=False)

    payloads = {"png": png.tobytes(), "targets.npz": buffer.getvalue(), "labels.json": labels}
    return {"key": key, "payloads": payloads}


def write_shard(path, samples):
    """Write one shard atomically and return its manifest entry {"sha256", "bytes", "sheets"}."""
    path = Path(path)
    encoded = [s if "payloads" in s else encode_sample(s) for s in samples]
    encoded.sort(key=lambda s: s["key"])

    # Pre-encoded samples skip validate_sample: check key, members and duplicates here
    keys = [s["key"] for s in encoded]
    if len(set(keys)) != len(keys):
        raise InvalidInput(f"{path.name}: duplicate sheet keys")
    for sample in encoded:
        members = set(sample["payloads"])
        if not re.fullmatch(KEY_PATTERN, sample["key"]):
            raise InvalidInput(f"sheet key {sample['key']!r} must match {KEY_PATTERN}")
        if members != set(MEMBERS) and members != set(LABELS_ONLY):
            raise InvalidInput(f"sheet {sample['key']}: members {sorted(members)} must be "
                               f"{MEMBERS} or {LABELS_ONLY}")

    # Uncompressed USTAR, fixed metadata: equal input -> equal bytes, payloads readable by offset
    tmp = path.with_name(path.name + ".tmp")
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for sample in encoded:
            for member in [m for m in MEMBERS if m in sample["payloads"]]:
                payload = sample["payloads"][member]
                info = tarfile.TarInfo(f"{sample['key']}.{member}")
                info.size, info.mtime, info.mode = len(payload), 0, 0o644
                info.uid, info.gid, info.uname, info.gname = 0, 0, "", ""
                tar.addfile(info, io.BytesIO(payload))
    os.replace(tmp, path)
    return {"sha256": hash_bytes(path), "bytes": path.stat().st_size, "sheets": len(encoded)}


def validate_sample(sample):
    """Raise InvalidInput if a sample breaks the format (key, raster, targets, label keys)."""
    key, image, targets, labels = (sample.get(k) for k in ("key", "image", "targets", "labels"))
    if not isinstance(key, str) or not re.fullmatch(KEY_PATTERN, key):
        raise InvalidInput(f"sheet key {key!r} must match {KEY_PATTERN}")

    # Raster and dense targets: both given, or both None for a labels-only sheet
    if (image is None) != (targets is None):
        raise InvalidInput(f"{key}: image and targets must both be given or both be None")
    if image is not None:
        if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
            raise InvalidInput(f"{key}: image must be a 2-D uint8 array")
        h, w = image.shape
        shape = (math.ceil(h / TARGET_STRIDE), math.ceil(w / TARGET_STRIDE))
        if not isinstance(targets, dict) or sorted(targets) != sorted(DENSE_TARGETS):
            raise InvalidInput(f"{key}: targets must hold exactly {DENSE_TARGETS}")
        for name, target in targets.items():
            if not isinstance(target, np.ndarray) or target.dtype != np.uint8:
                raise InvalidInput(f"{key}: target {name} must be a uint8 array")
            if target.shape != shape:
                raise InvalidInput(f"{key}: target {name} has shape {target.shape}, needs {shape}")

    # Label keys, list types, format version and size
    if not isinstance(labels, dict) or sorted(labels) != sorted(LABEL_KEYS):
        raise InvalidInput(f"{key}: labels must have exactly the keys {LABEL_KEYS}")
    lists = [name for name in LABEL_KEYS if name not in ("sheet", "relations")]
    if not all(isinstance(labels[name], list) for name in lists):
        raise InvalidInput(f"{key}: labels {lists} must be lists")
    sheet = labels["sheet"]
    if not isinstance(sheet, dict) or sheet.get("format") != FORMAT_VERSION:
        raise InvalidInput(f"{key}: labels sheet must carry format {FORMAT_VERSION}")
    if sheet.get("key") != key:
        raise InvalidInput(f"{key}: labels sheet key is {sheet.get('key')!r}")
    if image is not None and list(sheet.get("size") or ()) != [w, h]:
        raise InvalidInput(f"{key}: labels sheet size {sheet.get('size')} != image [{w}, {h}]")

    # Class names from the vocabularies
    for list_name, field, vocabulary in CLASS_FIELDS:
        items = labels[list_name]
        if not all(isinstance(item, dict) for item in items):
            raise InvalidInput(f"{key}: labels {list_name} must be a list of dicts")
        unknown = [item.get(field) for item in items if item.get(field) not in vocabulary]
        if unknown:
            raise InvalidInput(f"{key}: unknown {list_name} {field} {unknown[:5]}, "
                               f"expected one of {vocabulary}")

    # Relations: known edge names, [[src, dst]] inside the lists of their node types
    if not isinstance(labels["relations"], dict):
        raise InvalidInput(f"{key}: labels relations must be a dict")
    for name, pairs in labels["relations"].items():
        if name not in EDGE_NAMES:
            raise InvalidInput(f"{key}: unknown relation {name!r}, expected one of {EDGE_NAMES}")
        _, src, dst = EDGE_TYPES[EDGE_NAMES.index(name)]
        count = np.array([len(labels[f"{src}s"]), len(labels[f"{dst}s"])])  # Node type -> list
        try:
            pairs = np.asarray(pairs, dtype=np.int64)  # [E, 2]
        except (TypeError, ValueError) as error:
            raise InvalidInput(f"{key}: relation {name} must be [[src, dst]] integers") from error
        if pairs.size == 0:
            continue  # A relation name without edges
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise InvalidInput(f"{key}: relation {name} must be [[src, dst]] pairs")
        if np.any((pairs < 0) | (pairs >= count)):
            raise InvalidInput(f"{key}: relation {name} points outside the {src}s or {dst}s")


def decode_member(member, payload):
    """Decoded value of one member: image [H, W] uint8, targets dict of arrays or labels dict."""
    # allow_pickle=False always: shards are outside input and must not run code
    try:
        if member == "png":
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise InvalidInput("png payload is not a PNG image")
            return image
        if member == "targets.npz":
            with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                return {name: z[name] for name in z.files}
        if member == "labels.json":
            return orjson.loads(payload)
    except (ValueError, zipfile.BadZipFile, cv2.error) as error:
        raise InvalidInput(f"{member} payload cannot be decoded: {error}") from error
    raise InvalidInput(f"unknown member {member!r}, expected one of {MEMBERS}")


def assemble(key, values, present, parts, check):
    """Sample dict of one sheet from its decoded members; InvalidInput if members are missing."""
    if present != list(MEMBERS) and present != list(LABELS_ONLY):
        raise InvalidInput(f"sheet {key} has members {present}, expected {MEMBERS} or "
                           f"{LABELS_ONLY} (truncated shard?)")
    sample = {"key": key} | {SAMPLE_FIELDS[m]: values.get(m) for m in MEMBERS}
    if check:
        validate_sample(sample)
    return {"key": key} | {SAMPLE_FIELDS[m]: sample[SAMPLE_FIELDS[m]] for m in parts}


def read_shard(path, parts=MEMBERS, check=False):
    """Iterate the sheets of a shard as dicts {"key", "image", "targets", "labels"} (parts only)."""
    # check=True decodes every member: validate_sample needs the raster for its size checks
    wanted = MEMBERS if check else parts
    try:
        # Stream mode: strictly sequential, no seeking (works on Drive); skipped members not decoded
        with tarfile.open(path, "r|") as tar:
            key, values, present = None, {}, []
            for info in tar:
                name_key, _, member = info.name.partition(".")
                if not info.isfile() or member not in MEMBERS:
                    raise InvalidInput(f"{path}: unexpected member {info.name!r}")
                if name_key != key:
                    if key is not None:
                        yield assemble(key, values, present, parts, check)
                    key, values, present = name_key, {}, []
                present.append(member)
                if member in wanted:
                    values[member] = decode_member(member, tar.extractfile(info).read())
            if key is not None:
                yield assemble(key, values, present, parts, check)
    except tarfile.TarError as error:
        raise InvalidInput(f"{path}: broken shard ({error})") from error


def assign_split(building_ids, fractions=SPLIT_FRACTIONS, salt=SPLIT_SALT):
    """Split name of each building, stable under dataset growth: [B] array of fractions keys."""
    names = np.asarray(list(fractions))
    edges = np.cumsum(list(fractions.values()))
    u = np.array([int.from_bytes(sha256(f"{salt}:{b}".encode()).digest()[:8], "big") / 2**64
                  for b in building_ids], dtype=np.float64)  # [B] in [0, 1]
    # u can round up to 1.0 and the edges reach 1 only up to float error -> clip to the last split
    idx = np.minimum(np.searchsorted(edges, u, side="right"), len(names) - 1)
    return names[idx]


def write_manifest(dataset_dir, entries, buildings, meta):
    """Write MANIFEST of a dataset folder atomically and return its dataset hash."""
    dataset_dir = Path(dataset_dir)

    # Buildings: {id: split}, or (id, split) pairs merged from several writers; one split each
    pairs = buildings.items() if isinstance(buildings, dict) else buildings
    split_of = {}
    for building, split in pairs:
        if split not in SPLITS:
            raise InvalidInput(f"building {building}: unknown split {split!r}")
        if split_of.setdefault(building, split) != split:
            raise InvalidInput(f"building {building} is listed under {split_of[building]} and "
                               f"{split} (leakage)")

    # Files: the entry's split must be the split in the name
    files, counts = {}, dict.fromkeys(SPLITS, 0)
    for name, entry in sorted(entries.items()):
        missing = [k for k in FILE_KEYS if k not in entry]
        if missing:
            raise InvalidInput(f"manifest entry {name} lacks {missing}")
        fields = name.split("-")
        named = name.split("/", 1)[0] if "/" in name else fields[1] if len(fields) > 2 else None
        if entry["split"] not in SPLITS or entry["split"] != named:
            raise InvalidInput(f"{name} is entered under split {entry['split']!r}, its name says "
                               f"{named!r}")
        files[name] = {k: entry[k] for k in FILE_KEYS}
        counts[entry["split"]] += entry["sheets"]

    manifest = meta | {
        "format": FORMAT_VERSION, "files": files, "buildings": split_of, "counts": counts,
        "fractions": SPLIT_FRACTIONS, "salt": SPLIT_SALT, "created_at": utc_now(),
    }
    manifest["hash"] = content_hash({"files": files, "buildings": split_of})
    tmp = dataset_dir / f"{MANIFEST}.tmp"
    tmp.write_bytes(orjson.dumps(manifest, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2))
    os.replace(tmp, dataset_dir / MANIFEST)
    return manifest["hash"]


def read_manifest(dataset_dir):
    """MANIFEST of a dataset folder; InvalidInput for another FORMAT_VERSION or a bad hash."""
    path = Path(dataset_dir) / MANIFEST
    if not path.is_file():
        raise NotFound(f"no {MANIFEST} in {dataset_dir}")
    try:
        manifest = orjson.loads(path.read_bytes())
    except orjson.JSONDecodeError as error:
        raise InvalidInput(f"{path} is not JSON: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT_VERSION:
        raise InvalidInput(f"{path} is not a format {FORMAT_VERSION} manifest")
    if not all(isinstance(manifest.get(k), dict) for k in ("files", "buildings")):
        raise InvalidInput(f"{path} lacks files or buildings")

    # Names stay inside the folder (copies write to dst / name), entries carry FILE_KEYS
    for name, entry in manifest["files"].items():
        parts = PurePosixPath(name).parts
        if name.startswith("/") or "\\" in name or ".." in parts or name == MANIFEST:
            raise InvalidInput(f"{path}: file name {name!r} leaves the dataset folder")
        if not isinstance(entry, dict) or not set(FILE_KEYS) <= set(entry):
            raise InvalidInput(f"{path}: entry {name} lacks {FILE_KEYS}")

    if content_hash({"files": manifest["files"], "buildings": manifest["buildings"]}) != (
        manifest.get("hash")
    ):
        raise InvalidInput(f"{path}: files or buildings do not match the manifest hash")
    return manifest


def listed_files(manifest, splits=None):
    """Sorted (name, entry) pairs of the manifest files in the splits (all if None)."""
    unknown = sorted(set(splits or ()) - set(SPLITS))
    if unknown or isinstance(splits, str):
        raise InvalidInput(f"splits must be a tuple out of {SPLITS}, got {splits!r}")
    return [(name, entry) for name, entry in sorted(manifest["files"].items())
            if splits is None or entry["split"] in splits]


def shard_paths(dataset_dir, split, manifest=None):
    """Sorted paths of the shards of one split, from the manifest (never from a glob)."""
    manifest = manifest or read_manifest(dataset_dir)
    # Files with 0 sheets (the generator's ground-truth bundle tars) are no sheet shards
    paths = [Path(dataset_dir) / name for name, entry in listed_files(manifest, (split,))
             if entry["sheets"] > 0]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise NotFound(f"{len(missing)} shards of {split} listed but missing: {missing[:5]}")
    return paths


def verify_dataset(dataset_dir, splits=None, manifest=None):
    """Problems of a dataset folder: missing files, wrong sizes, wrong hashes (empty list = ok)."""
    dataset_dir = Path(dataset_dir)
    manifest = manifest or read_manifest(dataset_dir)

    # Sizes first (cheap), then the hashes of the rest in parallel (hashlib releases the GIL)
    problems, sized = [], []
    for name, entry in listed_files(manifest, splits):
        path = dataset_dir / name
        if not path.is_file():
            problems.append(f"missing {name}")
        elif path.stat().st_size != entry["bytes"]:
            problems.append(f"size of {name} is {path.stat().st_size}, manifest {entry['bytes']}")
        else:
            sized.append((name, entry))
    with ThreadPoolExecutor(COPY_THREADS) as pool:
        hashes = list(pool.map(hash_bytes, [dataset_dir / name for name, _ in sized]))
    problems += [f"sha256 of {name} differs from the manifest"
                 for (name, entry), digest in zip(sized, hashes, strict=True)
                 if digest != entry["sha256"]]
    return problems


def copy_file(src, dst, entry):
    """Copy one file through a temp file unless dst already holds it; return bytes copied."""
    present = dst.is_file() and dst.stat().st_size == entry["bytes"]
    if present and hash_bytes(dst) == entry["sha256"]:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return entry["bytes"]


def copy_dataset(src_dir, dst_dir, splits=None):
    """Copy MANIFEST and the shards of the splits (all if None) to local disk, verified."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    start = time.perf_counter()
    manifest = read_manifest(src_dir)
    wanted = listed_files(manifest, splits)

    # A dst folder with a manifest is complete: it leaves now and comes back last
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / MANIFEST).unlink(missing_ok=True)

    # Parallel copies hide Drive latency; verified files of a resumed session are skipped
    with ThreadPoolExecutor(COPY_THREADS) as pool:
        copied = list(pool.map(copy_file, [src_dir / name for name, _ in wanted],
                               [dst_dir / name for name, _ in wanted],
                               [entry for _, entry in wanted]))
    problems = verify_dataset(dst_dir, splits, manifest)
    if problems:
        raise InvalidInput(f"copy of {src_dir} failed verification ({len(problems)} problems): "
                           f"{problems[:10]}")
    tmp = dst_dir / f"{MANIFEST}.tmp"
    shutil.copyfile(src_dir / MANIFEST, tmp)
    os.replace(tmp, dst_dir / MANIFEST)

    seconds = time.perf_counter() - start
    gb = sum(copied) / 1e9
    print(f"Copied {sum(1 for n in copied if n)} of {len(wanted)} files, {gb:.2f} GB in "
          f"{seconds:.1f} s, {gb * 1000 / max(seconds, 1e-6):.0f} MB/s")
    return manifest
