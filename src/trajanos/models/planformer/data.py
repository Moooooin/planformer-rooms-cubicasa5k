"""Training data: shard index, global view plus native detail crops, target encoders, loaders."""

import functools
import math
import os
import tarfile
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import orjson
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trajanos.core.errors import InvalidInput
from trajanos.models import shards
from trajanos.models.config import DEVICE, SEED
from trajanos.models.perception_interface.candidates import EDGE_NAMES, EDGE_TYPES
from trajanos.models.planformer.config import (
    ANNO_QUERIES,
    AUG_BLUR,
    AUG_CONTRAST,
    AUG_GAMMA,
    AUG_INK,
    AUG_JPEG_P,
    AUG_JPEG_STEP,
    AUG_NOISE,
    AUG_PAPER,
    BATCH_SHEETS,
    CACHE_CROPS,
    DETAIL_CROPS,
    DIM_TICK_MM,
    FOLD_SHARE,
    FOLD_TILT,
    IMAGE_SIZE,
    INK_CELL,
    INK_CROP_SHARE,
    INK_MIN,
    INK_PAPER_WINDOW,
    INK_THUMB,
    LINE_QUERIES,
    MIN_SEG_PX,
    NUM_WORKERS,
    OPENING_CROP_SHARE,
    PEAK_SIGMA,
    PEAK_STRIDE,
    PEAKS_MAX,
    POLY_QUERIES,
    POLY_VERTICES,
    PREFETCH,
    REL_MAX,
    REL_TYPES,
    ROT90,
    STATIONS_MAX,
    VISIBLE_MIN,
)
from trajanos.models.shards import (
    DENSE_TARGETS,
    OPENING_TYPES,
    ROOM_TYPES,
    SYMBOL_CLASSES,
    TARGET_STRIDE,
)

FRACTION_SALT = "trajanos-fraction-v1"  # Building subsets of TRAIN_FRACTION; never changed

# Random access into the uncompressed shard tars of one split (built once, cached as npz)
# paths: shard paths, shard [N] int32, keys: N sheet keys
# offset, size: [N, 3] int64 byte offset and length of the MEMBERS payloads of each sheet
# (offset -1 for the raster members of a labels-only sheet)
SheetIndex = namedtuple("SheetIndex", "paths shard keys offset size")

# One step: G sheets give G global views and Nd = G * DETAIL_CROPS detail views (globals first)
# image [N, 1, S, S] uint8 (S = IMAGE_SIZE; uint8 crosses the bus, float only on the GPU)
# view [N] int64 0 global 1 detail, box [N, 4] float32 view box in sheet px, rot [N] int64 k of
# rot90, sheet [N] int64 sheet of the view within the batch, scale [N] float32 sheet px per view px
# dense [Nd, 4, S / 4, S / 4] uint8 DENSE_TARGETS of the detail views (the losses use the masks;
# heatmaps on the finer PEAK_STRIDE grid are rendered from peaks by peak_targets)
# peaks [Nd, P_MAX, 3] float32 x, y in target cells and channel (0 junction, 1 endpoint), -1 pad
# room_xy [G, POLY_QUERIES, POLY_VERTICES, 2] float32 view coords in [0, 1], room_type [G, R]
# int64 (-1 none), room_corner [G, R, V] bool (True = real corner, False = collinear padding)
# line_seg [Nd, LINE_QUERIES, 4] float32 [0, 1], line_cls [Nd, L] int64 (-1 none), line_ignore
# [Nd, L] bool, line_station [Nd, L] int64 truth station of a wall face (-1 none, metric loss)
# anno_box [Nd, ANNO_QUERIES, 5] cx cy w h angle, anno_cls [Nd, A] int64 (-1 none), anno_ext
# [Nd, A, 2, 4], anno_value [Nd, A] float64 metres (nan unless dimension), anno_ignore [Nd, A]
# rel [Nd, R_MAX, 3] int64 (REL_TYPES index, src target index, dst target index), -1 pad
# station_pos [Nd, S_MAX] float64 truth station positions in metres, nan pad; meter [N] float32
# metres per view px; features None or [N, len(BACKBONE_LAYERS), C, S / 16, S / 16] float16
# keys: G sheet keys; epoch_item: [G, 2] int64 (epoch, sheet index) for exact resume
# P_MAX = PEAKS_MAX, R_MAX = REL_MAX, S_MAX = STATIONS_MAX
Batch = namedtuple(
    "Batch",
    "image view box rot sheet scale dense peaks room_xy room_type room_corner line_seg line_cls "
    "line_ignore line_station anno_box anno_cls anno_ext anno_value anno_ignore rel station_pos "
    "meter features keys epoch_item",
)
GLOBAL_FIELDS = ("room_xy", "room_type", "room_corner")  # Target fields of global views
DETAIL_FIELDS = (
    "dense", "peaks", "line_seg", "line_cls", "line_ignore", "line_station", "anno_box",
    "anno_cls", "anno_ext", "anno_value", "anno_ignore", "rel", "station_pos",
)

# Feature cache of one split (written by cache_features.py, read by open_cache)
# path: FEATURE_DIR / f"{split}.npy" [V, len(BACKBONE_LAYERS), C, S / 16, S / 16] float16 with
# rows sheet-major (global view, then the crops); sheets [n] int64 SheetIndex rows of the cached
# sheets, boxes [n, 1 + crops, 4] float64 view boxes in sheet px, rot [n, 1 + crops] int64
FeatureCache = namedtuple("FeatureCache", "path sheets boxes rot")

_FILES = {}  # (pid, path, kind) -> file descriptor or feature memmap, opened lazily per worker
_REPORTED = set()  # (pid, what) of target caps already reported by this process


def verify_index(index, manifest, split):
    """Require the indexed sheets to cover exactly the buildings assigned to this split."""
    expected = {key for key, group in manifest["buildings"].items() if group == split}
    count = sum(entry["sheets"] for _, entry in shards.listed_files(manifest, (split,)))
    observed = set(shards.key_buildings(index.keys))
    if observed != expected or len(index.keys) != count or len(set(index.keys)) != count:
        raise InvalidInput(f"{split} index has duplicate sheets or differs from the manifest")
    return observed


def index_split(dataset_dir, split):
    """SheetIndex of one split, read from the tar headers once and cached next to the manifest."""
    dataset_dir = Path(dataset_dir)
    manifest = shards.read_manifest(dataset_dir)
    paths = shards.shard_paths(dataset_dir, split, manifest)
    cache = dataset_dir / f"index-{split}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["hash"]) == manifest["hash"]:
                return SheetIndex(paths, z["shard"], z["keys"], z["offset"], z["size"])

    # Headers only: TarFile seeks over the payloads; members of a sheet are adjacent (write_shard)
    shard, keys, offset, size = [], [], [], []
    for s, path in enumerate(paths):
        with tarfile.open(path, "r:") as tar:
            for info in tar:
                key, _, member = info.name.partition(".")
                if not info.isfile() or member not in shards.MEMBERS:
                    raise InvalidInput(f"{path}: unexpected member {info.name!r}")
                if not keys or keys[-1] != key or shard[-1] != s:
                    shard.append(s)
                    keys.append(key)
                    offset.append([-1] * len(shards.MEMBERS))
                    size.append([0] * len(shards.MEMBERS))
                m = shards.MEMBERS.index(member)
                offset[-1][m], size[-1][m] = info.offset_data, info.size

    arrays = {
        "shard": np.array(shard, np.int32),
        "keys": np.array(keys, dtype=str),
        "offset": np.array(offset, np.int64).reshape(-1, len(shards.MEMBERS)),
        "size": np.array(size, np.int64).reshape(-1, len(shards.MEMBERS)),
    }
    tmp = cache.with_name(cache.name + ".tmp")
    with open(tmp, "wb") as file:
        np.savez(file, hash=np.array(manifest["hash"]), **arrays)
    os.replace(tmp, cache)
    return SheetIndex(paths, arrays["shard"], arrays["keys"], arrays["offset"], arrays["size"])


def opened(path, kind):
    """File descriptor ("fd") or read-only memmap ("npy") of path, opened once per process."""
    key = (os.getpid(), path, kind)  # A forked worker opens its own descriptor
    if key not in _FILES:
        _FILES[key] = os.open(path, os.O_RDONLY) if kind == "fd" else np.load(path, mmap_mode="r")
    return _FILES[key]


def read_sheet(index, i, parts):
    """Decoded parts of sheet i ({"image", "targets", "labels"} subsets) by positioned reads."""
    fd = opened(index.paths[index.shard[i]], "fd")
    sample = {"key": str(index.keys[i])}
    for m, member in enumerate(shards.MEMBERS):
        field = shards.SAMPLE_FIELDS[member]
        if field in parts:
            offset, size = int(index.offset[i, m]), int(index.size[i, m])
            sample[field] = None if offset < 0 else shards.decode_member(
                member, os.pread(fd, size, offset)
            )
    return sample


def view_boxes(image, generator, n_detail, fixed=None, *, openings=()):
    """Boxes [1 + n_detail, 4] in sheet px, quarter turns [1 + n_detail] and scales of the views."""
    h, w = image.shape
    scale = np.ones(1 + n_detail)
    scale[0] = max(w, h) / IMAGE_SIZE  # Global view: the long side fills the view (letterbox)
    if fixed is not None:
        return np.asarray(fixed[0], np.float64), np.asarray(fixed[1], np.int64), scale

    # Crop centres: with INK_CROP_SHARE a cell of the ink map, else uniform on the sheet
    ink = ink_map(image)
    centre = generator.random((n_detail, 2)) * (w, h)
    use_ink = generator.random(n_detail) < INK_CROP_SHARE
    if ink.sum() > 0:
        cell = generator.choice(ink.size, n_detail, p=ink.ravel() / ink.sum())
        cell_xy = np.stack([cell % ink.shape[1], cell // ink.shape[1]], axis=1)
        jitter = generator.random((n_detail, 2))
        centre = np.where(use_ink[:, None], (cell_xy + jitter) * INK_CELL, centre)

    rot = np.zeros(1 + n_detail, np.int64)
    if ROT90:
        rot[1:] = generator.integers(4, size=n_detail)

    if openings and OPENING_CROP_SHARE:
        midpoints = np.asarray([obj["seg"] for obj in openings]).reshape(-1, 2, 2).mean(axis=1)
        inside = np.all((midpoints >= 0) & (midpoints < (w, h)), axis=1)
        if inside.any():
            selected = generator.random(n_detail) < OPENING_CROP_SHARE
            count = selected.sum()
            anchors = generator.choice(midpoints[inside], count)
            centre[selected] = anchors + generator.uniform(-0.25, 0.25, (count, 2)) * IMAGE_SIZE

    # Native crops (scale 1): inside the sheet where it is larger, origin on the target grid
    origin = np.clip(centre - IMAGE_SIZE / 2, 0, np.maximum(np.array([w, h]) - IMAGE_SIZE, 0))
    origin = np.floor(origin / TARGET_STRIDE) * TARGET_STRIDE
    crops = np.concatenate([origin, origin + IMAGE_SIZE], axis=1)
    boxes = np.concatenate([[[0.0, 0.0, w, h]], crops]).astype(np.float64)
    return boxes, rot, scale


def ink_map(image):
    """Ink weight [ceil(H / INK_CELL), ceil(W / INK_CELL)]: darkness below the local paper level."""
    # Thumbnail of the whole k x k squares, the last row and column repeated over the rest (white
    # padding would lift the paper level of a dark border)
    h, w = image.shape
    k = INK_THUMB
    grey = cv2.resize(image[: h // k * k, : w // k * k], (w // k, h // k),
                      interpolation=cv2.INTER_AREA)
    grey = cv2.copyMakeBorder(grey, 0, math.ceil(h / k) - h // k, 0, math.ceil(w / k) - w // k,
                              cv2.BORDER_REPLICATE)

    # Paper level: a median keeps steps and ramps (a table or lid band at the border stays its own
    # level, as do light fields) and removes what is narrower than half its window (the drawing)
    dark = cv2.medianBlur(grey, INK_PAPER_WINDOW).astype(np.int16) - grey
    ink = np.where(dark > INK_MIN, dark, 0).astype(np.float32)

    # Creases: straight lines near an axis through FOLD_SHARE of the sheet, found on the faint map
    # (a crease is about INK_MIN dark) by Hough votes and removed 3 thumbnail px wide
    faint = (dark > INK_MIN // 2).astype(np.uint8)
    crease = np.zeros_like(faint)
    th, tw = faint.shape
    tilt, reach = FOLD_TILT, th + tw
    for lo, hi, length in ((0, tilt, th), (math.pi / 2 - tilt, math.pi / 2 + tilt, tw),
                           (math.pi - tilt, math.pi, th)):
        lines = cv2.HoughLines(faint, 1, math.pi / 720, int(FOLD_SHARE * length),
                               min_theta=lo, max_theta=hi)
        for rho, theta in lines[:, 0] if lines is not None else ():
            x, y = rho * math.cos(theta), rho * math.sin(theta)  # Foot of the normal
            dx, dy = -math.sin(theta) * reach, math.cos(theta) * reach  # Along the line
            cv2.line(crease, (round(x - dx), round(y - dy)), (round(x + dx), round(y + dy)), 1, 3)
    ink[crease > 0] = 0

    # Cells: ink summed over the (INK_CELL / INK_THUMB)^2 thumbnail px of each cell
    n = INK_CELL // k
    ch, cw = math.ceil(th / n), math.ceil(tw / n)
    ink = np.pad(ink, ((0, ch * n - th), (0, cw * n - tw)))
    return ink.reshape(ch, n, cw, n).sum(axis=(1, 3), dtype=np.float64)


def crop(array, x0, y0, size, fill):
    """Window [..., size, size] of array at column x0, row y0; fill where it leaves the array."""
    h, w = array.shape[-2:]
    out = np.full(array.shape[:-2] + (size, size), fill, array.dtype)
    sx, sy, ex, ey = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
    if ex > sx and ey > sy:
        out[..., sy - y0 : ey - y0, sx - x0 : ex - x0] = array[..., sy:ey, sx:ex]
    return out


def area_resize(image, scale):
    """Area-averaged image whose px covers scale x scale sheet px (top-left aligned)."""
    # INTER_AREA at an integer factor k is a fast pooling path (2 ms for an A3 sheet at 200 dpi on
    # one thread, 47 ms at a fractional factor); the rest runs on the k times smaller image with
    # fx, fy given, so the mapping stays exactly 1 / scale despite the white padding
    k = max(int(scale), 1)
    if k > 1:
        h, w = image.shape
        hp, wp = math.ceil(h / k) * k, math.ceil(w / k) * k
        padded = np.pad(image, ((0, hp - h), (0, wp - w)), constant_values=255)
        image = cv2.resize(padded, (wp // k, hp // k), interpolation=cv2.INTER_AREA)
    if scale == k:
        return image
    return cv2.resize(image, None, fx=k / scale, fy=k / scale, interpolation=cv2.INTER_AREA)


def render_view(image, box, rot, scale):
    """View raster [IMAGE_SIZE, IMAGE_SIZE] uint8 of one box: letterboxed global or native crop."""
    if scale == 1:
        view = crop(image, int(box[0]), int(box[1]), IMAGE_SIZE, 255)
    else:
        small = area_resize(image, scale)
        view = crop(small, 0, 0, IMAGE_SIZE, 255)  # Top-left: view -> sheet is x * scale
    return np.ascontiguousarray(np.rot90(view, rot))


def view_transform(box, rot, scale):
    """2 x 3 affine float64 mapping sheet px to view px (crop, scale, quarter turn)."""
    s = 1 / scale
    a = np.array([[s, 0, -box[0] * s], [0, s, -box[1] * s], [0, 0, 1]])
    turn = np.array([[0, 1, 0], [-1, 0, IMAGE_SIZE], [0, 0, 1]])  # np.rot90: (x, y) -> (y, S - x)
    return (np.linalg.matrix_power(turn, int(rot)) @ a)[:2]


def invert(a):
    """Inverse of a 2 x 3 affine (view px -> sheet px for decoded predictions)."""
    return np.linalg.inv(np.vstack([a, [0, 0, 1]]))[:2]


def map_points(a, xy):
    """Points [K, 2] (any input reshapeable to it) mapped by a 2 x 3 affine."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return xy @ a[:, :2].T + a[:, 2]


def map_boxes(a, box):
    """Rotated boxes [K, 5] (cx, cy, w, h, angle) mapped by a similarity (crop, scale, turn)."""
    box = np.asarray(box, np.float64).reshape(-1, 5)
    direction = np.stack([np.cos(box[:, 4]), np.sin(box[:, 4])], axis=1) @ a[:, :2].T
    size = box[:, 2:4] * np.sqrt(abs(np.linalg.det(a[:, :2])))
    angle = np.arctan2(direction[:, 1], direction[:, 0])  # Reading direction turns with the view
    return np.column_stack([map_points(a, box[:, :2]), size, angle])


def report(what, count, limit):
    """Print once per process that a view had more targets of a kind than it has slots."""
    if (os.getpid(), what) not in _REPORTED:
        _REPORTED.add((os.getpid(), what))
        print(f"data: a view has {count} {what} > {limit} slots; {limit} kept (reported once)")


def cap(keep, rank, limit, what):
    """keep mask [K] limited to its limit entries of highest rank."""
    if keep.sum() <= limit:
        return keep
    report(what, keep.sum(), limit)
    out = np.zeros_like(keep)
    out[np.argsort(-np.where(keep, rank, -np.inf), kind="stable")[:limit]] = True
    return out


def pad(array, size, fill, what):
    """array [K, ...] padded with fill (or cut, reported) to [size, ...]."""
    if len(array) > size:
        report(what, len(array), size)
    out = np.full((size,) + array.shape[1:], fill, array.dtype)
    out[: len(array)] = array[:size]
    return out


def pad_ring(xy, vertices):
    """Ring [n, 2] padded to [vertices, 2] with collinear points, plus corner flags [vertices]."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    epsilon = 0.5
    while len(xy) > vertices:  # Douglas-Peucker keeps a subset of the vertices, in ring order
        approx = cv2.approxPolyDP(xy.astype(np.float32)[:, None], epsilon, closed=True)[:, 0]
        xy = xy[(xy.astype(np.float32)[:, None] == approx[None]).all(axis=2).any(axis=1)]
        epsilon *= 2

    # Extra points shared over the edges by length (largest remainder), k_e per edge
    n = len(xy)
    edge = np.roll(xy, -1, axis=0) - xy  # [n, 2] edge e runs from vertex e to vertex e + 1
    length = np.hypot(edge[:, 0], edge[:, 1])
    quota = (vertices - n) * length / length.sum()
    k = np.floor(quota).astype(np.int64)
    k[np.argsort(k - quota, kind="stable")[: vertices - n - k.sum()]] += 1

    # Edge e gives its vertex and k_e points at t = j / (k_e + 1), all slots at once
    count = k + 1
    e = np.repeat(np.arange(n), count)  # [vertices] edge of each slot
    j = np.arange(vertices) - np.repeat(np.cumsum(count) - count, count)
    t = j / np.repeat(count, count)
    return xy[e] + t[:, None] * edge[e], j == 0


def clip_segments(seg, box):
    """Segments [K, 4] clipped to a box (Liang-Barsky), visible fraction [K] and keep mask [K]."""
    seg = np.asarray(seg, np.float64).reshape(-1, 4)
    d = seg[:, 2:] - seg[:, :2]  # [K, 2]
    p = np.stack([-d[:, 0], d[:, 0], -d[:, 1], d[:, 1]], axis=1)  # [K, 4]
    q = np.stack(
        [seg[:, 0] - box[0], box[2] - seg[:, 0], seg[:, 1] - box[1], box[3] - seg[:, 1]], axis=1
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        r = q / p
    t0 = np.maximum(0, np.max(np.where(p < 0, r, -np.inf), axis=1))
    t1 = np.minimum(1, np.min(np.where(p > 0, r, np.inf), axis=1))
    inside = np.all((p != 0) | (q >= 0), axis=1)  # A segment parallel to a border lies inside it
    clipped = np.concatenate([seg[:, :2] + t0[:, None] * d, seg[:, :2] + t1[:, None] * d], axis=1)
    visible = np.where(inside, np.clip(t1 - t0, 0, None), 0)

    # Kept: some part inside; a cut segment also needs MIN_SEG_PX of visible length
    cut = visible < 1
    keep = inside & (t0 < t1) & ~(cut & (visible * np.hypot(d[:, 0], d[:, 1]) < MIN_SEG_PX))
    return clipped, visible, keep


def encode_view(labels, targets, view):
    """Target arrays of one view (the Batch fields of that row) from labels and dense targets."""
    # view = (kind 0 global 1 detail, box [4] sheet px, rot, scale) as in the Batch row
    kind, box, rot, scale = view
    a = view_transform(box, rot, scale)
    s = IMAGE_SIZE
    sheet = labels["sheet"]
    fields = {"meter": np.float32(sheet["scale_m_per_px"] * scale)}

    # Global view: room rings padded to POLY_VERTICES (holes are not predicted), largest kept
    if kind == 0:
        rooms = labels["rooms"]
        rings = [map_points(a, room["ring"]) for room in rooms]
        nxt = [np.roll(r, -1, axis=0) for r in rings]
        area = np.array([abs((r[:, 0] * q[:, 1] - q[:, 0] * r[:, 1]).sum()) / 2  # Shoelace
                         for r, q in zip(rings, nxt, strict=True)])
        keep = cap(np.ones(len(rooms), bool), area, POLY_QUERIES, "rooms")
        room_xy = np.zeros((POLY_QUERIES, POLY_VERTICES, 2), np.float32)
        room_type = np.full(POLY_QUERIES, -1, np.int64)
        room_corner = np.zeros((POLY_QUERIES, POLY_VERTICES), bool)
        for r, i in enumerate(np.flatnonzero(keep)):
            xy, room_corner[r] = pad_ring(rings[i], POLY_VERTICES)
            room_xy[r] = xy / s
            room_type[r] = ROOM_TYPES.index(rooms[i]["type"])
        return fields | {"room_xy": room_xy, "room_type": room_type, "room_corner": room_corner}

    # Dense targets: the target grid cut at box / TARGET_STRIDE (exact: origins lie on the grid)
    n = s // TARGET_STRIDE
    grid = np.stack([targets[name] for name in DENSE_TARGETS])  # [4, ceil(H / 4), ceil(W / 4)]
    dense = crop(grid, int(box[0]) // TARGET_STRIDE, int(box[1]) // TARGET_STRIDE, n, 0)
    fields["dense"] = np.ascontiguousarray(np.rot90(dense, rot, axes=(1, 2)))

    # Peaks: the cell from the point's sheet cell centre (exact under quarter turns) + offset
    junctions, endpoints = labels["junctions"], labels["endpoints"]
    points = np.array(junctions + endpoints, np.float64).reshape(-1, 2)
    channel = np.repeat([0, 1], [len(junctions), len(endpoints)])
    centre = (np.floor(points / TARGET_STRIDE) + 0.5) * TARGET_STRIDE
    cell = np.floor(map_points(a, centre) / TARGET_STRIDE)
    offset = np.clip(map_points(a, points) / TARGET_STRIDE - cell, 0, 0.999)  # 1 on a cell edge
    inside = np.all((cell >= 0) & (cell < n), axis=1)
    peaks = np.column_stack([cell + offset, channel])[inside].astype(np.float32)
    fields["peaks"] = pad(peaks, PEAKS_MAX, -1, "peaks")

    # Lines: wall faces, then openings, clipped to the view; cut below VISIBLE_MIN -> ignore
    openings = labels["openings"]
    walls = np.array(labels["walls"], np.float64).reshape(-1, 4)
    seg = np.concatenate([walls, np.array([o["seg"] for o in openings]).reshape(-1, 4)])
    cls = np.array([0] * len(walls) + [1 + OPENING_TYPES.index(o["type"]) for o in openings])
    line, line_visible, keep = clip_segments(map_points(a, seg).reshape(-1, 4), (0, 0, s, s))
    length = np.hypot(line[:, 2] - line[:, 0], line[:, 3] - line[:, 1])
    line_keep = cap(keep, length, LINE_QUERIES, "lines")  # Longest kept

    # Stations: axis-parallel wall faces share one per (axis, position rounded to 0.01 px)
    vertical = walls[:, 0] == walls[:, 2]
    axis_parallel = vertical | (walls[:, 1] == walls[:, 3])
    has = np.flatnonzero(axis_parallel & line_keep[: len(walls)])
    key = np.stack([vertical, np.round(np.where(vertical, walls[:, 0], walls[:, 1]), 2)], axis=1)
    stations, inverse = np.unique(key[has], axis=0, return_inverse=True)
    station = np.full(len(seg), -1, np.int64)
    station[has] = np.where(inverse.reshape(-1) < STATIONS_MAX, inverse.reshape(-1), -1)
    station_pos = (stations[:, 1] * sheet["scale_m_per_px"]).astype(np.float64)
    fields["station_pos"] = pad(station_pos, STATIONS_MAX, np.nan, "stations")
    fields["line_seg"] = pad((line[line_keep] / s).astype(np.float32), LINE_QUERIES, 0, "lines")
    fields["line_cls"] = pad(cls[line_keep].astype(np.int64), LINE_QUERIES, -1, "lines")
    fields["line_ignore"] = pad(line_visible[line_keep] < VISIBLE_MIN, LINE_QUERIES, False, "lines")
    fields["line_station"] = pad(station[line_keep], LINE_QUERIES, -1, "lines")

    # Annotations: dimension boxes on the clipped dimension line (h = tick size), text and symbol
    # boxes whose visibility is that of their centre line along the reading direction
    dims, texts, symbols = labels["dimensions"], labels["texts"], labels["symbols"]
    dim_seg = map_points(a, [d["seg"] for d in dims]).reshape(-1, 4)
    dim_line, dim_visible, dim_keep = clip_segments(dim_seg, (0, 0, s, s))
    d = dim_line[:, 2:] - dim_line[:, :2]
    tick = np.full(len(dims), DIM_TICK_MM * sheet["dpi"] / 25.4 / scale)
    dim_box = np.column_stack([
        (dim_line[:, :2] + dim_line[:, 2:]) / 2, np.hypot(d[:, 0], d[:, 1]), tick,
        np.arctan2(d[:, 1], d[:, 0]),
    ])
    box_other = map_boxes(a, [t["box"] for t in texts] + [y["box"] for y in symbols])
    half = box_other[:, 2:3] / 2 * np.stack([np.cos(box_other[:, 4]), np.sin(box_other[:, 4])], 1)
    centre_line = np.concatenate([box_other[:, :2] - half, box_other[:, :2] + half], axis=1)
    _, other_visible, other_keep = clip_segments(centre_line, (0, 0, s, s))
    anno = np.concatenate([dim_box, box_other]) / (s, s, s, s, 1)
    anno_cls = np.array(
        [0] * len(dims) + [1] * len(texts) + [2 + SYMBOL_CLASSES.index(y["class"]) for y in symbols]
    )
    ext = np.zeros((len(anno), 2, 4))
    ext[: len(dims)] = map_points(a, [d["ext"] for d in dims]).reshape(-1, 2, 4) / s
    value = np.full(len(anno), np.nan)
    value[: len(dims)] = [float(d["value_m"]) for d in dims]
    visible = np.concatenate([dim_visible, other_visible])
    anno_keep = cap(np.concatenate([dim_keep, other_keep]), -np.arange(len(anno)), ANNO_QUERIES,
                    "annotations")  # First kept
    fields["anno_box"] = pad(anno[anno_keep].astype(np.float32), ANNO_QUERIES, 0, "annotations")
    fields["anno_cls"] = pad(anno_cls[anno_keep].astype(np.int64), ANNO_QUERIES, -1, "annotations")
    fields["anno_ext"] = pad(ext[anno_keep].astype(np.float32), ANNO_QUERIES, 0, "annotations")
    fields["anno_value"] = pad(value[anno_keep], ANNO_QUERIES, np.nan, "annotations")
    fields["anno_ignore"] = pad(visible[anno_keep] < VISIBLE_MIN, ANNO_QUERIES, False,
                                "annotations")

    # Relations of REL_TYPES between kept targets: label index -> target index, else dropped
    line_of = np.where(line_keep, np.cumsum(line_keep) - 1, -1)
    anno_of = np.where(anno_keep, np.cumsum(anno_keep) - 1, -1)
    nd, nt = len(dims), len(texts)
    target = {
        "wall": line_of[: len(walls)], "opening": line_of[len(walls) :], "dimension": anno_of[:nd],
        "text": anno_of[nd : nd + nt], "symbol": anno_of[nd + nt :],
    }
    rel = [np.zeros((0, 3), np.int64)]
    for r, name in enumerate(REL_TYPES):
        _, src_type, dst_type = EDGE_TYPES[EDGE_NAMES.index(name)]
        pairs = np.array(labels["relations"].get(name, []), np.int64).reshape(-1, 2)
        src, dst = target[src_type][pairs[:, 0]], target[dst_type][pairs[:, 1]]
        ok = (src >= 0) & (dst >= 0)
        rel.append(np.column_stack([np.full(ok.sum(), r), src[ok], dst[ok]]).astype(np.int64))
    fields["rel"] = pad(np.concatenate(rel), REL_MAX, -1, "relations")
    return fields


def decode_view(fields, view):
    """Label-layout geometry in sheet px from the target arrays of one view (inverse, for tests)."""
    kind, box, rot, scale = view
    inv = invert(view_transform(box, rot, scale))
    s = IMAGE_SIZE
    if kind == 0:
        rooms = zip(fields["room_xy"], fields["room_type"], fields["room_corner"], strict=True)
        return {"rooms": [{"ring": map_points(inv, xy[corner] * s), "type": ROOM_TYPES[t]}
                          for xy, t, corner in rooms if t >= 0]}

    # Lines and peaks (ignore targets dropped)
    lines = (fields["line_cls"] >= 0) & ~fields["line_ignore"]
    seg = map_points(inv, fields["line_seg"][lines] * s).reshape(-1, 4)
    cls = fields["line_cls"][lines]
    peaks = fields["peaks"][fields["peaks"][:, 2] >= 0]
    points = map_points(inv, peaks[:, :2] * TARGET_STRIDE)

    # Annotations: a dimension's line is its box axis, texts and symbols keep their boxes
    annos = (fields["anno_cls"] >= 0) & ~fields["anno_ignore"]
    anno = fields["anno_box"][annos].astype(np.float64) * (s, s, s, s, 1)
    anno_cls = fields["anno_cls"][annos]
    half = anno[:, 2:3] / 2 * np.stack([np.cos(anno[:, 4]), np.sin(anno[:, 4])], axis=1)
    dim_seg = map_points(inv, np.concatenate([anno[:, :2] - half, anno[:, :2] + half], 1))
    ext = map_points(inv, fields["anno_ext"][annos] * s).reshape(-1, 2, 4)
    boxes = map_boxes(inv, anno)
    dim, sym = anno_cls == 0, anno_cls >= 2
    value = fields["anno_value"][annos]
    return {
        "walls": seg[cls == 0],
        "openings": [{"seg": x, "type": OPENING_TYPES[c - 1]}
                     for x, c in zip(seg[cls > 0], cls[cls > 0], strict=True)],
        "junctions": points[peaks[:, 2] == 0],
        "endpoints": points[peaks[:, 2] == 1],
        "dimensions": [{"seg": x, "ext": e, "value_m": v}
                       for x, e, v in zip(dim_seg.reshape(-1, 4)[dim], ext[dim], value[dim],
                                          strict=True)],
        "texts": [{"box": b} for b in boxes[anno_cls == 1]],
        "symbols": [{"box": b, "class": SYMBOL_CLASSES[c - 2]}
                    for b, c in zip(boxes[sym], anno_cls[sym], strict=True)],
    }


def peak_targets(peaks, h, w):
    """Heatmaps [Nd, 2, h, w] float 0-255 on the PEAK_STRIDE grid from peaks [Nd, P, 3]."""
    # The shard rule on the finer grid: round(255 exp(-d^2 / 2 PEAK_SIGMA^2)) around each point's
    # cell (d between cell centres), max over points; 255 exactly in a point's cell, nowhere else
    r = math.ceil(3 * PEAK_SIGMA)
    off = torch.arange(-r, r + 1, device=peaks.device)
    kernel = torch.exp(-(off[:, None] ** 2 + off**2) / (2 * PEAK_SIGMA**2)).mul(255).round()
    kernel = kernel.clamp(max=254)
    kernel[r, r] = 255
    n, p = torch.nonzero(peaks[..., 2] >= 0, as_tuple=True)
    cell = (peaks[n, p, :2] * (TARGET_STRIDE // PEAK_STRIDE)).floor().long()  # [K, 2] x, y
    cols = cell[:, 0, None, None] + off  # [K, 1, k]
    rows = cell[:, 1, None, None] + off[:, None]  # [K, k, 1]
    cols, rows = torch.broadcast_tensors(cols, rows)
    plane = (2 * n + peaks[n, p, 2].long())[:, None, None]  # View and channel of each point
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = torch.zeros(len(peaks) * 2 * h * w, device=peaks.device)
    index = ((plane * h + rows) * w + cols)[inside]
    out.scatter_reduce_(0, index, kernel.expand(len(n), -1, -1)[inside], "amax")
    return out.view(len(peaks), 2, h, w)


def building_subset(keys, fraction):
    """Mask [N] of the sheets whose building is in a fixed share of the buildings (nested)."""
    # Salted hash per building (shards.assign_split): a building is kept iff u < fraction, so the
    # 10 % subset lies inside the 30 % subset; whole buildings only, independent of the order
    buildings, inverse = np.unique(shards.key_buildings(keys), return_inverse=True)
    names = shards.assign_split(buildings, {"keep": fraction, "drop": 1 - fraction},
                                FRACTION_SALT)
    return (names == "keep")[inverse.reshape(-1)]


def stage_items(n, epochs, seed, first_epoch=0):
    """Items [E * n, 2] int64 (epoch, sheet): one seeded permutation per epoch of a stage."""
    # Whole batches per epoch (each epoch drops its own n % BATCH_SHEETS sheets), so no batch
    # spans two epochs; resume = items[state["item"]:], no skipped sheet is ever loaded
    per_epoch = n - n % BATCH_SHEETS
    items = [np.zeros((0, 2), np.int64)]
    for e in range(first_epoch, epochs):
        order = np.random.default_rng([seed, e]).permutation(n)[:per_epoch]
        items.append(np.stack([np.full(per_epoch, e), order], axis=1).astype(np.int64))
    return np.concatenate(items)


def open_cache(feature_dir, split, meta):
    """FeatureCache of a complete split cache whose meta equals meta, else InvalidInput."""
    feature_dir = Path(feature_dir)
    path = feature_dir / f"{split}-meta.json"
    found = orjson.loads(path.read_bytes()) if path.is_file() else None
    if found != meta:
        raise InvalidInput(f"feature cache {feature_dir} ({split}) is missing, incomplete or of "
                           f"other data or weights: run cache_features.py (found {found}, "
                           f"need {meta})")
    views = np.load(feature_dir / f"{split}-views.npy").reshape(meta["sheets"], -1, 6)
    sheets, boxes, rot = views[:, 0, 0], views[..., 1:5], views[..., 5]
    return FeatureCache(feature_dir / f"{split}.npy", sheets.astype(np.int64), boxes,
                        rot.astype(np.int64))


def stack_field(rows, name):
    """One Batch field as a tensor from the target fields of the given view rows."""
    return torch.from_numpy(np.stack([row[3][name] for row in rows]))


def load_batch(items, index, mode, cache=None):
    """Collate function run in the workers: read, decode, cut views and encode targets -> Batch."""
    # mode "images": random views per (epoch, sheet); "eval": fixed views per sheet, the views
    # the feature cache holds ([SEED, sheet], CACHE_CROPS crops); "cached": the views and
    # features of the feature cache, item i = cached sheet i
    items = np.asarray(items, np.int64).reshape(-1, 2)
    n_detail = DETAIL_CROPS if mode == "images" else CACHE_CROPS  # open_cache checked the crops
    views, keys = ([], []), []  # Global and detail rows: (view, sheet in batch, raster, fields)
    for g, (epoch, i) in enumerate(items):
        # Per-item seed: views do not depend on worker scheduling (exact resume)
        generator = np.random.default_rng([SEED, epoch, i] if mode == "images" else [SEED, i])
        cached = mode == "cached"
        sheet, fixed = (cache.sheets[i], (cache.boxes[i], cache.rot[i])) if cached else (i, None)
        sample = read_sheet(index, sheet, ("image", "targets", "labels"))
        openings = sample["labels"]["openings"] if mode == "images" else ()
        boxes, rot, scale = view_boxes(sample["image"], generator, n_detail, fixed,
                                       openings=openings)
        for j in range(1 + n_detail):
            view = (int(j > 0), boxes[j], rot[j], scale[j])
            raster = render_view(sample["image"], boxes[j], rot[j], scale[j])
            fields = encode_view(sample["labels"], sample["targets"], view)
            views[view[0]].append((view, g, raster, fields))
        keys.append(sample["key"])
    glob, det = views
    rows = glob + det

    # Cached features: rows of the cache in batch order (globals, then crops sheet-major)
    features = None
    if mode == "cached":
        cache_rows = items[:, 1:] * (1 + n_detail) + np.arange(1 + n_detail)  # [G, 1 + crops]
        order = np.concatenate([cache_rows[:, 0], cache_rows[:, 1:].ravel()])
        features = torch.from_numpy(opened(cache.path, "npy")[order])  # One copy, float16

    fields = {name: stack_field(det, name) for name in DETAIL_FIELDS}
    fields |= {name: stack_field(glob, name) for name in GLOBAL_FIELDS}
    return Batch(
        image=torch.from_numpy(np.stack([row[2] for row in rows])[:, None]),
        view=torch.tensor([row[0][0] for row in rows]),
        box=torch.from_numpy(np.stack([row[0][1] for row in rows]).astype(np.float32)),
        rot=torch.tensor([int(row[0][2]) for row in rows]),
        sheet=torch.tensor([row[1] for row in rows]),
        scale=torch.tensor([row[0][3] for row in rows], dtype=torch.float32),
        meter=stack_field(rows, "meter"),
        features=features,
        keys=keys,
        epoch_item=torch.from_numpy(items),
        **fields,
    )


def init_worker(worker_id):
    """One OpenCV thread per DataLoader worker (the workers are the parallelism)."""
    cv2.setNumThreads(1)


def make_loader(index, items, mode, train, cache=None):
    """torch DataLoader over items with load_batch as collate function."""
    return DataLoader(
        items,
        batch_size=BATCH_SHEETS,
        shuffle=False,  # Items are pre-shuffled per epoch (stage_items)
        num_workers=NUM_WORKERS,
        collate_fn=functools.partial(load_batch, index=index, mode=mode, cache=cache),
        pin_memory=DEVICE.type == "cuda",  # Pinned batches -> non_blocking copies overlap the step
        drop_last=train,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=PREFETCH if NUM_WORKERS > 0 else None,
        worker_init_fn=init_worker,
    )


def gpu_augment(x, generator):
    """Photometric augmentation of a float view batch [N, 1, S, S] on the GPU (training only)."""
    n, _, h, w = x.shape
    ranges = (AUG_CONTRAST, AUG_GAMMA, AUG_INK, AUG_PAPER, AUG_BLUR, AUG_NOISE, AUG_JPEG_STEP)
    ranges += ((0, 1),)  # Coin of the JPEG-like quantisation
    lo, hi = torch.tensor(ranges, device=x.device).T[..., None, None, None, None]  # [8, 1, 1, 1, 1]
    u = torch.rand(len(ranges), n, 1, 1, 1, device=x.device, generator=generator)
    contrast, gamma, ink, paper, sigma, noise, step, coin = lo + u * (hi - lo)  # Each [N, 1, 1, 1]

    # Tone: gamma and contrast about mid-grey, then black -> ink grey and white -> paper tone
    x = ((x.clamp(0, 1) ** gamma - 0.5) * contrast + 0.5).clamp_(0, 1)
    x = ink + (paper - ink) * x

    # Blur: separable Gaussian, one kernel per view (depthwise conv, groups=N)
    r = math.ceil(3 * AUG_BLUR[1])
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(t**2) / (2 * sigma.view(n, 1).clamp(min=1e-3) ** 2))  # [N, 2r + 1]
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    y = F.pad(x.reshape(1, n, h, w), (r, r, r, r), mode="replicate")
    y = F.conv2d(y, kernel.view(n, 1, 1, -1), groups=n)  # Rows
    x = F.conv2d(y, kernel.view(n, 1, -1, 1), groups=n).view(n, 1, h, w)  # Columns

    # JPEG-like: orthonormal 8 x 8 DCT per block, coefficient (u, v) quantised by step (1 + u + v)
    k = torch.arange(8, device=x.device, dtype=x.dtype)
    dct = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / 16) * math.sqrt(2 / 8)
    dct[0] /= math.sqrt(2)
    blocks = x.reshape(n, h // 8, 8, w // 8, 8).transpose(2, 3)  # [N, H / 8, W / 8, 8, 8]
    q = step.view(n, 1, 1, 1, 1) * (1 + k[:, None] + k[None, :])  # [N, 1, 1, 8, 8]
    coef = torch.round(dct @ blocks @ dct.T / q) * q
    jpeg = (dct.T @ coef @ dct).transpose(2, 3).reshape(n, 1, h, w)
    x = torch.where(coin < AUG_JPEG_P, jpeg, x)

    # Sensor noise
    x = x + noise * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return x.clamp_(0, 1).contiguous(memory_format=torch.channels_last)


def scan_augment(image, labels, targets, generator):
    """Scan-like corruption with exact labels: perspective, shading, folds, stamps, JPEG."""
    # TODO PF-34 (M5): Robustness to real scans
    # How: H = small random homography (corners moved <= 2 % of the side); cv2.warpPerspective of
    # How: the image (INTER_LINEAR, white border), masks with INTER_NEAREST, label points by
    # How: cv2.perspectiveTransform; heatmaps re-rendered from the moved points (HEATMAP_SIGMA)
    # How: shading: low-frequency multiplicative field; folds: dark lines with blur; stamps and
    # How: handwriting overlays from a rights-cleared texture set; JPEG via cv2.imencode quality
    # How: 30-90; applied in load_batch with probability SCAN_P (new setting at M5)
    # Fast: runs in the workers on the native raster before views are cut
    # Test: TU-PF-13
    raise NotImplementedError


def divider_targets(truth, shape):
    """Boundary targets with own classes for room dividers without a wall and glass partitions."""
    # TODO PF-38 (M2): Divider and glass-partition classes (Study A errors: merged open plans)
    # How: from the generator truth (GEN-29): virtual walls (dash-dot zone lines) and partitions
    # How:   thinner than WALL_MIN_MM drawn as single lines -> two extra boundary channels
    # How: rooms on both sides stay separate rooms in the room targets (the Study A finding: one
    # How:   merged polygon for living room, kitchenette and hall)
    # How: decode: a divider channel splits rooms like the boundary map; its rooms carry the flag
    # How:   so the review shows them as proposals (ADR-018)
    # Fast: drawn with the wall targets in the same cv2 pass
    # Test: TU-PF-82
    raise NotImplementedError
