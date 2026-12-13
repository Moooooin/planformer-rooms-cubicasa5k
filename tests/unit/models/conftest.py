"""Tiny PlanFormer shard datasets: FX-02 drawn on small sheets (the pf fixture)."""

import math
from collections import namedtuple

import numpy as np
import pytest

from trajanos.models import shards

TINY_PX_PER_M = 36.0  # Tiny sheets: FX-02 at 1:100 and 91.44 dpi; partition 0.115 m -> 4 px
TINY_MARGINS = ((64, 64), (48, 80), (80, 44), (60, 72), (72, 56), (56, 60))  # Sheet px offsets
TINY_SIZE = (440, 304)  # Sheet px (w, h); FX-02 plus its dimension chains fits with every margin
FX02_DEPTH_M = 4.49  # Model y (north up) -> sheet y (down)

# FX-02 (tests/fixtures/README.md) in model metres: 14 wall faces, 12 junctions, 4 free ends
FX02_WALLS = (
    (0, 0, 8.615, 0), (8.615, 0, 8.615, 4.49), (8.615, 4.49, 0, 4.49), (0, 4.49, 0, 0),
    (0.365, 0.365, 4.125, 0.365), (4.125, 0.365, 4.125, 0.99), (4.125, 1.875, 4.125, 4.125),
    (4.125, 4.125, 0.365, 4.125), (0.365, 4.125, 0.365, 0.365),
    (4.24, 0.365, 8.25, 0.365), (8.25, 0.365, 8.25, 4.125), (8.25, 4.125, 4.24, 4.125),
    (4.24, 4.125, 4.24, 1.875), (4.24, 0.99, 4.24, 0.365),
)
FX02_JUNCTIONS = (
    (0, 0), (8.615, 0), (8.615, 4.49), (0, 4.49), (0.365, 0.365), (4.125, 0.365),
    (4.125, 4.125), (0.365, 4.125), (4.24, 0.365), (8.25, 0.365), (8.25, 4.125), (4.24, 4.125),
)
FX02_ENDPOINTS = ((4.125, 0.99), (4.125, 1.875), (4.24, 0.99), (4.24, 1.875))
FX02_RECTS = (  # Wall rects drawn on the raster, the door rect is cut out of the partition
    (0, 0, 8.615, 0.365), (0, 4.125, 8.615, 4.49), (0, 0, 0.365, 4.49), (8.25, 0, 8.615, 4.49),
    (4.125, 0.365, 4.24, 4.125),
)
FX02_DOOR = (4.125, 0.99, 4.24, 1.875)
FX02_ROOMS = (((0.365, 0.365, 4.125, 4.125), "living"), ((4.24, 0.365, 8.25, 4.125), "bedroom"))
# Chains: (fixed coordinate, axis of the stations, stations, written values)
FX02_CHAINS = (
    (-1.0, 0, (0, 0.365, 4.125, 4.24, 8.25, 8.615), ("0.365", "3.76", "0.115", "4.01", "0.365")),
    (-1.5, 0, (0, 8.615), ("8.615",)),
    (-1.0, 1, (0, 0.365, 4.125, 4.49), ("0.365", "3.76", "0.365")),
    (3.5, 1, (0.365, 0.99, 1.875, 4.125), ("0.625", "0.885", "2.25")),
)

# Loader functions handed to tests by the pf fixture
Tiny = namedtuple("Tiny", "labels sample dataset")


def fx02_labels(px, key, size, dpi, px_per_m):
    """labels.json dict of FX-02 with every model point (x, y) in metres mapped by px(x, y)."""
    def seg(x0, y0, x1, y1):
        return [*px(x0, y0), *px(x1, y1)]

    # Dimensions with extension lines (from 0.2 m off the plan to 0.1 m past the line) and texts
    dims, texts = [], []
    for chain, (at, axis, stations, values) in enumerate(FX02_CHAINS):
        for a, b, value in zip(stations[:-1], stations[1:], values, strict=True):
            if axis == 0:  # Horizontal line at y = at below the plan, stations along x
                ends = ((a, at), (b, at))
                ext = [seg(x, -0.2, x, at - 0.1) for x in (a, b)]
                mid, angle = ((a + b) / 2, at + 0.15), 0.0
            else:  # Vertical line at x = at; interior chains get short ticks on the faces
                ends = ((at, a), (at, b))
                start, end = (-0.2, at - 0.1) if at < 0 else (at + 0.1, at - 0.1)
                ext = [seg(start, y, end, y) for y in (a, b)]
                mid, angle = (at - 0.15, (a + b) / 2), -math.pi / 2  # Reads bottom to top
            dims.append({"seg": seg(*ends[0], *ends[1]), "ext": ext, "text": len(texts),
                         "value_m": value, "chain": chain})
            texts.append({"box": [*px(*mid), 0.4 * px_per_m, 0.12 * px_per_m, angle],
                          "string": value.replace(".", ","), "kind": "dimension"})
    for (x0, y0, x1, y1), name in FX02_ROOMS:
        texts.append({"box": [*px((x0 + x1) / 2, (y0 + y1) / 2), 1.0 * px_per_m,
                              0.15 * px_per_m, 0.0], "string": name, "kind": "room_name"})

    rooms = [{"ring": [px(x0, y0), px(x1, y0), px(x1, y1), px(x0, y1)], "holes": [], "type": t}
             for (x0, y0, x1, y1), t in FX02_ROOMS]
    relations = {
        "hosts": [[5, 0], [6, 0], [12, 0], [13, 0]],
        "touches": [[k, 0] for k in range(5)] + [[6, 3], [7, 3], [8, 3]],
        "touches_opening": [[10, 0]],
        "labels": [[k, k] for k in range(len(dims))],
        "chain": [[0, 1], [1, 2], [2, 3], [3, 4], [6, 7], [7, 8], [9, 10], [10, 11]],
        "parallel": [[0, 4], [0, 9], [1, 10], [2, 7], [2, 11], [3, 8], [5, 13], [6, 12]],
        "orthogonal": [[0, 1], [1, 2], [2, 3], [3, 0], [4, 8], [9, 10]],
    }
    sheet = {"key": key, "building": key.split("_")[0], "split": "train", "dpi": dpi,
             "size": list(size), "plot_scale": 100, "plan_type": "floor", "style": "office_a",
             "scale_m_per_px": 1 / px_per_m, "format": shards.FORMAT_VERSION}
    return {
        "sheet": sheet,
        "walls": [seg(*w) for w in FX02_WALLS],
        "openings": [{"seg": seg(4.1825, 0.99, 4.1825, 1.875), "type": "door"}],
        "junctions": [px(*p) for p in FX02_JUNCTIONS],
        "endpoints": [px(*p) for p in FX02_ENDPOINTS],
        "rooms": rooms,
        "dimensions": dims,
        "texts": texts,
        "symbols": [{"box": [*px(7.5, 3.5), 0.4 * px_per_m, 0.4 * px_per_m, 0.0],
                     "class": "north_arrow"}],
        "relations": relations,
    }


def tiny_sample(i, key=None):
    """Sample dict of tiny sheet i: FX-02 snapped to the 4 px target grid, exact dense targets."""
    ox, oy = TINY_MARGINS[i % len(TINY_MARGINS)]
    stride = shards.TARGET_STRIDE

    def px(x, y):
        return [round((ox + x * TINY_PX_PER_M) / stride) * stride,
                round((oy + (FX02_DEPTH_M - y) * TINY_PX_PER_M) / stride) * stride]

    w, h = TINY_SIZE
    key = key or f"b{i:06d}_s01_v00"
    labels = fx02_labels(px, key, (w, h), 91.44, TINY_PX_PER_M)

    # Raster: wall rects black, door cut out; masks = covered share of each 4 x 4 cell
    walls = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in FX02_RECTS:
        (ax, ay), (bx, by) = px(x0, y1), px(x1, y0)
        walls[ay:by, ax:bx] = True
    door = np.zeros((h, w), bool)
    (ax, ay), (bx, by) = px(FX02_DOOR[0], FX02_DOOR[3]), px(FX02_DOOR[2], FX02_DOOR[1])
    door[ay:by, ax:bx] = True
    walls &= ~door
    cells = (h // stride, stride, w // stride, stride)
    targets = {
        "wall": np.round(255 * walls.reshape(cells).mean(axis=(1, 3))).astype(np.uint8),
        "opening": np.round(255 * door.reshape(cells).mean(axis=(1, 3))).astype(np.uint8),
    }

    # Heatmaps: Gaussian of HEATMAP_SIGMA cells, 255 exactly in the cell that holds a point
    centre_x = np.arange(w // stride) + 0.5
    centre_y = np.arange(h // stride) + 0.5
    for name in ("junction", "endpoint"):
        heat = np.zeros((h // stride, w // stride))
        points = np.array(labels[f"{name}s"], np.float64) / stride
        for x, y in points:
            d2 = (centre_x[None, :] - x) ** 2 + (centre_y[:, None] - y) ** 2
            heat = np.maximum(heat, np.minimum(254, np.round(255 * np.exp(-d2 / 4.5))))
        heat[np.floor(points[:, 1]).astype(int), np.floor(points[:, 0]).astype(int)] = 255
        targets[name] = heat.astype(np.uint8)
    image = np.where(walls, 0, 255).astype(np.uint8)
    return {"key": key, "image": image, "targets": targets, "labels": labels}


def tiny_dataset(root, counts):
    """Write a dataset folder with counts[split] tiny sheets per split (one shard each)."""
    entries, buildings, i = {}, {}, 0
    for split, count in counts.items():
        samples = []
        for _ in range(count):
            sample = tiny_sample(i)
            sample["labels"]["sheet"]["split"] = split
            buildings[sample["labels"]["sheet"]["building"]] = split
            samples.append(sample)
            i += 1
        name = f"shard-{split}-00000.tar"
        entries[name] = shards.write_shard(root / name, samples) | {"split": split}
    meta = {"dataset": "tiny", "code": "test", "generator": {"config_hash": "", "seed": 0},
            "licence": "own"}
    shards.write_manifest(root, entries, buildings, meta)
    return root


@pytest.fixture
def pf():
    """Tiny-sheet loaders: pf.labels (FX-02 labels by a point map), pf.sample, pf.dataset."""
    return Tiny(fx02_labels, tiny_sample, tiny_dataset)
