"""Room-stage inference on any plan image: registered weights, rooms and openings in image px."""

import numpy as np
import torch
from PIL import Image

from trajanos.core.errors import InvalidInput
from trajanos.models import registry
from trajanos.models.config import DEVICE
from trajanos.models.planformer import engine, rooms
from trajanos.models.planformer.config import ROOM_CATEGORIES, ROOM_FRAME, ROOM_INPUT

MODEL_NAME = "planformer_rooms"  # Registry name (research/experiments/planformer_rooms.py)
PAD = 255  # White padding, as the official ResizeAndPad of the CubiCasa5K loader
OPENING_TYPES = {9: "window", 10: "door"}  # Opening categories (config.ROOM_OPENINGS)
# Settings the weights and their decode depend on; the current config must equal the registered
INFER_SETTINGS = (
    "ROOM_BACKBONE", "ROOM_INPUT", "ROOM_FRAME", "ROOM_UPSAMPLE", "ROOM_STEM_DIM",
    "ROOM_DEC_DIMS", "ROOM_CATEGORIES", "ROOM_OPENINGS", "ROOM_LAMBDA_BOUNDARY", "ROOM_TTA",
)


def load_model(version=None):
    """RoomNet in eval mode on DEVICE with its registered decode (licence checked by registry)."""
    # The registry refuses research_only weights in product mode (CubiCasa5K is CC BY-NC-SA)
    meta = registry.model_meta(MODEL_NAME, version)
    state = registry.load_weights(MODEL_NAME, meta["version"])
    current = engine.config_snapshot()
    changed = [k for k in INFER_SETTINGS if meta["config"].get(k) != current[k]]
    if changed:
        raise InvalidInput(f"{MODEL_NAME} {meta['version']} was trained with other settings "
                           f"{changed}; run it with TRAJANOS_EXPERIMENT={meta['experiment']}")
    model = rooms.RoomNet(meta["backbone"], pretrained=False)
    model.load_state_dict(state)
    model = model.to(DEVICE, memory_format=torch.channels_last).eval()
    model.version, model.decode, model.tta = meta["version"], meta["decode"], current["ROOM_TTA"]
    return model


def frame_geometry(height, width, size):
    """(scale x, scale y, left, top) of the official ResizeAndPad of an image to size px."""
    scale = min(size / height, size / width)
    new_h, new_w = int(height * scale), int(width * scale)  # Floored, as the official code
    return new_w / width, new_h / height, (size - new_w) // 2, (size - new_h) // 2


def to_frame(image, size):
    """RGB [size, size, 3] uint8: aspect kept, bicubic (PIL), centred on white, as Raster2Seq."""
    rgb = np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image
    sx, sy, left, top = frame_geometry(*rgb.shape[:2], size)
    new_w, new_h = round(sx * rgb.shape[1]), round(sy * rgb.shape[0])
    frame = np.full((size, size, 3), PAD, np.uint8)
    resized = Image.fromarray(np.ascontiguousarray(rgb)).resize((new_w, new_h), Image.BICUBIC)
    frame[top:top + new_h, left:left + new_w] = np.asarray(resized)
    return frame


def predict_plan(model, image):
    """Rooms (polygon, category, type) and openings of one plan image, in its own px."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3) \
            or (image.ndim == 3 and image.shape[2] != 3):
        raise InvalidInput(f"a plan image is [H, W] or [H, W, 3] uint8, got "
                           f"{getattr(image, 'dtype', type(image).__name__)} "
                           f"{getattr(image, 'shape', '')}")

    # The network sees ROOM_INPUT px; maps, decode and polygons live in the ROOM_FRAME frame
    maps = rooms.predict(model, to_frame(image, ROOM_INPUT)[None], model.tta)[0]
    found = rooms.decode(maps, model.decode)
    sx, sy, left, top = frame_geometry(*image.shape[:2], ROOM_FRAME)

    def back(points):
        """Frame px -> image px (inverse of the resize and pad)."""
        xy = (np.asarray(points, dtype=np.float64) - [left, top]) / [sx, sy]
        return xy.tolist()

    return {
        "rooms": [{"polygon": back(r["polygon"]), "category": r["category"],
                   "type": ROOM_CATEGORIES[r["category"]]} for r in found["rooms"]],
        "openings": [{"line": back(o["polygon"]), "category": o["category"],
                      "type": OPENING_TYPES[o["category"]]} for o in found["openings"]],
        "model": f"{MODEL_NAME}@{model.version}",
    }
