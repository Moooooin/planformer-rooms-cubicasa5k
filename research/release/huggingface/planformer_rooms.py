"""PlanFormer room stage: floor-plan rasters -> room polygons with types, windows and doors."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import ndimage
from torch import nn
from torchvision.models import convnext_small, convnext_tiny

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
DINOV3 = ("dinov3_vits16", "dinov3_vitb16")
# ConvNeXt encoders tapped after each of their four stages (strides 4, 8, 16, 32): torchvision's
# architecture, or transformers' DINOv3ConvNextModel of DINOV3_CONVNEXT_ARCH
CONVNEXT = {"convnext_tiny": convnext_tiny, "convnext_small": convnext_small}
DINOV3_CONVNEXT = ("dinov3_convnext_tiny",)
CONVNEXT_DIMS = (96, 192, 384, 768)  # Channels after the four stages (all ConvNeXt encoders)
DINOV3_CONVNEXT_ARCH = {"depths": [3, 3, 9, 3], "hidden_sizes": list(CONVNEXT_DIMS),
                        "hidden_act": "gelu", "layer_norm_eps": 1e-6, "drop_path_rate": 0.0,
                        "num_channels": 3}  # ConvNeXt-T, as trajanos rooms.DINOV3_CONVNEXT_ARCH
# uint8 maps of predict_maps: semantic class (0 background, room category + 1), then boundary,
# window, door and corner probabilities * 255, then the corner offsets dx, dy * 255 (px centres at
# integers: a vertex v lies in cell round(v) at offset v + 0.5 - cell in [0, 1))
MAPS = ("semantic", "boundary", "window", "door", "corner", "dx", "dy")


def conv_norm(in_dim, out_dim, kernel, stride=1):
    """Conv2d without bias + GroupNorm of 8 channels per group."""
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel, stride, kernel // 2, bias=False),
        nn.GroupNorm(out_dim // 8, out_dim),
    )


class ResBlock(nn.Module):
    """Two 3x3 convs with GroupNorm(8) and a residual connection."""

    def __init__(self, dim):
        """Residual branch conv-GN-GELU-conv-GN."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
        )

    def forward(self, x):
        """GELU(x + body(x)), same shape as x."""
        return F.gelu(x + self.body(x))


class DINOv3Taps(nn.Module):
    """Hugging Face DINOv3 ViT parts with the get_intermediate_layers call of the official code."""

    def __init__(self, vit, patch):
        """Patch and register embeddings, RoPE, blocks and final norm of a DINOv3ViTModel."""
        super().__init__()
        self.embeddings = vit.embeddings
        self.rope = vit.rotary_emb
        self.blocks = vit.model.layer
        self.norm = vit.norm
        self.prefix = 1 + vit.config.num_register_tokens  # Class token, then the register tokens
        self.patch = patch

    def get_intermediate_layers(self, x, n, reshape=True, return_class_token=True, norm=True):
        """(map [N, C, H / 16, W / 16], class token [N, C]) per block in n, as the official call."""
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        tokens = self.embeddings(x)  # [N, prefix + h w, C]
        position = self.rope(x)
        out = []
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, position_embeddings=position)
            if i in n:
                y = self.norm(tokens) if norm else tokens
                maps = y[:, self.prefix:].transpose(1, 2).reshape(len(x), -1, h, w)
                out.append((maps, y[:, 0]))
        return tuple(out)


class Backbone(nn.Module):
    """DINOv3 ViT giving its BACKBONE_TAPS block outputs as [N, C, H / 16, W / 16] maps."""

    def __init__(self, settings):
        """Untrained DINOv3ViTModel of DINOV3_ARCH; the weights come from model.safetensors."""
        from transformers import DINOv3ViTConfig, DINOv3ViTModel  # Only DINOv3 backbones need it

        super().__init__()
        vit = DINOv3ViTModel(DINOv3ViTConfig(**settings["DINOV3_ARCH"]))
        self.vit = DINOv3Taps(vit, settings["PATCH"])
        self.taps = tuple(settings["BACKBONE_TAPS"])
        self.register_buffer("mean", torch.tensor(settings["PIXEL_MEAN"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(settings["PIXEL_STD"]).view(1, 3, 1, 1))

    def forward(self, x):
        """Layer maps (list of [N, C, H / 16, W / 16]) and pooled token [N, C] of x [N, 3, H, W]."""
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        out = self.vit.get_intermediate_layers(
            x, n=self.taps, reshape=True, return_class_token=True, norm=True
        )
        return [o[0] for o in out], out[-1][1]


class Encoder(nn.Module):
    """ROOM_BACKBONE as maps at strides 4, 8, 16, 32 of its input; channels in self.dims."""

    def __init__(self, settings):
        """ConvNeXt (torchvision or DINOv3, four stages), DINOv3 ViT with a pyramid, or "none"."""
        super().__init__()
        self.name = settings["ROOM_BACKBONE"]
        self.register_buffer("mean", torch.tensor(settings["PIXEL_MEAN"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(settings["PIXEL_STD"]).view(1, 3, 1, 1))
        if self.name in CONVNEXT:
            self.net = CONVNEXT[self.name](weights=None).features  # Stem, stage 1, down, ...
            self.taps, self.dims = (1, 3, 5, 7), CONVNEXT_DIMS
        elif self.name in DINOV3_CONVNEXT:
            # Only DINOv3 backbones need transformers
            from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

            net = DINOv3ConvNextModel(DINOv3ConvNextConfig(**DINOV3_CONVNEXT_ARCH))
            self.net = net.model.stages  # Down + blocks per stage; the final norm is not used
            self.taps, self.dims = (0, 1, 2, 3), CONVNEXT_DIMS
        elif self.name in DINOV3:
            # Four ViT blocks at stride 16 -> strides 4, 8, 16, 32 (ViTDet-style simple pyramid)
            self.net = Backbone(settings)  # Normalises its input itself
            c = settings["EMBED_DIM"]
            self.dims = (c // 4, c // 2, c, c)
            self.adapt = nn.ModuleList([
                nn.Sequential(nn.ConvTranspose2d(c, c // 2, 2, 2), nn.GroupNorm(8, c // 2),
                              nn.GELU(), nn.ConvTranspose2d(c // 2, c // 4, 2, 2)),
                nn.ConvTranspose2d(c, c // 2, 2, 2),
                nn.Identity(),
                nn.MaxPool2d(2),
            ])
        else:  # "none": a small CNN without pretrained weights
            dims = (32, 64, 96, 128, 128)
            self.net = nn.Sequential(*(
                nn.Sequential(conv_norm(a, b, 3, stride=2), nn.GELU(), ResBlock(b))
                for a, b in zip((3,) + dims[:-1], dims, strict=True)))
            self.taps, self.dims = (1, 2, 3, 4), dims[1:]

    def forward(self, x):
        """Maps [s4, s8, s16, s32] of images x [N, 3, H, W] in [0, 1] (H, W multiples of 32)."""
        if self.name in DINOV3:
            maps, _ = self.net(x)  # 4 x [N, C, H / 16, W / 16]
            return [layer(m) for layer, m in zip(self.adapt, maps, strict=True)]
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in self.taps:
                out.append(x)
        return out


class RoomNet(nn.Module):
    """Encoder, stride-2 RGB stem and UNet decoder to the logit maps at ROOM_FRAME."""

    def __init__(self, config):
        """Layers sized by the settings of config.json (ROOM_STEM_DIM, ROOM_DEC_DIMS, ...)."""
        super().__init__()
        settings = config["settings"]
        self.config = config
        self.classes = 1 + len(settings["ROOM_CATEGORIES"])  # Background, then category + 1
        self.encoder = Encoder(settings)
        d = settings["ROOM_STEM_DIM"]
        self.stem = nn.Sequential(nn.Conv2d(3, d, 3, 2, 1), nn.GroupNorm(8, d), nn.GELU(),
                                  ResBlock(d))
        d32, d16, d8, d4, d2 = settings["ROOM_DEC_DIMS"]
        e4, e8, e16, e32 = self.encoder.dims
        self.bottom = nn.Sequential(conv_norm(e32, d32, 1), nn.GELU())
        self.decoder = nn.ModuleList(
            nn.Sequential(conv_norm(a, b, 3), nn.GELU(), ResBlock(b))
            for a, b in zip((d32 + e16, d16 + e8, d8 + e4, d4 + d), (d16, d8, d4, d2), strict=True))
        out = self.classes + len(MAPS) - 1  # Semantic logits, then one per map after it
        self.head = nn.Sequential(conv_norm(d2, d2, 3), nn.GELU(), nn.Conv2d(d2, out, 1))

    def forward(self, x):
        """Logits [N, OUT, ROOM_FRAME, ROOM_FRAME] of images x [N, 3, S, S] in [0, 1]."""
        settings = self.config["settings"]
        frame = settings["ROOM_FRAME"]
        size = frame * settings["ROOM_UPSAMPLE"]
        if x.shape[-1] != size:  # 256 input -> 512: walls of 1-2 px survive the stride-4 stem
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        s4, s8, s16, s32 = self.encoder(x)
        y = self.bottom(s32)
        for block, skip in zip(self.decoder, (s16, s8, s4, self.stem(x)), strict=True):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = torch.cat([y, skip], dim=1)
            y = block(y)
        y = self.head(y)  # [N, OUT, size / 2, size / 2]
        if y.shape[-1] != frame:
            y = F.interpolate(y, size=(frame, frame), mode="bilinear", align_corners=False)
        return y


def load(path: str | Path, device: str | torch.device | None = None) -> RoomNet:
    """RoomNet with config.json and model.safetensors of a local folder or a Hub repository id."""
    folder = Path(path)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download  # Only to fetch a Hub repository

        folder = Path(snapshot_download(str(path)))
    config = json.loads((folder / "config.json").read_text())
    device = torch.device(device) if device is not None else DEVICE
    model = RoomNet(config).to(device, memory_format=torch.channels_last)
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    return model.eval()


def autocast_settings(device, amp):
    """(enabled, dtype) of the autocast as in training: bfloat16 or float16 on CUDA, else off."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return amp, torch.bfloat16
    if device.type == "cuda":
        return amp, torch.float16
    return False, torch.float32


def dihedral(x, k):
    """Maps [N, C, H, W] under dihedral transform k (transpose, then flip x, flip y)."""
    if k >= 4:
        x = x.transpose(-1, -2)
    if k & 1:
        x = x.flip(-1)
    if k & 2:
        x = x.flip(-2)
    return x


def undo(p, k):
    """Probability maps [N, OUT, F, F] of a k-transformed input back in the input frame."""
    # Spatial inverse (flips, then transpose); offsets are positions inside their cell: a flip
    # turns o into 1 - o along its axis, the transpose swaps dx and dy
    if k & 2:
        p = p.flip(-2)
    if k & 1:
        p = p.flip(-1)
    if k >= 4:
        p = p.transpose(-1, -2)
    dx, dy = p[:, -2:-1], p[:, -1:]
    if k & 2:
        dy = 1 - dy
    if k & 1:
        dx = 1 - dx
    if k >= 4:
        dx, dy = dy, dx
    return torch.cat([p[:, :-2], dx, dy], dim=1)


@torch.inference_mode()
def predict_maps(model: RoomNet, images: np.ndarray, tta: bool | None = None) -> np.ndarray:
    """uint8 maps [N, 7, F, F] (MAPS) of uint8 RGB images [N, S, S, 3]; dihedral mean if tta."""
    # TTA: the 8 transforms of each batch in turn, probabilities mapped back and averaged
    settings = model.config["settings"]
    tta = model.config["tta"] if tta is None else tta
    device = next(model.parameters()).device
    enabled, dtype = autocast_settings(device, settings["AMP"])
    classes, batch = model.classes, settings["ROOM_BATCH"]
    views = range(8 if tta else 1)
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.array(images[i : i + batch])).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255)
        total = 0
        for k in views:
            with torch.autocast(device.type, dtype=dtype, enabled=enabled):
                z = model(dihedral(x, k).contiguous(memory_format=torch.channels_last)).float()
            p = torch.cat([z[:, :classes].softmax(dim=1), torch.sigmoid(z[:, classes:])], dim=1)
            total = total + undo(p, k)
        p = total / len(views)  # [B, OUT, F, F]
        maps = torch.cat([p[:, :classes].argmax(dim=1, keepdim=True).float(),
                          (p[:, classes:] * 255).round()], dim=1)
        out.append(maps.to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def area(xy):
    """Shoelace area of a ring [V, 2]."""
    x, y = np.asarray(xy, np.float64).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def corner_peaks(maps, t):
    """Corner peaks [K, 2] (x, y): 3 x 3 maxima of the heatmap >= t, with their offsets."""
    heat = maps[4]
    peak = (heat == cv2.dilate(heat, np.ones((3, 3), np.uint8))) & (heat >= t * 255)
    y, x = np.nonzero(peak)
    return np.stack([x + maps[5, y, x] / 255 - 0.5, y + maps[6, y, x] / 255 - 0.5], axis=1)


def drop_collinear(xy, degrees):
    """Ring without repeated vertices and, flattest first, vertices turning less than degrees."""
    while len(xy) > 3:
        a, b = xy - np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0) - xy
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        if (la < 0.5).any():
            xy = np.delete(xy, np.argmin(la), axis=0)
            continue
        turn = np.degrees(np.arccos(np.clip((a * b).sum(1) / (la * lb), -1, 1)))
        i = np.argmin(turn)
        if turn[i] >= degrees:
            break
        xy = np.delete(xy, i, axis=0)
    return xy


def simplify(xy, peaks, p):
    """Ring [V, 2] snapped to corner peaks, without collinear vertices, near-axis edges straight."""
    if p["snap_px"] > 0 and len(peaks):
        d = np.linalg.norm(xy[:, None] - peaks[None], axis=2)  # [V, K]
        j = d.argmin(axis=1)
        near = d[np.arange(len(xy)), j] <= p["snap_px"]
        xy = np.where(near[:, None], peaks[j], xy)
    xy = drop_collinear(xy, p["collinear_deg"])
    if p["manhattan_deg"] > 0:  # Edge by edge: a vertex takes x from one edge, y from the other
        for i in range(len(xy)):
            j = (i + 1) % len(xy)
            dx, dy = np.abs(xy[j] - xy[i])
            angle = math.degrees(math.atan2(dy, dx))  # 0 = horizontal
            if angle <= p["manhattan_deg"]:
                xy[[i, j], 1] = (xy[i, 1] + xy[j, 1]) / 2
            elif angle >= 90 - p["manhattan_deg"]:
                xy[[i, j], 0] = (xy[i, 0] + xy[j, 0]) / 2
        xy = drop_collinear(xy, p["collinear_deg"])
    return xy


def split(interior, labels, depth):
    """Labels of a watershed from seeds >= depth px inside; seedless components stay whole."""
    dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)
    seeds, n = ndimage.label(dist >= depth)
    seeded = np.zeros(labels.max() + 1, bool)
    seeded[labels[seeds > 0]] = True
    seeds = np.where(~seeded[labels] & (labels > 0), labels + n, seeds)
    markers = np.where(interior, seeds, -1).astype(np.int32)  # Outside: one background marker
    cost = np.round((dist.max() - dist) * 16).astype(np.uint16)  # Deep pixels flood first
    out = ndimage.watershed_ift(cost, markers)
    out = np.where(interior & (out > 0), out, 0)
    _, (iy, ix) = ndimage.distance_transform_edt(out == 0, return_indices=True)
    out = np.where(interior, out[iy, ix], 0)  # Interior px the background took: nearest seed
    return np.unique(out, return_inverse=True)[1].reshape(out.shape)  # Labels 0..n consecutive


def segment(points, trim=0.0):
    """Endpoints [2, 2] of the long axis of the minimum-area rectangle of points [P, 2]."""
    (cx, cy), (w, h), angle = cv2.minAreaRect(np.asarray(points, np.float32))
    t = math.radians(angle)
    u = np.array([math.cos(t), math.sin(t)] if w >= h else [-math.sin(t), math.cos(t)])
    half = max(max(w, h) - trim * min(w, h), 1.0) / 2
    return np.array([[cx, cy] - half * u, [cx, cy] + half * u])


def decode(maps, config):
    """Prediction {"rooms", "openings"} of uint8 maps [7, F, F] (MAPS) with config["decode"]."""
    # Rooms: interior components (room class, off the boundary), regrown into the room pixels
    settings, p = config["settings"], config["decode"]
    names = settings["ROOM_CATEGORIES"]
    classes = 1 + len(names)
    sem = maps[0]
    room = sem > 0
    interior = room
    if settings["ROOM_LAMBDA_BOUNDARY"] > 0:
        interior = room & (maps[1] < p["boundary_t"] * 255)
    _, labels = cv2.connectedComponents(interior.astype(np.uint8), connectivity=4)
    if p["watershed"] > 0:
        labels = split(interior, labels, p["watershed"])
    dist, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    grown = np.where(room & (dist <= p["grow_px"]), labels[iy, ix], 0)  # Nearest component
    n = grown.max() + 1
    votes = np.bincount((grown * classes + sem).ravel(), minlength=n * classes)
    category = votes.reshape(n, classes)[:, 1:].argmax(axis=1)  # Majority room class

    # Polygons: outer contour, Douglas-Peucker, snapped and cleaned rings (rounded, as scored;
    # touching rooms may share their edge pixels)
    peaks = corner_peaks(maps, p["peak_t"])
    rooms = []
    for k, box in enumerate(ndimage.find_objects(grown), start=1):
        if box is None:
            continue
        mask = np.pad((grown[box] == k).astype(np.uint8), 1)
        if mask.sum() < p["min_area"]:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        xy = cv2.approxPolyDP(contour, p["eps"], True)[:, 0].astype(np.float64)
        xy += (box[1].start - 1, box[0].start - 1)
        ring = np.round(simplify(xy.copy(), peaks, p))
        if len(ring) < 3 or area(ring) < p["min_area"]:
            continue
        rooms.append({"polygon": ring.astype(int).tolist(), "category": int(category[k]),
                      "label": names[category[k]]})

    # Openings: components of each mask -> long axis of their minimum-area rectangle
    openings = []
    for c, category in zip((2, 3), settings["ROOM_OPENINGS"], strict=True):
        mask = (maps[c] >= p["opening_t"] * 255).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= p["opening_min_px"]):
            if k == 0:
                continue
            x0, y0, w, h = stats[k, :4]
            y, x = np.nonzero(labels[y0 : y0 + h, x0 : x0 + w] == k)
            ends = segment(np.stack([x + x0, y + y0], axis=1), trim=1.0)  # Stroke caps trimmed
            openings.append({"polygon": np.round(ends, 1).tolist(), "category": int(category),
                             "label": MAPS[c]})
    return {"rooms": rooms, "openings": openings}


def predict_polygons(model: RoomNet, images: np.ndarray, tta: bool | None = None) -> list[dict]:
    """Per image {"rooms", "openings"}: polygons in the ROOM_FRAME px frame, categories, labels."""
    return [decode(maps, model.config) for maps in predict_maps(model, images, tta)]


def to_frame(image: np.ndarray, size: int = 256) -> tuple[np.ndarray, float, tuple[int, int]]:
    """(frame [size, size, 3], scale, (left, top)) of an RGB uint8 plan, as ResizeAndPad does."""
    # Aspect kept, white padding, pad // 2 at top and left; original px = (px - (left, top)) / scale
    # Note: the official resize is PIL bicubic; cv2 area (down) or cubic (up) is close, not equal
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(np.ascontiguousarray(image), (new_w, new_h), interpolation=interpolation)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    frame = np.full((size, size, 3), 255, np.uint8)
    frame[top : top + new_h, left : left + new_w] = resized
    return frame, scale, (left, top)
