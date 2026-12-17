"""Room stage: dense room, boundary, opening and corner maps at 256, their training and decode."""

import functools
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from trajanos.core.errors import InvalidInput, NumericalFailure
from trajanos.models.config import DEVICE
from trajanos.models.planformer import engine
from trajanos.models.planformer.backbone import Backbone, ResBlock, conv_norm
from trajanos.models.planformer.config import (
    CHECKPOINT_DIR,
    CHECKPOINT_MINUTES,
    DINOV3_CONVNEXT_HUB,
    EMBED_DIM,
    FOCAL_ALPHA,
    FOCAL_BETA,
    MAX_NONFINITE,
    PIXEL_MEAN,
    PIXEL_STD,
    PRINT_STEPS,
    ROOM_BACKBONE,
    ROOM_BACKBONE_LR,
    ROOM_BATCH,
    ROOM_BOUNDARY_PX,
    ROOM_CATEGORIES,
    ROOM_CLIP_NORM,
    ROOM_CORNER_SIGMA,
    ROOM_DEC_DIMS,
    ROOM_DICE,
    ROOM_DIHEDRAL,
    ROOM_FRAME,
    ROOM_JITTER,
    ROOM_LAMBDA_BOUNDARY,
    ROOM_LAMBDA_CORNER,
    ROOM_LAMBDA_OFFSET,
    ROOM_LAMBDA_OPENING,
    ROOM_LAMBDA_SEMANTIC,
    ROOM_LAYER_DECAY,
    ROOM_LR,
    ROOM_OPENING_PX,
    ROOM_OPENINGS,
    ROOM_PRIORS,
    ROOM_SCAN,
    ROOM_SCAN_P,
    ROOM_STEM_DIM,
    ROOM_TTA,
    ROOM_UPSAMPLE,
    ROOM_WARMUP_STEPS,
    ROOM_WORKERS,
    STAGES,
    WEIGHT_DECAY,
)

CLASSES = 1 + len(ROOM_CATEGORIES)  # Semantic classes: background, then category + 1
# uint8 map layout of targets and decoded predictions: semantic class, then boundary, window,
# door and corner probabilities * 255, then the corner offsets dx, dy * 255 (px centres at
# integers: a vertex v lies in cell round(v) at offset v + 0.5 - cell in [0, 1))
MAPS = ("semantic", "boundary", "window", "door", "corner", "dx", "dy")
OUT = CLASSES + len(MAPS) - 1  # Network logits: CLASSES semantic, then one per map after it
DINOV3 = ("dinov3_vits16", "dinov3_vitb16")
# ConvNeXt encoders tapped after each of their four stages (strides 4, 8, 16, 32): torchvision
# ImageNet-1k weights, or DINOv3 weights (DINOV3_CONVNEXT_HUB) of the same architecture
CONVNEXT = {"convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
            "convnext_small": (convnext_small, ConvNeXt_Small_Weights.IMAGENET1K_V1)}
CONVNEXT_DIMS = (96, 192, 384, 768)  # Channels after the four stages (tiny and small alike)
# DINOv3 ConvNeXt-T architecture: every field of the Hub config.json at the pinned revision that
# shapes the forward pass; the Hub config must agree before weights load, and the rebuild from a
# checkpoint (pretrained=False) uses exactly these values
DINOV3_CONVNEXT_ARCH = {"depths": [3, 3, 9, 3], "hidden_sizes": list(CONVNEXT_DIMS),
                        "hidden_act": "gelu", "layer_norm_eps": 1e-6, "drop_path_rate": 0.0,
                        "num_channels": 3}
DEGRADE_SEED = 0  # Noise of the degraded val copies (degraded): the same images in every run
SHIFT = 4  # Fractional bits of the cv2 drawing calls (1 / 16 px)
# Note: True recomputes activations in the backward pass (less memory, about 30 % slower); the
# same gradients (saved RNG state for stochastic depth), so not a training setting
RECOMPUTE = False
PROXY_IOU = 0.5  # Stand-in scorer (tests, epoch logs): room match IoU, as the protocol
PROXY_PX = 10.0  # Stand-in scorer: corner and opening endpoint tolerance, as the protocol
PROXY_NAMES = ("room", "room_sem", "corner", "wd")

_IMAGES = {}  # Image file -> memmap, opened once per process (loader workers included)


def dinov3_convnext(name, pretrained=True):
    """DINOv3ConvNextModel of name: Hub weights at the pinned revision (all keys used) or none."""
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel  # Only this branch needs it

    if not pretrained:  # Weights follow from a checkpoint (inference, tests)
        return DINOv3ConvNextModel(DINOv3ConvNextConfig(**DINOV3_CONVNEXT_ARCH))
    repo, revision = DINOV3_CONVNEXT_HUB[name]
    net, info = DINOv3ConvNextModel.from_pretrained(repo, revision=revision, dtype=torch.float32,
                                                    output_loading_info=True)
    wrong = {k: getattr(net.config, k) for k, v in DINOV3_CONVNEXT_ARCH.items()
             if getattr(net.config, k) != v}
    if wrong or any(info.values()):
        raise InvalidInput(f"{repo}@{revision[:12]} is not the {name} of DINOV3_CONVNEXT_ARCH: "
                           f"config {wrong}, loading {({k: v for k, v in info.items() if v})}")
    return net


class Encoder(nn.Module):
    """ROOM_BACKBONE as maps at strides 4, 8, 16, 32 of its input; channels in self.dims."""

    def __init__(self, name=ROOM_BACKBONE, pretrained=True):
        """ConvNeXt (ImageNet or DINOv3, four stages), DINOv3 ViT with a pyramid, or "none"."""
        super().__init__()
        self.name = name
        self.register_buffer("mean", torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(PIXEL_STD).view(1, 3, 1, 1))
        if name in CONVNEXT:
            build, weights = CONVNEXT[name]
            self.net = build(weights=weights if pretrained else None).features  # Stem, stage 1,
            self.taps, self.dims = (1, 3, 5, 7), CONVNEXT_DIMS  # down, stage 2, ...
        elif name in DINOV3_CONVNEXT_HUB:
            self.net = dinov3_convnext(name, pretrained).model.stages  # Down + blocks per stage
            self.taps, self.dims = (0, 1, 2, 3), CONVNEXT_DIMS
        elif name in DINOV3:
            # Four ViT blocks at stride 16 -> strides 4, 8, 16, 32 (ViTDet-style simple pyramid)
            self.net = Backbone(name=name, pretrained=pretrained)  # Normalises its input itself
            c = EMBED_DIM[name]
            self.dims = (c // 4, c // 2, c, c)
            self.adapt = nn.ModuleList([
                nn.Sequential(nn.ConvTranspose2d(c, c // 2, 2, 2), nn.GroupNorm(8, c // 2),
                              nn.GELU(), nn.ConvTranspose2d(c // 2, c // 4, 2, 2)),
                nn.ConvTranspose2d(c, c // 2, 2, 2),
                nn.Identity(),
                nn.MaxPool2d(2),
            ])
        else:  # "none": a small CNN from scratch (tests, CPU smoke runs)
            dims = (32, 64, 96, 128, 128)
            self.net = nn.Sequential(*(
                nn.Sequential(conv_norm(a, b, 3, stride=2), nn.GELU(), ResBlock(b))
                for a, b in zip((3,) + dims[:-1], dims, strict=True)))
            self.taps, self.dims = (1, 2, 3, 4), dims[1:]

    def recompute(self):
        """True while training on a device with RECOMPUTE."""
        return RECOMPUTE and self.training and torch.is_grad_enabled()

    def forward(self, x):
        """Maps [s4, s8, s16, s32] of images x [N, 3, H, W] in [0, 1] (H, W multiples of 32)."""
        if self.name in DINOV3:
            maps, _ = self.net(x)  # 4 x [N, C, H / 16, W / 16]
            return [layer(m) for layer, m in zip(self.adapt, maps, strict=True)]
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.net):
            x = checkpoint(layer, x, use_reentrant=False) if self.recompute() else layer(x)
            if i in self.taps:
                out.append(x)
        return out


class RoomNet(nn.Module):
    """Encoder, stride-2 RGB stem and UNet decoder to OUT logit maps at ROOM_FRAME."""

    def __init__(self, name=ROOM_BACKBONE, pretrained=True):
        """Layers sized by ROOM_STEM_DIM and ROOM_DEC_DIMS; prior biases of the sigmoid maps."""
        super().__init__()
        self.encoder = Encoder(name, pretrained)
        d = ROOM_STEM_DIM
        self.stem = nn.Sequential(nn.Conv2d(3, d, 3, 2, 1), nn.GroupNorm(8, d), nn.GELU(),
                                  ResBlock(d))
        d32, d16, d8, d4, d2 = ROOM_DEC_DIMS
        e4, e8, e16, e32 = self.encoder.dims
        self.bottom = nn.Sequential(conv_norm(e32, d32, 1), nn.GELU())
        self.decoder = nn.ModuleList(
            nn.Sequential(conv_norm(a, b, 3), nn.GELU(), ResBlock(b))
            for a, b in zip((d32 + e16, d16 + e8, d8 + e4, d4 + d), (d16, d8, d4, d2), strict=True))
        self.head = nn.Sequential(conv_norm(d2, d2, 3), nn.GELU(), nn.Conv2d(d2, OUT, 1))
        bias = self.head[-1].bias
        with torch.no_grad():
            bias.zero_()
            for c, p in zip((CLASSES, CLASSES + 1, CLASSES + 2, CLASSES + 3),
                            (ROOM_PRIORS[0], ROOM_PRIORS[1], ROOM_PRIORS[1], ROOM_PRIORS[2]),
                            strict=True):
                bias[c] = -math.log((1 - p) / p)

    def forward(self, x):
        """Logits [N, OUT, ROOM_FRAME, ROOM_FRAME] of images x [N, 3, S, S] in [0, 1]."""
        size = ROOM_FRAME * ROOM_UPSAMPLE
        if x.shape[-1] != size:  # 256 input -> 512: walls of 1-2 px survive the stride-4 stem
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        s4, s8, s16, s32 = self.encoder(x)
        y = self.bottom(s32)
        for block, skip in zip(self.decoder, (s16, s8, s4, self.stem(x)), strict=True):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = torch.cat([y, skip], dim=1)
            y = checkpoint(block, y, use_reentrant=False) if self.encoder.recompute() else block(y)
        y = self.head(y)  # [N, OUT, size / 2, size / 2]
        if y.shape[-1] != ROOM_FRAME:
            y = F.interpolate(y, size=(ROOM_FRAME, ROOM_FRAME), mode="bilinear",
                              align_corners=False)
        return y


def area(xy):
    """Shoelace area of a ring [V, 2]."""
    x, y = np.asarray(xy, np.float64).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def fixed(xy):
    """cv2 fixed-point points [V, 1, 2] int32 of float points (SHIFT fractional bits)."""
    return np.round(np.asarray(xy, np.float64) * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2)


def rasterise(rooms, openings):
    """Targets uint8 [7, F, F] in the MAPS layout from the polygons of one image (frame px)."""
    f = ROOM_FRAME
    target = np.zeros((len(MAPS), f, f), np.uint8)
    polys = [np.asarray(room["polygon"], np.float64) for room in rooms]

    # Semantic: largest rooms first, so a room inside another stays visible; boundary: room edges
    for i in sorted(range(len(rooms)), key=lambda i: -area(polys[i])):
        cv2.fillPoly(target[0], [fixed(polys[i])], rooms[i]["category"] + 1, shift=SHIFT)
    cv2.polylines(target[1], [fixed(p) for p in polys], True, 255, ROOM_BOUNDARY_PX,
                  shift=SHIFT)

    # Openings: 2-point segments as strokes, longer outlines filled
    for opening in openings:
        mask = target[2 + ROOM_OPENINGS.index(opening["category"])]
        xy = fixed(opening["polygon"])
        if len(xy) == 2:
            cv2.line(mask, tuple(xy[0, 0].tolist()), tuple(xy[1, 0].tolist()), 255,
                     ROOM_OPENING_PX, cv2.LINE_8, SHIFT)
        else:
            cv2.fillPoly(mask, [xy], 255, shift=SHIFT)

    # Corners: the cell of every room vertex and its sub-pixel offset
    if polys:
        v = np.concatenate(polys)
        cell = np.clip(np.floor(v + 0.5), 0, f - 1).astype(np.int64)  # [P, 2] x, y
        offset = np.clip(v + 0.5 - cell, 0, 1)
        target[4, cell[:, 1], cell[:, 0]] = 255
        target[5:7, cell[:, 1], cell[:, 0]] = np.round(offset.T * 255)
    return target


def dihedral_points(xy, k, size=ROOM_FRAME):
    """Points [P, 2] (x, y) under dihedral transform k (transpose, then flip x, flip y)."""
    x, y = np.asarray(xy, np.float64).T
    if k >= 4:
        x, y = y, x
    if k & 1:
        x = size - 1 - x  # Px centres at integers: pixel i <-> size - 1 - i
    if k & 2:
        y = size - 1 - y
    return np.stack([x, y], axis=1)


def dihedral_image(image, k):
    """Image [H, W, C] under dihedral transform k, as dihedral_points (any image size)."""
    if k >= 4:
        image = image.transpose(1, 0, 2)
    if k & 1:
        image = image[:, ::-1]
    if k & 2:
        image = image[::-1]
    return image


def dihedral(x, k):
    """Maps [N, C, H, W] under dihedral transform k (torch, as dihedral_image)."""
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


def jitter(image, rng):
    """Mild photometric change of an RGB uint8 image: saturation, contrast, brightness, gamma."""
    s, c, b, g = 1 + rng.uniform(-ROOM_JITTER, ROOM_JITTER, 4)
    x = image.astype(np.float32) / 255
    grey = x.mean(axis=2, keepdims=True)
    x = ((grey + (x - grey) * s - 0.5) * c + 0.5) * b
    return (np.clip(x, 0, 1) ** g * 255 + 0.5).astype(np.uint8)


def scan(image, effects, rng):
    """RGB uint8 image [H, W, 3] after print and scan effects (one ROOM_SCAN value each)."""
    # Order of a printed and scanned plan: tone, resolution, optics, sensor, compression
    h, w = image.shape[:2]
    x = image.astype(np.float32) / 255
    x = effects["ink"] + (effects["paper"] - effects["ink"]) * x
    if effects["scale"] < 1:
        small = (max(8, round(w * effects["scale"])), max(8, round(h * effects["scale"])))
        x = cv2.resize(cv2.resize(x, small, interpolation=cv2.INTER_AREA), (w, h),
                       interpolation=cv2.INTER_LINEAR)
    if effects["blur"] > 0:
        x = cv2.GaussianBlur(x, (0, 0), effects["blur"])
    x = x + effects["noise"] * rng.standard_normal(x.shape, dtype=np.float32)
    bgr = cv2.cvtColor((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    _, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, round(effects["jpeg"])])
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degraded(images, effects):
    """uint8 images [N, S, S, 3] after the same scan effects, noise seeded per image index."""
    return np.stack([scan(np.asarray(image), effects, np.random.default_rng([DEGRADE_SEED, i]))
                     for i, image in enumerate(images)])


def load_batch(rows, image_file, records, seed, augment):
    """Items [(epoch, image)] -> uint8 images [B, 3, S, S] and targets [B, 7, F, F]."""
    # Augmentation drawn from (seed, epoch, image): the same batch after an exact resume
    if image_file not in _IMAGES:
        _IMAGES[image_file] = np.load(image_file, mmap_mode="r")
    images, targets = [], []
    for epoch, i in rows:
        image, record = np.asarray(_IMAGES[image_file][i]), records[i]
        rooms, openings = record["rooms"], record["openings"]
        if augment:
            rng = np.random.default_rng([seed, int(epoch), int(i)])
            k = int(rng.integers(8)) if ROOM_DIHEDRAL else 0
            image = jitter(dihedral_image(image, k), rng)
            if ROOM_SCAN_P > 0 and rng.random() < ROOM_SCAN_P:  # No extra draw when off
                image = scan(image, {e: rng.uniform(*r) for e, r in ROOM_SCAN.items()}, rng)
            rooms = [room | {"polygon": dihedral_points(room["polygon"], k)} for room in rooms]
            openings = [o | {"polygon": dihedral_points(o["polygon"], k)} for o in openings]
        images.append(image.transpose(2, 0, 1))
        targets.append(rasterise(rooms, openings))
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(targets))


def epoch_items(n, epochs, seed):
    """Items [E * n', 2] int64 (epoch, image): a seeded permutation per epoch, whole batches."""
    per = n - n % ROOM_BATCH
    rows = [np.stack([np.full(per, e), np.random.default_rng([seed, e]).permutation(n)[:per]], 1)
            for e in range(epochs)]
    return np.concatenate(rows).astype(np.int64)


def make_loader(image_file, records, items, seed, augment=True):
    """torch DataLoader of training batches over pre-shuffled items (load_batch)."""
    return DataLoader(
        items,
        batch_size=ROOM_BATCH,
        shuffle=False,
        num_workers=ROOM_WORKERS,
        collate_fn=functools.partial(load_batch, image_file=image_file, records=records,
                                     seed=seed, augment=augment),
        pin_memory=DEVICE.type == "cuda",
        drop_last=True,
        persistent_workers=ROOM_WORKERS > 0,
        prefetch_factor=4 if ROOM_WORKERS > 0 else None,
    )


def room_loss(out, target):
    """(loss, detached parts) of logits [N, OUT, F, F] against uint8 targets [N, 7, F, F]."""
    z = out.float()  # Losses in float32 outside autocast
    dims = (0, 2, 3)  # Dice over the batch: thin and often empty per image

    # Semantic: CE + Dice over all classes, background included (+1 smoothing)
    cls = target[:, 0].long()
    p = z[:, :CLASSES].softmax(dim=1)
    y = F.one_hot(cls, CLASSES).permute(0, 3, 1, 2).float()
    dice = (2 * (p * y).sum(dims) + 1) / (p.sum(dims) + y.sum(dims) + 1)  # [CLASSES]
    parts = {"semantic": F.cross_entropy(z[:, :CLASSES], cls) + ROOM_DICE * (1 - dice.mean())}

    # Boundary, window, door: BCE + Dice per channel
    zm = z[:, CLASSES : CLASSES + 3]
    ym = (target[:, 1:4] >= 128).float()
    pm = torch.sigmoid(zm)
    bce = F.binary_cross_entropy_with_logits(zm, ym, reduction="none").mean(dim=dims)  # [3]
    dice = (2 * (pm * ym).sum(dims) + 1) / (pm.sum(dims) + ym.sum(dims) + 1)
    mask = bce + ROOM_DICE * (1 - dice)
    parts["boundary"], parts["opening"] = mask[0], mask[1:].mean()

    # Corners: penalty-reduced focal loss against Gaussians around the vertex cells
    zc = z[:, CLASSES + 3]  # [N, F, F]
    pos = target[:, 4] == 255
    r = math.ceil(3 * ROOM_CORNER_SIGMA)
    g = torch.arange(-r, r + 1, device=z.device, dtype=z.dtype)
    g = torch.exp(-(g**2) / (2 * ROOM_CORNER_SIGMA**2))
    heat = F.conv2d(pos[:, None].float(), g.view(1, 1, 1, -1), padding=(0, r))
    heat = F.conv2d(heat, g.view(1, 1, -1, 1), padding=(r, 0))[:, 0].clamp(max=1)
    pc = torch.sigmoid(zc)
    l_pos = -((1 - pc) ** FOCAL_ALPHA) * F.logsigmoid(zc)
    l_neg = -((1 - heat) ** FOCAL_BETA) * pc**FOCAL_ALPHA * F.logsigmoid(-zc)
    n_pos = pos.sum().clamp(min=1)
    parts["corner"] = torch.where(pos, l_pos, l_neg).sum() / n_pos

    # Offsets at the vertex cells
    err = (torch.sigmoid(z[:, CLASSES + 4 :]) - target[:, 5:7].float() / 255).abs().sum(dim=1)
    parts["offset"] = (err * pos).sum() / (2 * n_pos)

    weights = {"semantic": ROOM_LAMBDA_SEMANTIC, "boundary": ROOM_LAMBDA_BOUNDARY,
               "opening": ROOM_LAMBDA_OPENING, "corner": ROOM_LAMBDA_CORNER,
               "offset": ROOM_LAMBDA_OFFSET}
    loss = sum(weights[k] * v for k, v in parts.items())
    parts = {k: v.detach() for k, v in parts.items()} | {"total": loss.detach()}
    return loss, parts


def make_optimizer(model, total_steps):
    """AdamW (pretrained encoder at ROOM_LR * ROOM_BACKBONE_LR, ViT blocks decayed), cosine."""
    pretrained = model.encoder.name != "none"
    blocks = len(model.encoder.net.vit.blocks) if model.encoder.name in DINOV3 else 0
    groups = {}
    for name, p in model.named_parameters():
        lr = ROOM_LR * STAGES["rooms"]["lr"]
        if pretrained and name.startswith("encoder.net."):
            lr *= ROOM_BACKBONE_LR
        if blocks and name.startswith("encoder.net."):  # Layer-wise decay of the ViT
            parts = name.split(".")
            b = int(parts[parts.index("blocks") + 1]) if "blocks" in parts else (
                blocks - 1 if parts[3] == "norm" else -1)
            lr *= ROOM_LAYER_DECAY ** (blocks - 1 - b)
        decay = p.ndim > 1 and not any(word in name for word in engine.NO_DECAY)
        groups.setdefault((lr, decay), []).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": WEIGHT_DECAY if decay else 0.0}
         for (lr, decay), params in groups.items()],
        betas=(0.9, 0.999), fused=DEVICE.type == "cuda")
    warmup = min(ROOM_WARMUP_STEPS, total_steps)

    def schedule(step):
        """LR factor of a step: linear warm-up, then cosine to 0 at total_steps."""
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def train_epoch(model, loader, optimizer, scheduler, scaler, state, ema=None, stop=None):
    """Train to the epoch boundary or optimiser step stop; mean loss parts and seconds per step."""
    # loader: an iterator over training batches kept across epochs (persistent workers);
    # checkpoint CHECKPOINT_DIR / "last.pt" every CHECKPOINT_MINUTES, at the boundary and at stop
    model.train()
    enabled, dtype, _ = engine.amp_settings()
    params = list(model.parameters())
    sums, steps, skipped = {}, 0, 0
    saved = start = time.monotonic()
    for image, target in loader:
        x = image.to(DEVICE, non_blocking=True).float().div_(255)
        x = x.contiguous(memory_format=torch.channels_last)
        t = target.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE.type, dtype=dtype, enabled=enabled):
            out = model(x)
        loss, parts = room_loss(out, t)

        # Backpropagation as engine.train_epoch: fp16 scaling only, clipping unscaled gradients
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, ROOM_CLIP_NORM)
        loss_ok, norm_ok = torch.stack([loss.isfinite(), norm.isfinite().to(loss.device)]).tolist()
        finite = loss_ok and (norm_ok or scaler.is_enabled())
        if finite:
            scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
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
                raise NumericalFailure(f"{MAX_NONFINITE} consecutive non-finite steps at step "
                                       f"{state['step']}; last checkpoint kept")

        state["step"] += 1
        state["item"] += len(image)
        end = state["item"] % state["epoch_items"] == 0
        state["epoch"] += end
        halt = stop is not None and state["step"] >= stop
        if state["step"] % PRINT_STEPS == 0:
            means = {k: v.item() / max(steps, 1) for k, v in sums.items()}
            print(f"  Step {state['step']}  " + "  ".join(f"{k} {v:.4f}" for k, v in means.items())
                  + f"  {(time.monotonic() - start) / max(steps + skipped, 1):.3f} s/step")
        if end or halt or time.monotonic() - saved >= CHECKPOINT_MINUTES * 60:
            engine.save_checkpoint(CHECKPOINT_DIR / "last.pt", model, optimizer, scheduler, scaler,
                                   state, ema)
            saved = time.monotonic()
        if end or halt:
            break

    means = dict(zip(sums, (torch.stack(list(sums.values())) / max(steps, 1)).tolist(),
                     strict=True)) if sums else {}
    return means | {"skipped": skipped,
                    "s_per_step": (time.monotonic() - start) / max(steps + skipped, 1)}


@torch.inference_mode()
def predict(model, images, tta=ROOM_TTA):
    """uint8 maps [N, 7, F, F] (MAPS) of uint8 images [N, S, S, 3]; dihedral mean if tta."""
    # TTA: the 8 transforms of each batch in turn, probabilities mapped back and averaged; a list
    # of models (an ensemble of seeds) averages their probabilities the same way
    models = list(model) if isinstance(model, (list, tuple)) else [model]
    for m in models:
        m.eval()
    enabled, dtype, _ = engine.amp_settings()
    views = [(m, k) for m in models for k in range(8 if tta else 1)]
    out = []
    for i in range(0, len(images), ROOM_BATCH):
        x = torch.from_numpy(np.array(images[i : i + ROOM_BATCH])).to(DEVICE)  # Memmap copy
        x = x.permute(0, 3, 1, 2).float().div_(255)
        total = 0
        for m, k in views:
            with torch.autocast(DEVICE.type, dtype=dtype, enabled=enabled):
                z = m(dihedral(x, k).contiguous(memory_format=torch.channels_last)).float()
            p = torch.cat([z[:, :CLASSES].softmax(dim=1), torch.sigmoid(z[:, CLASSES:])], dim=1)
            total = total + undo(p, k)
        p = total / len(views)  # [B, OUT, F, F]
        maps = torch.cat([p[:, :CLASSES].argmax(dim=1, keepdim=True).float(),
                          (p[:, CLASSES:] * 255).round()], dim=1)
        out.append(maps.to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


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


def decode(maps, p):
    """Prediction {"rooms", "openings"} of uint8 maps [7, F, F] (MAPS) with decode settings p."""
    # Rooms: interior components (room class, off the boundary), regrown into the room pixels
    sem = maps[0]
    room = sem > 0
    interior = room
    if ROOM_LAMBDA_BOUNDARY > 0:
        interior = room & (maps[1] < p["boundary_t"] * 255)
    _, labels = cv2.connectedComponents(interior.astype(np.uint8), connectivity=4)
    if p["watershed"] > 0:
        labels = split(interior, labels, p["watershed"])
    dist, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    grown = np.where(room & (dist <= p["grow_px"]), labels[iy, ix], 0)  # Nearest component
    n = grown.max() + 1
    votes = np.bincount((grown * CLASSES + sem).ravel(), minlength=n * CLASSES)
    category = votes.reshape(n, CLASSES)[:, 1:].argmax(axis=1)  # Majority room class

    # Polygons: outer contour, Douglas-Peucker, snapped and cleaned rings (rounded, as scored;
    # the protocol has no overlap filter, so touching rooms may share their edge pixels)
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
        rooms.append({"polygon": ring.astype(int).tolist(), "category": int(category[k])})

    # Openings: components of each mask -> long axis of their minimum-area rectangle
    openings = []
    for c, category in zip((2, 3), ROOM_OPENINGS, strict=True):
        mask = (maps[c] >= p["opening_t"] * 255).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= p["opening_min_px"]):
            if k == 0:
                continue
            x0, y0, w, h = stats[k, :4]
            y, x = np.nonzero(labels[y0 : y0 + h, x0 : x0 + w] == k)
            ends = segment(np.stack([x + x0, y + y0], axis=1), trim=1.0)  # Stroke caps trimmed
            openings.append({"polygon": np.round(ends, 1).tolist(), "category": int(category)})
    return {"rooms": rooms, "openings": openings}


def as_scored(records):
    """Records with every polygon truncated to int, as the official scorer reads the truth."""
    return [record | {key: [item | {"polygon": np.trunc(item["polygon"]).astype(int).tolist()}
                            for item in record[key]] for key in ("rooms", "openings")}
            for record in records]


def decode_all(maps, p, pool=None):
    """decode of every image's maps, in a process pool if given."""
    if pool is None:
        return [decode(m, p) for m in maps]
    return list(pool.map(functools.partial(decode, p=p), maps, chunksize=8))


def tune(objective, base, grid, passes):
    """(best settings, best value, history): coordinate search of objective(settings) over grid."""
    best, value = dict(base), objective(base)
    history = [{"settings": dict(best), "value": value}]
    for _ in range(passes):
        for name, values in grid.items():
            for v in values:
                if v == best[name]:
                    continue
                trial = best | {name: v}
                score = objective(trial)
                history.append({"settings": trial, "value": score})
                if score > value:
                    best, value = trial, score
        print(f"  Decode tuning pass: {value:.4f} with {best}")
    return best, value, history


def ring_masks(polys):
    """Masks [R, F * F] float32 of rings filled as the protocol does (rounded int vertices)."""
    masks = np.zeros((len(polys), ROOM_FRAME, ROOM_FRAME), np.uint8)
    for i, xy in enumerate(polys):
        cv2.fillPoly(masks[i], [np.round(np.asarray(xy)).astype(np.int32)], 1)
    return masks.reshape(len(polys), ROOM_FRAME**2).astype(np.float32)


def proxy_scores(predictions, records):
    """Stand-in for the official scorer: room, room type, corner and W&D P / R / F1."""
    # Per image: each true room takes its best prediction at IoU > PROXY_IOU; corners: true
    # vertices of matched rooms claim the nearest predicted vertex within PROXY_PX; openings:
    # same type, both endpoints within PROXY_PX. Precision and recall per image, then means
    pr = {name: [] for name in PROXY_NAMES}
    for pred, record in zip(predictions, records, strict=True):
        true = [room for room in record["rooms"]
                if len(room["polygon"]) >= 3 and area(room["polygon"]) >= 100]
        tm, pm = ring_masks([r["polygon"] for r in true]), ring_masks(
            [r["polygon"] for r in pred["rooms"]])
        inter = pm @ tm.T  # [P, T]
        iou = inter / (pm.sum(1)[:, None] + tm.sum(1)[None] - inter + 1)
        best = iou.argmax(axis=0) if len(pm) else np.zeros(len(tm), np.int64)
        hit = iou.max(axis=0) > PROXY_IOU if len(pm) else np.zeros(len(tm), bool)
        same = np.array([hit[t] and pred["rooms"][best[t]]["category"] == true[t]["category"]
                         for t in range(len(true))], bool)
        counts = {"room": (len(set(best[hit])), len(pm), hit.sum()),
                  "room_sem": (len(set(best[same])), len(pm), same.sum())}

        claimed = 0
        for t in np.flatnonzero(hit):
            mine = np.asarray(pred["rooms"][best[t]]["polygon"], np.float64)
            d = np.linalg.norm(np.asarray(true[t]["polygon"])[:, None] - mine[None], axis=2)
            j = d.argmin(axis=1)
            claimed += len(set(j[d[np.arange(len(d)), j] <= PROXY_PX]))
        counts["corner"] = (claimed, sum(len(r["polygon"]) for r in pred["rooms"]),
                            claimed)
        n_true_corners = sum(len(r["polygon"]) for r in true)

        found = set()
        for opening in record["openings"]:
            ends = np.asarray(opening["polygon"], np.float64)
            ends = ends if len(ends) == 2 else segment(ends)
            for j, mine in enumerate(pred["openings"]):
                e = np.asarray(mine["polygon"], np.float64)
                d = min(np.linalg.norm(e - ends, axis=1).max(),
                        np.linalg.norm(e[::-1] - ends, axis=1).max())
                if mine["category"] == opening["category"] and d < PROXY_PX and j not in found:
                    found.add(j)
                    break
        counts["wd"] = (len(found), len(pred["openings"]), len(found))

        totals = {"room": len(tm), "room_sem": len(tm), "corner": n_true_corners,
                  "wd": len(record["openings"])}
        for name, (tp_pred, n_pred, tp_true) in counts.items():
            n_true = totals[name]
            precision = tp_pred / n_pred if n_pred else float(n_true == 0)
            recall = tp_true / n_true if n_true else float(n_pred == 0)
            pr[name].append((precision, recall))

    scores = {}
    for name, values in pr.items():
        precision, recall = np.mean(values, axis=0) if values else (0.0, 0.0)
        scores |= {f"{name}_precision": float(precision), f"{name}_recall": float(recall),
                   f"{name}_f1": float(2 * precision * recall / max(precision + recall, 1e-9))}
    return scores


def evaluate(model, images, records, p, pool=None):
    """Validation metrics of one pass without TTA: pixel IoUs and proxy scores of the decode."""
    maps = predict(model, images, tta=False)  # [N, 7, F, F]
    true = np.stack([rasterise(r["rooms"], r["openings"]) for r in records])
    confusion = np.bincount((maps[:, 0].astype(np.int64) * CLASSES + true[:, 0]).ravel(),
                            minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    inter = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - inter
    metrics = {"semantic_miou": float((inter / np.maximum(union, 1))[union > 0].mean())}
    for name, c in (("boundary", slice(1, 2)), ("opening", slice(2, 4))):
        a, b = maps[:, c] >= 128, true[:, c] >= 128
        metrics[f"{name}_iou"] = float((a & b).sum() / max((a | b).sum(), 1))
    return metrics | proxy_scores(decode_all(maps, p, pool), records)
