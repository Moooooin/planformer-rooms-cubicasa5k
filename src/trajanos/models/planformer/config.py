"""Shared PlanFormer settings, the EXPERIMENTS overrides picked by TRAJANOS_EXPERIMENT, paths."""

import os
from pathlib import Path

from trajanos.config import DATA_DIR, MODEL_DIR
from trajanos.core.errors import InvalidInput
from trajanos.models.shards import (
    DENSE_TARGETS,
    OPENING_TYPES,
    ROOM_TYPES,
    SYMBOL_CLASSES,
)

_imported = frozenset(globals())  # Names above are not settings an experiment may override

# Paths (on Colab DATA_DIR is the local disk; DATA_DIR / "drive" is a symlink to Drive)
DATASET = "synthetic_v1"  # A key of research/datasets/registry.py DATASETS
MODEL_PATH = MODEL_DIR / "planformer" / "planformer.pt"  # Weights of the latest finished run
QUALITY_PATH = MODEL_DIR / "planformer" / "quality.npz"  # OOD statistics (quality.py)
DRIVE_DIR = DATA_DIR / "drive"  # Symlink to the Drive root on Colab; absent elsewhere

# Backbone: DINOv3 from the Hugging Face Hub (transformers DINOv3ViTModel at a pinned revision;
# gated: accept the licence on the model page, token in HF_TOKEN or the Colab secret HF_TOKEN);
# convnext_tiny (torchvision, ImageNet-1k weights); "none" = stem only
BACKBONE = "dinov3_vits16"  # Note: or "dinov3_vitb16", "convnext_tiny", "none"; confirm the model
# id and licence on the model card (OD-05) before the first run and record both in the run ledger
DINOV3_HUB = {  # Model id and the commit of its Hub repository (model.safetensors, config.json)
    "dinov3_vits16": ("facebook/dinov3-vits16-pretrain-lvd1689m",
                      "114c1379950215c8b35dfcd4e90a5c251dde0d32"),
    "dinov3_vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m",
                      "5931719e67bbdb9737e363e781fb0c67687896bc"),
}
# DINOv3 ConvNeXt (distilled from the DINOv3 ViT-7B on LVD-1689M; DINOv3 licence), model id and
# commit of its Hub repository: the room stage taps its four stages at strides 4 to 32, as it
# taps torchvision's ConvNeXt (rooms.Encoder)
DINOV3_CONVNEXT_HUB = {
    "dinov3_convnext_tiny": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
                             "10d30274b4d445111e2d5bf75ac93bbd94db274b"),
}
# Architecture of each DINOv3 backbone (the official hub configs: 12 blocks, 4 register tokens,
# RoPE base 100, LayerNorm eps 1e-5, no key bias); the Hub config must agree before weights load
DINOV3_ARCH = {
    name: {"hidden_size": dim, "intermediate_size": 4 * dim, "num_attention_heads": dim // 64,
           "num_hidden_layers": 12, "patch_size": 16, "num_register_tokens": 4,
           "rope_theta": 100.0, "layer_norm_eps": 1e-5, "key_bias": False,
           "use_gated_mlp": False, "hidden_act": "gelu"}
    for name, dim in (("dinov3_vits16", 384), ("dinov3_vitb16", 768))
}
BACKBONE_DIR = MODEL_DIR / "backbones"  # Registered copies <name>.pth (sha256 in the run ledger)
BACKBONE_LICENCE = "unknown"  # Until OD-05 is decided; the registry inherits it to PlanFormer
# Note: convnext_tiny code and weights are BSD-3 (torchvision), trained on ImageNet-1k (OD-05)
# Per branch: channels of every tapped map and the blocks whose outputs are fused, all at stride
# PATCH (convnext_tiny: blocks of its 9-block stage 3 at stride 16; stage 4 is not run)
EMBED_DIM = {"dinov3_vits16": 384, "dinov3_vitb16": 768, "convnext_tiny": 384, "none": 0}
BACKBONE_TAPS = {
    "dinov3_vits16": (2, 5, 8, 11), "dinov3_vitb16": (2, 5, 8, 11), "convnext_tiny": (2, 4, 6, 8),
    "none": (),
}
PATCH = 16
PIXEL_MEAN = (0.485, 0.456, 0.406)  # Note: normalisation of the web-image weights; check the card
PIXEL_STD = (0.229, 0.224, 0.225)
UNFREEZE_BLOCKS = 4  # Last blocks (and the final norm) trained in the joint stage
LAYER_DECAY = 0.75  # Learning rate of block b: LR * BACKBONE_LR_SCALE * LAYER_DECAY^(11 - b)
BACKBONE_LR_SCALE = 0.1

# Views
IMAGE_SIZE = 1024  # Global view (whole sheet, letterboxed) and detail crops share this size
NATIVE_DPI = 200  # Inference resamples to clip(dpi, DPI_RANGE[0], NATIVE_DPI) before tiling
DPI_RANGE = (150, 300)  # Training rasters span this (scale augmentation); outside: quality flag
DETAIL_CROPS = 2  # Native-resolution crops per sheet and step
INK_CROP_SHARE = 0.8  # Share of detail crops centred by ink density (rest uniform)
OPENING_CROP_SHARE = 0.0
ROT90 = True  # Random quarter turns of views (exact on the target grid)
FLIP = False  # Note: mirrors text, unrealistic for drawings
OVERLAP = 256  # Each tile owns its centre; at least OVERLAP / 2 margin is context only
TILE_ALIGN = 32  # Tile origins on this grid: the P4-P32 cells and ViT patches of tiles line up
TILE_BATCH = 8
BLANK_STD = 2.0  # Tiles with a grey-value std below this are skipped (paper margins), measured
# on a min-pooled 1/8 thumbnail, so one thin line or a small text keeps its tile
TTA = False  # Note: True averages the logits of the four quarter turns of every tile (4x time)
VISIBLE_MIN = 0.5  # An object cut by a crop border counts if this share of it is visible,
MIN_SEG_PX = 8  # else it is an "ignore" target; segments shorter than this inside are dropped
INK_CELL = 32  # Cell of the ink map (sheet px) from which detail-crop centres are drawn
# Ink map: darkness below the local paper level on a 1/INK_THUMB thumbnail (INK_CELL multiple),
# so paper tone, light fields, folds' soft shadows and the table or scanner lid at the border
# weigh nothing; drawn walls, lines and text are narrower than the median window
INK_THUMB = 8
INK_PAPER_WINDOW = 31  # Median window of the paper level, thumbnail px (~250 sheet px)
INK_MIN = 16  # Grey levels below the paper level that count (dust specks and noise stay below)
FOLD_SHARE = 0.8  # Straight lines within FOLD_TILT of an axis through this share of the sheet
FOLD_TILT = 0.1  # are creases (or the sheet frame) and weigh nothing; rad (skewed scans, photos)
DIM_TICK_MM = 2.0  # Height of the target box of a dimension line on paper (its tick size)
PEAKS_MAX = 512  # Junction + endpoint targets per detail view (more: first kept, reported)
REL_MAX = 1024  # Labelled relation pairs per detail view
STATIONS_MAX = 256  # Truth stations per detail view (metric loss)

# Photometric augmentation of training views on the GPU (gpu_augment): ranges drawn per view
AUGMENT = True  # Augment the views of "images" stages ("cached" stages see un-augmented views)
AUG_CONTRAST = (0.7, 1.3)  # Contrast factor about mid-grey
AUG_GAMMA = (0.7, 1.4)
AUG_INK = (0.0, 0.35)  # Grey level that black lines become (line darkness)
AUG_PAPER = (0.8, 1.0)  # Grey level that white paper becomes (paper tone)
AUG_BLUR = (0.0, 1.2)  # Gaussian blur sigma, view px
AUG_NOISE = (0.0, 0.03)  # Std of additive Gaussian noise
AUG_JPEG_P = 0.3  # Share of views with JPEG-like quantisation of 8 x 8 DCT blocks
AUG_JPEG_STEP = (0.004, 0.03)  # DC quantisation step; frequency (u, v) gets step * (1 + u + v)

# Feature cache (frozen-backbone stage)
CACHE_SPLITS = ("train", "val")
CACHE_SHEETS = {"train": 4000, "val": 400}  # 2 views per sheet, ~12.6 MB per view (ViT-S, fp16)
CACHE_CROPS = 1  # Fixed detail crops per sheet next to the global view
CACHE_MAX_GB = 120  # Refuse to start above this or above 80 % of the free local disk
# "cached" stages train on the fixed views of the cached sheets; False (or no backbone): the
# frozen backbone runs live on those same views (no disk, slower; e.g. ViT-B exceeds the disk)
FEATURE_CACHE = True

# Fusion and decoder
FPN_DIMS = (128, 256, 256, 256)  # Strides 4, 8, 16, 32 (stride 4 kept thin: memory at 256 x 256)
STEM_DIMS = (32, 64, 128)  # High-resolution CNN stem at strides 2, 4, 8
STEM_LATERALS = True  # Note: False drops the stem inputs of P8, P4 and the peak map (ablation)
DENSE_DIM = 128  # Hidden channels of the dense head on P4
# Junction / endpoint heatmaps at stride 2 (P4 upsampled + the stem's stride-2 map): the two face
# junctions of a 10 cm wall at 1:100 and 150 dpi (5.9 px) stay >= 2 cells apart, so the 3 x 3
# peak picking keeps both (at stride 4 they share or touch cells and merge)
PEAK_STRIDE = 2  # View px per heatmap cell
PEAK_SIGMA = 1.0  # Gaussian of the heatmap targets in heatmap cells (data.peak_targets)
PEAK_DIM = 32  # Hidden channels of the stride-2 peak branch
DETAIL_MASKS = False
MASK_PRIOR = 0.05  # Initial wall / opening probability (about 5 % wall pixels)
HEATMAP_PRIOR = 0.01  # Initial junction / endpoint probability (focal-loss prior)
D_MODEL = 256
DEC_LAYERS = 6  # Plan 4: 4-6 decoder layers
DEC_HEADS = 8
DEC_POINTS = 4  # Sampling points per head, level and query
LEVELS = 4
FFN_DIM = 1024
DROPOUT = 0.0
POLY_QUERIES = 48  # Room polygons per global view
POLY_VERTICES = 32  # Vertex slots per polygon; shorter rings are padded with collinear points
LINE_QUERIES = 300  # Wall faces and openings per detail view
ANNO_QUERIES = 200  # Dimensions, texts and symbols per detail view
VIEW_QUERIES = {"global": ("poly",), "detail": ("line", "anno")}  # Query groups per view type
REL_DIM = 64  # Bilinear relation embedding size

# Classes ("none" is the extra last logit of every query group)
LINE_CLASSES = ("wall_face",) + OPENING_TYPES
ANNO_CLASSES = ("dimension", "text") + tuple(f"symbol_{c}" for c in SYMBOL_CLASSES)
POLY_CLASSES = ROOM_TYPES
DENSE_CHANNELS = DENSE_TARGETS[:2]  # Mask logits at stride 4: wall, opening
PEAK_CHANNELS = DENSE_TARGETS[2:] + ("junction_dx", "junction_dy", "endpoint_dx", "endpoint_dy")
REL_TYPES = ("hosts", "touches", "touches_opening", "labels", "chain", "parallel", "orthogonal")
REL_GROUPS = {  # Relation -> (source query group, target query group, symmetric)
    "hosts": ("line", "line", False), "touches": ("anno", "line", False),
    "touches_opening": ("anno", "line", False), "labels": ("anno", "anno", False),
    "chain": ("anno", "anno", True), "parallel": ("line", "line", True),
    "orthogonal": ("line", "line", True),
}
STRUCT_RELS = ("hosts", "parallel", "orthogonal")  # Topology loss
ASSOC_RELS = ("touches", "touches_opening", "labels", "chain")  # Association loss

# Decode (perception yields candidates, never facts: thresholds are low on purpose)
SCORE_MIN = 0.3
PEAK_MIN = 0.3
MAX_PEAKS = 4096  # Per view or stitched sheet
NMS_KERNEL = 3  # Max-pool window of the peak picking on the PEAK_STRIDE grid
CORNER_MIN = 0.5
EDGE_MIN = 0.3
MERGE_ANGLE_DEG = 2.0  # Collinear segments of one class closer than these merge across tiles
MERGE_OFFSET_PX = 3.0
MERGE_GAP_PX = 8.0
SNAP_PX = 12.0  # Room vertices from the global view snap to junction peaks within this
JUNCTION_WALL_PX = 6.0  # "connects": junction within this of a wall-face end
BOUNDS_PX = 6.0  # "bounds": room edge within this of a parallel wall face, overlap > 50 %

# Training
BATCH_SHEETS = 4  # Per step: 4 global + 4 * DETAIL_CROPS detail views
NUM_WORKERS = 4  # Note: Colab A100 has 12 vCPUs, T4 2; set to the CPU count of the runtime
PREFETCH = 4
LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 1000
CLIP_NORM = 0.1
AMP = True  # bfloat16 autocast where supported (A100, L4), else float16 + GradScaler (T4)
COMPILE = False  # Note: torch.compile of backbone and stem once shapes are fixed and runs long
CHECKPOINT_MINUTES = 15
TRAIN_FRACTION = 1.0  # Share of training buildings used (whole buildings, nested, fixed salt);
# below 1 the epochs scale by 1 / TRAIN_FRACTION, so a data-scaling run keeps the step count
# Settings that shape the model weights: resuming a checkpoint with other values is refused
SHAPE_SETTINGS = (
    "BACKBONE", "BACKBONE_LAYERS", "EMBED_DIM", "PATCH", "UNFREEZE_BLOCKS", "FPN_DIMS",
    "STEM_DIMS", "DENSE_DIM", "PEAK_DIM", "D_MODEL", "DEC_LAYERS", "DEC_HEADS", "DEC_POINTS",
    "LEVELS", "FFN_DIM", "POLY_QUERIES", "POLY_VERTICES", "LINE_QUERIES", "ANNO_QUERIES",
    "REL_DIM", "LINE_CLASSES", "ANNO_CLASSES", "POLY_CLASSES", "DENSE_CHANNELS", "PEAK_CHANNELS",
    "REL_TYPES", "DETAIL_MASKS",
)
PRINT_STEPS = 200
EMA_DECAY = 0.999  # Exponential moving average of the weights after every step; 0 = off
EMA_WARMUP = 10  # Decay of EMA update n = min(EMA_DECAY, (1 + n) / (EMA_WARMUP + n)), so early runs
# are not evaluated on near-initial weights (0.999 alone averages ~1,000 steps)
MAX_NONFINITE = 20  # Consecutive steps with a non-finite loss that abort the run
EOS_WEIGHT = 0.1  # Class weight of "none" in the query classification losses

# Stage -> trainable parts, data ("cached" features or "images"), epochs, LR scale, losses
# Parts: backbone_top, stem, fusion, dense, vector, annotation, relation (model.PARTS)
STAGES = {
    "dense": {"train": ("stem", "fusion", "dense"), "data": "cached", "epochs": 20, "lr": 1.0,
              "losses": ("seg", "junction")},
    "vector": {"train": ("vector",), "data": "cached", "epochs": 30, "lr": 1.0,
               "losses": ("vector",)},
    "annotation": {"train": ("annotation", "relation"), "data": "cached", "epochs": 30,
                   "lr": 1.0, "losses": ("annotation", "association", "topology")},
    "joint": {"train": ("backbone_top", "stem", "fusion", "dense", "vector", "annotation",
                        "relation"), "data": "images", "epochs": 20, "lr": 0.5,
              "losses": ("seg", "junction", "vector", "annotation", "association", "topology")},
    "aux": {"train": ("backbone_top", "stem", "fusion", "dense", "vector", "annotation",
                      "relation"), "data": "images", "epochs": 10, "lr": 0.25,
            "losses": ("seg", "junction", "vector", "annotation", "association", "topology",
                       "reproj", "nll", "metric")},
    # Room stage on CubiCasa5K (rooms.py, research/experiments/planformer_rooms.py), not in
    # STAGE_ORDER: its own run trains every part end to end
    "rooms": {"train": ("encoder", "stem", "decoder", "head"), "data": "images", "epochs": 40,
              "lr": 1.0, "losses": ("semantic", "boundary", "opening", "corner", "offset")},
}
STAGE_ORDER = ("dense", "vector", "annotation", "joint")  # M3 appends "aux"

# Evaluation (engine.evaluate): one prediction rule for training, evaluation and inference
MASK_THRESHOLD = 0.5
VAL_MASK_THRESHOLDS = (0.20, 0.35, 0.50, 0.65, 0.80)
VAL_PEAK_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)
PEAK_TOL = 2.0  # Junction / endpoint match radius in target cells (2 cells = 8 view px)
ROOM_GRID = 256  # Raster of the room-IoU metric over the global view
ROOM_IOU = 0.5  # A predicted room matches a true room at this mask IoU
SELECT = {  # Stage -> metrics whose mean selects the best checkpoint of the stage
    "dense": ("wall_iou", "junction_f1"), "vector": ("room_f1", "line_f1"),
    "annotation": ("dimension_f1",), "joint": ("room_f1", "line_f1", "dimension_f1"),
    "aux": ("room_f1", "line_f1", "dimension_f1"),
}

# Loss weights of plan 4.1: L = sum_t LAMBDA_t * L_t
LAMBDA_SEG = 1.0
LAMBDA_JUNCTION = 1.0
LAMBDA_VECTOR = 1.0
LAMBDA_ANNOTATION = 1.0
LAMBDA_TOPOLOGY = 0.5
LAMBDA_REPROJ = 0.5
LAMBDA_METRIC = 0.1
LAMBDA_ASSOCIATION = 0.5
LAMBDA_NLL = 0.1
LAMBDA_KD = 0.0  # Set only by models/distillation/train_kd.py (research mode)

# Terms inside the losses
DICE_WEIGHT = 1.0  # L_seg = BCE + DICE_WEIGHT * Dice
OPENING_POS_WEIGHT = 1.0
OPENING_BATCH_DICE = False
FOCAL_ALPHA = 2.0  # Penalty-reduced focal loss of the heatmaps (CornerNet / CenterNet)
FOCAL_BETA = 4.0
OFFSET_WEIGHT = 1.0
CLS_WEIGHT = 2.0  # Query losses and matching costs share these weights
L1_WEIGHT = 5.0
CORNER_WEIGHT = 1.0
EDGE_WEIGHT = 1.0
ANGLE_WEIGHT = 1.0
EXT_WEIGHT = 2.0
SIGMA_MIN_PX = 0.5  # Floor of the predicted positional std (NLL term)
RASTER_STRIDE = 8  # Soft rasteriser grid of the reprojection loss
RASTER_SIGMA = 1.0  # Line half-width of the soft rasteriser, grid cells
METRIC_SCALE_M = 0.01  # Station errors are divided by this before squaring
METRIC_PRIOR_SIGMA_M = 0.05  # Prior std of a drawn station position in the metric loss
LOSS_PROBE_STEPS = 50  # Steps of the loss-scale probe before a stage (logged, plan 4.1)

# Rooms (CubiCasa5K stage): dense maps at the 256 evaluation frame of Raster2Seq (arXiv
# 2602.09016) decoded to room polygons with types and door / window segments (rooms.py)
ROOM_DATASET_DIR = DATA_DIR / "datasets" / "cubicasa5k_r2s"  # <split>/images_256.npy, ...
ROOM_CATEGORIES = ("Outdoor", "Kitchen", "Living Room", "Bed Room", "Bath", "Entry", "Storage",
                   "Garage", "Undefined")  # Room categories 0-8; semantic class = category + 1
ROOM_OPENINGS = (9, 10)  # Window, door categories; opening mask channels in this order
ROOM_FRAME = 256  # Evaluation frame px: targets, outputs, decode and predictions
ROOM_INPUT = 256  # Note: 256 = the Raster2Seq input; 512 = images_512.npy (separate variant)
# Targets and scores always use the official 256-frame GT (annotations.json); the 512 crops
# match that frame only to <= 1 px (ResizeAndPad floors the size, pads pad // 2)
ROOM_UPSAMPLE = 2  # Network input side ROOM_FRAME * ROOM_UPSAMPLE, so thin walls survive
ROOM_BACKBONE = "convnext_tiny"  # Note: or "convnext_small", "dinov3_convnext_tiny"
# (DINOV3_CONVNEXT_HUB), "dinov3_vits16", "dinov3_vitb16" (DINOV3_HUB), "none"
ROOM_STEM_DIM = 32  # Stride-2 RGB stem: the lateral at the output resolution
ROOM_DEC_DIMS = (256, 192, 128, 64, 48)  # UNet decoder at strides 32, 16, 8, 4, 2 of the input
ROOM_BOUNDARY_PX = 2  # cv2 thickness of the room edges in the boundary target (2: 3 px wide)
ROOM_OPENING_PX = 2  # cv2 thickness of 2-point openings in the opening masks (2: 3 px wide)
ROOM_CORNER_SIGMA = 1.5  # Gaussian of the corner heatmap target, px
ROOM_PRIORS = (0.1, 0.02, 0.01)  # Initial boundary, opening and corner probabilities
ROOM_DIHEDRAL = True  # Random flip + quarter turn (8 transforms) of image and polygons
ROOM_JITTER = 0.1  # Largest relative change of brightness, contrast, saturation and gamma
# Print and scan effects on the input (rooms.scan): line and paper tone, resolution loss, blur,
# sensor noise and JPEG; geometry unchanged, so the targets stay exact
ROOM_SCAN_P = 0.0  # Share of training images degraded with values drawn from ROOM_SCAN; 0 = off
ROOM_SCAN = {  # Uniform range per effect, drawn per image
    "ink": (0.0, 0.4),  # Grey level that black becomes
    "paper": (0.8, 1.0),  # Grey level that white becomes
    "scale": (0.5, 1.0),  # Down- and upsampled by this factor (lower scan resolution)
    "blur": (0.0, 1.0),  # Gaussian sigma, input px
    "noise": (0.0, 0.04),  # Std of additive Gaussian noise, intensity in [0, 1]
    "jpeg": (30.0, 95.0),  # JPEG quality
}
# Degraded copies of the val images (val only, never test): name -> one value per ROOM_SCAN effect
ROOM_DEGRADE = {
    "light": {"ink": 0.1, "paper": 0.95, "scale": 0.85, "blur": 0.4, "noise": 0.01, "jpeg": 85.0},
    "medium": {"ink": 0.25, "paper": 0.9, "scale": 0.7, "blur": 0.7, "noise": 0.02, "jpeg": 60.0},
    "strong": {"ink": 0.35, "paper": 0.85, "scale": 0.6, "blur": 0.9, "noise": 0.03, "jpeg": 40.0},
}
ROOM_LAMBDA_SEMANTIC = 1.0  # CE + Dice over the 10 classes
ROOM_LAMBDA_BOUNDARY = 1.0  # BCE + Dice; 0 = no boundary channel (decode ignores it)
ROOM_LAMBDA_OPENING = 1.0  # BCE + Dice of window and door masks
ROOM_LAMBDA_CORNER = 1.0  # Penalty-reduced focal loss (FOCAL_ALPHA, FOCAL_BETA)
ROOM_LAMBDA_OFFSET = 1.0  # Sub-pixel corner offset L1
ROOM_DICE = 1.0  # Dice weight next to CE / BCE
ROOM_BATCH = 16
ROOM_WORKERS = 8  # Note: Colab A100 has 12 vCPUs; decode and tuning share them
ROOM_LR = 2e-4  # Decoder and head; the pretrained encoder trains at ROOM_LR * ROOM_BACKBONE_LR
ROOM_BACKBONE_LR = 0.5
# DINOv3 encoders: block b of 12 at ROOM_LAYER_DECAY^(11 - b) on top (final norm as block 11,
# embeddings below block 0), the usual ViT fine-tuning recipe (BEiT, ViTDet)
ROOM_LAYER_DECAY = 0.75
ROOM_WARMUP_STEPS = 500
ROOM_CLIP_NORM = 1.0
ROOM_TTA = True  # Probabilities averaged over the 8 dihedral transforms before decoding
# Decode: defaults before tuning; tuned on val (coordinate search over ROOM_TUNE, official
# metric) and stored in RUN_DIR / "decode.json"; never tuned on test
ROOM_DECODE = {
    "boundary_t": 0.5,  # Interior = room class and boundary probability below this
    "watershed": 0.0,  # Distance-transform seeds at least this deep split components; 0 = off
    "grow_px": 2.0,  # Components grow back by up to this into room pixels (boundary width)
    "min_area": 100.0,  # Protocol: rooms need area >= 100 px^2 and >= 3 corners
    "eps": 1.5,  # approxPolyDP tolerance, px
    "peak_t": 0.3,  # Corner peaks (3 x 3 maxima) above this
    "snap_px": 4.0,  # Vertices snap to the nearest corner peak within this; 0 = off
    "collinear_deg": 10.0,  # Vertices turning less than this are dropped
    "manhattan_deg": 5.0,  # Edges within this of an axis become axis-parallel; 0 = off
    "opening_t": 0.5,  # Opening mask probability threshold
    "opening_min_px": 4.0,  # Smaller opening components are dropped
}
ROOM_TUNE = {
    "boundary_t": (0.3, 0.4, 0.5, 0.6, 0.7), "watershed": (0.0, 3.0, 5.0),
    "grow_px": (1.0, 2.0, 3.0, 4.0), "eps": (1.0, 1.5, 2.0, 3.0), "peak_t": (0.2, 0.3, 0.5),
    "snap_px": (0.0, 2.0, 4.0, 6.0), "collinear_deg": (5.0, 10.0, 15.0, 20.0),
    "manhattan_deg": (0.0, 5.0, 10.0), "opening_t": (0.3, 0.4, 0.5, 0.6),
    "opening_min_px": (2.0, 4.0, 8.0),
}
ROOM_TUNE_PASSES = 2  # Coordinate-search passes over ROOM_TUNE

# TODO PF-41 (M2): Product recipe from Study A on licence-clean data (plan 4.0)
# How: entries "product_rooms" (+ seeds) with the Study A finalist settings: DINOv3 ConvNeXt-T,
# How:   boundary map on, eight-view averaging, print and scan effects always on, EMA, AdamW
# How: data: generator sheets at 150-300 dpi in tiles plus redacted office plans of training
# How:   cases (validation/README.md split); never CubiCasa5K or Raster2Seq: the registry gives
# How:   the weights licence class "product" only then (ADR-011)
# How: selection on validation only; real validation cases report per case (TV-PF)
# Test: TU-PF-85

# Experiments: name -> overrides of the settings above, applied once at import; a run picks its
# entry by TRAJANOS_EXPERIMENT and its replicate by TRAJANOS_SEED. Settings change only through a
# commit of this table; matched controls and budgets are listed in the experiment protocol
# (protocol: README, Experiments). Dict settings merge per key: {"STAGES": {"dense": {...}}}
EXPERIMENT = os.environ.get("TRAJANOS_EXPERIMENT", "base")
EXPERIMENTS = {
    "base": {},  # DINOv3 ViT-S/16 frozen, cached features of fixed views, dense stage
    "smoke": {"CACHE_SHEETS": {"train": 64, "val": 32}, "STAGES": {"dense": {"epochs": 2}},
              "WARMUP_STEPS": 20},  # Pipeline check in minutes: cache, train, resume, register
    # Learning check without pretrained weights, about 15 min on a laptop GPU (MPS)
    "sanity": {"BACKBONE": "none", "IMAGE_SIZE": 512, "LR": 1e-3, "WARMUP_STEPS": 50,
               "CACHE_SHEETS": {"train": 400, "val": 42}, "STAGES": {"dense": {"epochs": 6}}},
    # Backbone (live on the same fixed views where a second cache would not fit the disk)
    "vitb16": {"BACKBONE": "dinov3_vitb16", "FEATURE_CACHE": False},  # A cache: ~220 GB
    "convnext": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False},  # ImageNet-1k (OD-05)
    "stem_only": {"BACKBONE": "none"},  # No pretrained features: the CNN stem alone
    "no_stem_laterals": {"STEM_LATERALS": False},  # Thin lines from the stride-16 ViT alone
    # Losses
    "dice_0": {"DICE_WEIGHT": 0.0},
    "dice_2": {"DICE_WEIGHT": 2.0},
    "focal_a1": {"FOCAL_ALPHA": 1.0},
    "focal_b2": {"FOCAL_BETA": 2.0},
    "peak_sigma_15": {"PEAK_SIGMA": 1.5},
    "opening_pos4": {"OPENING_POS_WEIGHT": 4.0},
    "opening_batch_dice": {"OPENING_BATCH_DICE": True},
    "detail_masks": {"DETAIL_MASKS": True},
    "convnext_opening_pos4": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False,
                              "OPENING_POS_WEIGHT": 4.0},
    "convnext_opening_batch_dice": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False,
                                    "OPENING_BATCH_DICE": True},
    "convnext_detail_masks": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False,
                              "DETAIL_MASKS": True},
    # Optimisation
    "ema_off": {"EMA_DECAY": 0.0},
    "lr_1e-4": {"LR": 1e-4},
    "lr_4e-4": {"LR": 4e-4},
    # Views: random views per epoch (frozen backbone live, one crop per sheet like the cache),
    # then photometric augmentation on top of them
    "views_random": {"STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1,
                     "AUGMENT": False},
    "opening_crops": {"STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1,
                      "AUGMENT": False, "OPENING_CROP_SHARE": 0.33},
    "convnext_views_random": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False,
                              "STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1,
                              "AUGMENT": False},
    "convnext_opening_crops": {"BACKBONE": "convnext_tiny", "FEATURE_CACHE": False,
                               "STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1,
                               "AUGMENT": False, "OPENING_CROP_SHARE": 0.33},
    "aug": {"STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1},
    "aug_strong": {"STAGES": {"dense": {"data": "images"}}, "DETAIL_CROPS": 1,
                   "AUG_CONTRAST": (0.5, 1.5), "AUG_INK": (0.0, 0.5), "AUG_BLUR": (0.0, 2.0),
                   "AUG_NOISE": (0.0, 0.06), "AUG_JPEG_P": 0.6},
    "view_768": {"IMAGE_SIZE": 768, "FEATURE_CACHE": False},  # Less context per view, same dpi
    # Data scaling: shares of the training buildings (100 % = base)
    "data_10": {"TRAIN_FRACTION": 0.1},
    "data_30": {"TRAIN_FRACTION": 0.3},
    # Room stage on CubiCasa5K (research/experiments/planformer_rooms.py); each variant changes
    # one setting of rooms_convnext, the headline candidate (the ROOM_ defaults)
    "rooms_convnext": {},
    "rooms_dinov3_s": {"ROOM_BACKBONE": "dinov3_vits16"},
    "rooms_dinov3_b": {"ROOM_BACKBONE": "dinov3_vitb16"},
    # Candidates added before any test score (Study A amendment, 17 Dec 2026): the ConvNeXt-T
    # architecture with DINOv3 weights, and the larger ImageNet-1k ConvNeXt-S
    "rooms_dinov3_convnext_t": {"ROOM_BACKBONE": "dinov3_convnext_tiny"},
    "rooms_convnext_s": {"ROOM_BACKBONE": "convnext_small"},
    "rooms_512": {"ROOM_INPUT": 512},  # 512 rendering of the same crops, val only (Study A)
    "rooms_no_boundary": {"ROOM_LAMBDA_BOUNDARY": 0.0},
    "rooms_scan": {"ROOM_SCAN_P": 0.5},  # Print and scan effects in training, val only
    # Batch 8 for 18 GB Apple GPUs (batch 16 swaps there): its own configuration, never pooled
    # with rooms_convnext seeds
    "rooms_convnext_b8": {"ROOM_BATCH": 8, "ROOM_WORKERS": 4},
    # Pipeline checks: CPU minutes on a tiny dataset; a short real-data run on a laptop GPU
    "rooms_smoke": {"ROOM_BACKBONE": "none", "ROOM_UPSAMPLE": 1, "ROOM_STEM_DIM": 16,
                    "ROOM_DEC_DIMS": (32, 32, 32, 16, 16), "ROOM_BATCH": 2, "ROOM_WORKERS": 0,
                    "ROOM_WARMUP_STEPS": 2, "ROOM_LR": 3e-3, "ROOM_TUNE_PASSES": 1,
                    "STAGES": {"rooms": {"epochs": 2}}, "CHECKPOINT_MINUTES": 0},
    "rooms_sanity": {"ROOM_BATCH": 8, "ROOM_WORKERS": 4, "ROOM_WARMUP_STEPS": 100,
                     "ROOM_TUNE_PASSES": 1, "STAGES": {"rooms": {"epochs": 1}}},
}
RUN_SEEDS = (42, 43, 44)  # Replicates of a finalist (init and data order; splits never change)
RUN_SEED = int(os.environ.get("TRAJANOS_SEED", RUN_SEEDS[0]))


def merged(base, new, where):
    """Override new over base: dicts merge per key (an unknown key raises), others replace."""
    if not isinstance(base, dict) or not isinstance(new, dict):
        return new
    unknown = sorted(set(new) - set(base))
    if unknown:
        raise InvalidInput(f"{where} has no keys {unknown}; known: {sorted(base)}")
    return base | {k: merged(base[k], v, f"{where}[{k!r}]") for k, v in new.items()}


def experiment_overrides(settings, experiments, name):
    """Checked overrides {SETTING: value} of one experiment against the given settings."""
    if name not in experiments:
        raise InvalidInput(f"unknown experiment {name!r} (TRAJANOS_EXPERIMENT); known: "
                           f"{sorted(experiments)}")
    unknown = sorted(set(experiments[name]) - set(settings))
    if unknown:
        raise InvalidInput(f"experiment {name}: {unknown} are no primary settings of "
                           f"planformer/config.py (derived ones follow their primary setting)")
    return {k: merged(settings[k], v, f"experiment {name}: {k}")
            for k, v in experiments[name].items()}


def incompatible_settings(saved, current):
    """Model and view mismatches; weights predating the optional residual have no such branch."""
    saved = {"DETAIL_MASKS": False} | saved
    return [key for key in (*SHAPE_SETTINGS, "IMAGE_SIZE") if saved.get(key) != current[key]]


if RUN_SEED not in RUN_SEEDS:
    raise InvalidInput(f"TRAJANOS_SEED {RUN_SEED} is not one of RUN_SEEDS {RUN_SEEDS}")
globals().update(experiment_overrides(
    {k: v for k, v in globals().items()
     if k.isupper() and k not in _imported and not k.startswith(("EXPERIMENT", "RUN_SEED"))},
    EXPERIMENTS, EXPERIMENT,
))

# Derived settings (after the overrides, so they follow an overridden primary setting)
RUN_NAME = f"{EXPERIMENT}-s{RUN_SEED}"
DATASET_DIR = DATA_DIR / "datasets" / DATASET  # Local copy (shards.copy_dataset), registry path
# Frozen-backbone cache, shared by the experiments with the same backbone, views and sheets
FEATURE_DIR = DATA_DIR / "features" / "planformer" / DATASET / (
    f"{BACKBONE}-{IMAGE_SIZE}px-{CACHE_SHEETS['train']}+{CACHE_SHEETS['val']}x{1 + CACHE_CROPS}")
# Checkpoints on the local disk, per run, outside MODEL_DIR (on Colab MODEL_DIR links to Drive)
CHECKPOINT_DIR = DATA_DIR / "checkpoints" / "planformer" / RUN_NAME
MIRROR_DIR = DRIVE_DIR / "runs" / "planformer" / RUN_NAME  # Copies, made only if DRIVE_DIR exists
# Run folder: settings.json, metrics.jsonl (one line per evaluated epoch), result.json, test.json
RUN_DIR = Path(os.environ.get("TRAJANOS_RUN_DIR", MODEL_DIR / "planformer" / RUN_NAME))
BACKBONE_WEIGHTS = BACKBONE_DIR / f"{BACKBONE}.pth"  # Copy of the loaded weights (registry)
BACKBONE_LAYERS = BACKBONE_TAPS[BACKBONE]  # Fused blocks of BACKBONE (feature cache layout)
TILE = IMAGE_SIZE  # Inference tiles at NATIVE_DPI share a batch with the global view: same size
LOSS_WEIGHTS = {
    "seg": LAMBDA_SEG, "junction": LAMBDA_JUNCTION, "vector": LAMBDA_VECTOR,
    "annotation": LAMBDA_ANNOTATION, "topology": LAMBDA_TOPOLOGY, "reproj": LAMBDA_REPROJ,
    "metric": LAMBDA_METRIC, "association": LAMBDA_ASSOCIATION, "nll": LAMBDA_NLL, "kd": LAMBDA_KD,
}
