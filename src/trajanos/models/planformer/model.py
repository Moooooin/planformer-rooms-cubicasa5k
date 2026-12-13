"""The PlanFormer nn.Module (PARTS), its Outputs layout and build_model."""

from collections import namedtuple

import torch
from torch import nn

from trajanos.models.config import DEVICE
from trajanos.models.planformer.backbone import Backbone, CNNStem, Fusion
from trajanos.models.planformer.config import (
    BACKBONE,
    BACKBONE_TAPS,
    COMPILE,
    EMBED_DIM,
    STAGES,
    UNFREEZE_BLOCKS,
)
from trajanos.models.planformer.heads import AnnotationHead, DenseHead, RelationHead, VectorHead

# Trainable parts by attribute name; config.STAGES names them in "train"
PARTS = ("backbone_top", "stem", "fusion", "dense", "vector", "annotation", "relation")
HEADS = PARTS[3:]  # The parts built on request

# Model outputs of one batch; L = DEC_LAYERS (deep supervision), G global rows, Nd detail rows
# dense [Nd, len(DENSE_CHANNELS), S / 4, S / 4] mask logits
# peak [Nd, len(PEAK_CHANNELS), S / PEAK_STRIDE, S / PEAK_STRIDE] heatmap and raw offset logits
# poly_xy [L, G, POLY_QUERIES, POLY_VERTICES, 2] in [0, 1], poly_logit [L, G, Qp, C + 1],
# poly_corner [L, G, Qp, V] logits, poly_logvar [L, G, Qp, V]
# line_seg [L, Nd, LINE_QUERIES, 4] in [0, 1], line_logit [L, Nd, Ql, C + 1], line_logvar [L, Nd,
# Ql, 2]; anno_box [L, Nd, ANNO_QUERIES, 5], anno_logit [L, Nd, Qa, C + 1], anno_ext [L, Nd, Qa,
# 2, 4]; rel_logit: dict relation -> [Nd, Q_src, Q_dst]; token [N, C] pooled backbone token
# p16 [N, FPN_DIMS[2], S / 16, S / 16] fused features (feature distillation, quality signals)
# A head that is not built or not run leaves its fields None
Outputs = namedtuple(
    "Outputs",
    "dense peak poly_xy poly_logit poly_corner poly_logvar line_seg line_logit line_logvar "
    "anno_box anno_logit anno_ext rel_logit token p16",
)


class PlanFormer(nn.Module):
    """Backbone, stem, fusion and the heads; one forward pass over global and detail views."""

    def __init__(self, heads, vit=None, backbone=BACKBONE, pretrained=True):
        """Parts for the given heads ("dense", "vector", "annotation", "relation") and backbone."""
        super().__init__()
        self.backbone = Backbone(vit, backbone, pretrained) if backbone != "none" else None
        self.stem = CNNStem()
        self.fusion = Fusion(EMBED_DIM[backbone] * len(BACKBONE_TAPS[backbone]))
        self.dense = DenseHead() if "dense" in heads else None
        self.vector = VectorHead() if "vector" in heads else None
        self.annotation = AnnotationHead() if "annotation" in heads else None
        self.relation = RelationHead() if "relation" in heads else None

    @property
    def backbone_top(self):
        """Last UNFREEZE_BLOCKS blocks and final norm of the backbone (a view, no own weights)."""
        if self.backbone is None:
            return None
        vit = self.backbone.vit
        return nn.ModuleList([*vit.blocks[-UNFREEZE_BLOCKS:], vit.norm])

    def forward(self, x, view, box, rot, sheet, scale, features=None):
        """Outputs of a view batch x [N, 1, S, S] float in [0, 1] (channels_last)."""
        detail = torch.nonzero(view == 1).squeeze(dim=1)  # One host sync, before work is queued

        # Backbone maps: cached float16 features (no class token stored) or one live call
        if features is not None:
            amp = torch.is_autocast_enabled(x.device.type)
            dtype = torch.get_autocast_dtype(x.device.type) if amp else x.dtype
            maps = list(features.to(dtype).unbind(dim=1))  # [N, layers, C, h, w] -> layer maps
            token = maps[-1].mean(dim=(2, 3))
        elif self.backbone is not None:
            maps, token = self.backbone(x)
        else:
            maps, token = [], None

        stem = self.stem(x)
        pyramid = self.fusion(maps, stem, view, box, rot, sheet, scale)
        out = {"token": token, "p16": pyramid[2]}
        if self.dense is not None:  # [Nd, 2, S / 4, S / 4] and [Nd, 6, S / 2, S / 2]
            out["dense"], out["peak"] = self.dense(pyramid[0][detail], stem[0][detail])
        if self.vector is not None:
            out.update(self.vector(pyramid, view))
        if self.annotation is not None:
            out.update(self.annotation(pyramid, view))
        if self.relation is not None:  # Last-layer embeddings, detached geometry
            geometry = out["line_seg"][-1].detach(), out["anno_box"][-1].detach()
            out["rel_logit"] = self.relation(out["line_embed"], out["anno_embed"], *geometry)
        return Outputs(**{field: out.get(field) for field in Outputs._fields})


def stage_heads(stages):
    """Heads trained by the given stages, in order (the model of a run after those stages)."""
    return tuple(dict.fromkeys(p for s in stages for p in STAGES[s]["train"] if p in HEADS))


def build_model(
    heads=HEADS,
    vit=None,
    backbone=BACKBONE,
    pretrained=True,
):
    """PlanFormer on DEVICE in channels_last memory format, optionally torch.compile'd."""
    model = PlanFormer(heads, vit, backbone, pretrained)
    model = model.to(DEVICE, memory_format=torch.channels_last)  # Conv parts, tensor cores
    if COMPILE:  # In place: state_dict keys stay unchanged; shapes are fixed by IMAGE_SIZE
        if model.backbone is not None:
            model.backbone.compile(dynamic=False)
        model.stem.compile(dynamic=False)
    return model
