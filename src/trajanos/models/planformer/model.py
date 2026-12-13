"""The PlanFormer nn.Module (PARTS), its Outputs layout and build_model."""

from collections import namedtuple

from torch import nn

# Trainable parts by attribute name; config.STAGES names them in "train"
PARTS = ("backbone_top", "stem", "fusion", "dense", "vector", "annotation", "relation")

# Model outputs of one batch; L = DEC_LAYERS (deep supervision), G global rows, Nd detail rows
# dense [Nd, len(DENSE_CHANNELS), S / 4, S / 4] logits
# poly_xy [L, G, POLY_QUERIES, POLY_VERTICES, 2] in [0, 1], poly_logit [L, G, Qp, C + 1],
# poly_corner [L, G, Qp, V] logits, poly_logvar [L, G, Qp, V]
# line_seg [L, Nd, LINE_QUERIES, 4] in [0, 1], line_logit [L, Nd, Ql, C + 1], line_logvar [L, Nd,
# Ql, 2]; anno_box [L, Nd, ANNO_QUERIES, 5], anno_logit [L, Nd, Qa, C + 1], anno_ext [L, Nd, Qa,
# 2, 4]; rel_logit: dict relation -> [Nd, Q_src, Q_dst]; token [N, C] pooled backbone token
# p16 [N, FPN_DIMS[2], S / 16, S / 16] fused features (feature distillation, quality signals)
# A head that is not built or not run leaves its fields None
Outputs = namedtuple(
    "Outputs",
    "dense poly_xy poly_logit poly_corner poly_logvar line_seg line_logit line_logvar anno_box "
    "anno_logit anno_ext rel_logit token p16",
)


class PlanFormer(nn.Module):
    """Backbone, stem, fusion and the heads; one forward pass over global and detail views."""

    def __init__(self, heads, vit=None):
        """Parts for the given heads ("dense", "vector", "annotation", "relation")."""
        # TODO PF-13 (M1): Model assembly and forward pass
        # How: self.backbone = backbone.Backbone(vit); self.backbone_top is a view on
        # How: backbone.vit.blocks[-UNFREEZE_BLOCKS:] + norm (for set_trainable, no extra weights)
        # How: self.stem = CNNStem(); self.fusion = Fusion(EMBED_DIM[BACKBONE])
        # How: heads.DenseHead / VectorHead / AnnotationHead / RelationHead for the named heads
        # How: (M1 builds only "dense"; later stages load M1 weights with strict=False)
        # Test: TU-PF-22
        super().__init__()
        raise NotImplementedError

    def forward(self, x, view, box, rot, sheet, scale, features=None):
        """Outputs of a view batch x [N, 1, S, S] float in [0, 1] (channels_last)."""
        # How: maps, token = self.backbone(x) unless features (cached float16 maps) are given:
        # How: then maps = list(features.unbind(1)) cast to the autocast dtype, token = mean of the
        # How: last map over space (the cache stores no class token)
        # How: stem = self.stem(x); pyramid = self.fusion(maps, stem, view, box, rot, sheet, scale)
        # How: dense on detail rows (pyramid[0][view == 1]); vector / annotation on their rows;
        # How: relation on the last-layer embeddings and detached geometry
        # How: return Outputs(...) with None for heads not built
        # Fast: one backbone call for all views of the batch; heads see only their rows
        # Test: TU-PF-22
        raise NotImplementedError


def build_model(heads=("dense", "vector", "annotation", "relation"), vit=None):
    """PlanFormer on DEVICE in channels_last memory format, optionally torch.compile'd."""
    # How: model = PlanFormer(heads, vit).to(DEVICE, memory_format=torch.channels_last)
    # How: COMPILE: model.backbone = torch.compile(model.backbone); same for stem (dynamic=False,
    # How: shapes are fixed by IMAGE_SIZE)
    # Fast: channels_last suits the conv parts and tensor cores under autocast
    # Test: TU-PF-22
    raise NotImplementedError
