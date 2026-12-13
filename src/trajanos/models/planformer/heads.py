"""PlanFormer heads: dense maps, deformable query decoder, vector, annotation and relation heads."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from trajanos.models.planformer.config import (
    DENSE_CHANNELS,
    DENSE_DIM,
    DETAIL_MASKS,
    FPN_DIMS,
    HEATMAP_PRIOR,
    MASK_PRIOR,
    PEAK_CHANNELS,
    PEAK_DIM,
    STEM_DIMS,
    STEM_LATERALS,
)


class DenseHead(nn.Module):
    """Wall and opening masks on P4; junction and endpoint heatmaps with offsets at stride 2."""

    def __init__(self):
        """Mask branch on P4 and a stride-2 peak branch on upsampled P4 plus the stem's s2 map."""
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Conv2d(FPN_DIMS[0], DENSE_DIM, 3, padding=1),
            nn.GroupNorm(16, DENSE_DIM),
            nn.GELU(),
            nn.Conv2d(DENSE_DIM, DENSE_DIM, 3, padding=1),
            nn.GroupNorm(16, DENSE_DIM),
            nn.GELU(),
        )
        self.out = nn.Conv2d(DENSE_DIM, len(DENSE_CHANNELS), 1)

        # Peaks at stride 2: the two face junctions of a thin wall stay >= 2 cells apart there
        self.peak_reduce = nn.Conv2d(DENSE_DIM, PEAK_DIM, 1)
        self.peak_lat = nn.Conv2d(STEM_DIMS[0], PEAK_DIM, 1)
        self.peak_blocks = nn.Sequential(
            nn.Conv2d(PEAK_DIM, PEAK_DIM, 3, padding=1),
            nn.GroupNorm(8, PEAK_DIM),
            nn.GELU(),
            nn.Conv2d(PEAK_DIM, PEAK_DIM, 3, padding=1),
            nn.GroupNorm(8, PEAK_DIM),
            nn.GELU(),
        )
        self.peak_out = nn.Conv2d(PEAK_DIM, len(PEAK_CHANNELS), 1)

        # Output init: small weights so every pixel starts at its prior (RetinaNet / CenterNet)
        for out in (self.out, self.peak_out):
            nn.init.normal_(out.weight, std=0.01)
        with torch.no_grad():
            self.out.bias.fill_(math.log(MASK_PRIOR / (1 - MASK_PRIOR)))  # logit(0.05) = -2.94
            self.peak_out.bias.zero_()  # Offsets: sigmoid 0.5 = cell centre
            self.peak_out.bias[:2] = math.log(HEATMAP_PRIOR / (1 - HEATMAP_PRIOR))  # -4.60
        self.mask_residual = None
        if DETAIL_MASKS:
            self.mask_residual = nn.Conv2d(PEAK_DIM, len(DENSE_CHANNELS), 2, stride=2, bias=False)
            nn.init.zeros_(self.mask_residual.weight)

    def forward(self, p4, s2):
        """Mask logits [N, 2, H / 4, W / 4] and peak logits [N, 6, H / 2, W / 2] (offsets raw)."""
        h = self.blocks(p4)  # Run on detail views only (global views have no dense targets)
        x = F.interpolate(self.peak_reduce(h), size=s2.shape[-2:])
        if STEM_LATERALS:
            x = x + self.peak_lat(s2)
        detail = self.peak_blocks(x)
        masks = self.out(h)
        if self.mask_residual is not None:
            masks = masks + self.mask_residual(detail)
        return masks, self.peak_out(detail)


def ms_deform_attn(value, shapes, loc, weights):
    """Multi-scale deformable attention in pure PyTorch: [B, Q, heads * dim] from sampled values."""
    # TODO PF-20 (M2): Deformable transformer decoder
    # How: value [B, sum(HW), heads, dim] split per level by shapes [LEVELS, 2] (h, w)
    # How: loc [B, Q, heads, LEVELS, P, 2] in [0, 1]; weights [B, Q, heads, LEVELS, P]
    # How: per level: v = value_l.flatten(2).transpose(1, 2).reshape(B * heads, dim, h, w)
    # How: grid = 2 * loc[:, :, :, l] - 1 -> [B * heads, Q, P, 2]; F.grid_sample(v, grid,
    # How: mode="bilinear", padding_mode="zeros", align_corners=False) -> [B * heads, dim, Q, P]
    # How: stack levels, multiply by weights, sum over levels and points -> [B, Q, heads * dim]
    # How: same math as ms_deform_attn_core_pytorch of the Deformable DETR reference code
    # How: (no custom CUDA build on Colab; runs on CPU, MPS and CUDA alike)
    # Fast: one grid_sample per level for all queries, heads and points of the batch
    # Test: TU-PF-19
    raise NotImplementedError


class MSDeformAttn(nn.Module):
    """Deformable cross-attention: offsets around the reference geometry, weights per point."""

    def __init__(self, ref_kind):
        """Projections by D_MODEL, DEC_HEADS, LEVELS, DEC_POINTS; ref_kind point, segment or box."""
        # How: sampling_offsets = Linear(D_MODEL, DEC_HEADS * LEVELS * DEC_POINTS * 2) with the
        # How: Deformable DETR init (zero weight, bias = head directions on a circle)
        # How: attention_weights = Linear(D_MODEL, DEC_HEADS * LEVELS * DEC_POINTS) (zero init)
        # How: value_proj and output_proj = Linear(D_MODEL, D_MODEL), xavier init
        # Test: TU-PF-19
        super().__init__()
        raise NotImplementedError

    def forward(self, query, ref, value, shapes):
        """Attended features [B, Q, D_MODEL]; ref [B, Q, 2 | 4 | 5] in view coords [0, 1]."""
        # How: point (polygon vertex): loc = ref + offset / (w_l, h_l) (offsets in cells of level l)
        # How: segment (line, ref x0 y0 x1 y1): base points at t_k = k / (DEC_POINTS - 1) along the
        # How: segment, loc = base + offset * length / DEC_POINTS (rotated into the segment frame)
        # How: box (annotation, ref cx cy w h angle): loc = centre + R(angle) (offset * (w, h) / 2)
        # How: weights = softmax over LEVELS * DEC_POINTS per head; ms_deform_attn; output_proj
        # Fast: value_proj once per decoder call (shared by all layers), not per layer
        # Test: TU-PF-19
        raise NotImplementedError


class QueryDecoder(nn.Module):
    """DEC_LAYERS of self-attention, deformable cross-attention and FFN with box refinement."""

    def __init__(self, ref_kind, ref_dim):
        """Layer stack, per-level input projections and one refinement MLP per layer."""
        # How: input_proj per level: Conv2d(FPN_DIMS[l], D_MODEL, 1) + GroupNorm(32, D_MODEL)
        # How: level_embed = nn.Parameter([LEVELS, D_MODEL]) added to the flattened values
        # How: layer = nn.MultiheadAttention(D_MODEL, DEC_HEADS, batch_first=True) (self), norm,
        # How: MSDeformAttn(ref_kind), norm, FFN(D_MODEL -> FFN_DIM -> D_MODEL, GELU), norm
        # How: refine[l] = MLP(D_MODEL, D_MODEL, ref_dim, 3 layers) predicting deltas in
        # How: inverse-sigmoid space (angle, if any, predicted as (cos, sin) and normalised)
        # Test: TU-PF-19, TU-PF-20
        super().__init__()
        raise NotImplementedError

    def forward(self, pyramid, query, ref, query_pos):
        """Hidden states [DEC_LAYERS, B, Q, D_MODEL] and references [DEC_LAYERS, B, Q, ref_dim]."""
        # How: value = cat over levels of flatten(input_proj(P_l)) + level_embed -> value_proj once
        # How: per layer: q = query + query_pos; self-attention (SDPA inside nn.MultiheadAttention)
        # How: cross: MSDeformAttn(q, ref.detach(), value, shapes); FFN
        # How: ref = sigmoid(inverse_sigmoid(ref.detach()) + refine[l](h)) (Deformable DETR box
        # How: refinement: gradients do not flow through earlier references)
        # How: query_pos = MLP(sine embedding of ref) recomputed after every refinement
        # Fast: one decoder call per view type; every layer's states are returned for deep
        # Fast: supervision without a second pass
        # Test: TU-PF-20
        raise NotImplementedError


class VectorHead(nn.Module):
    """Room polygons (global views) and wall-face / opening lines (detail views)."""

    def __init__(self):
        """Polygon vertex queries and line queries with their decoders and output MLPs."""
        # TODO PF-21 (M2): Vector head with polygon and line queries
        # How: polygons (RoomFormer-style two-level queries): poly_embed [POLY_QUERIES, D_MODEL]
        # How: + vertex_embed [POLY_VERTICES, D_MODEL] -> POLY_QUERIES * POLY_VERTICES vertex
        # How: queries; learned initial vertex refs (sigmoid of a parameter) on a circle per query
        # How: poly_decoder = QueryDecoder("point", 2); room_cls = Linear(D_MODEL,
        # How: len(POLY_CLASSES) + 1) on the mean vertex state of each polygon
        # How: corner = Linear(D_MODEL, 1) and logvar = Linear(D_MODEL, 1) per vertex (NLL head)
        # How: lines: line_embed [LINE_QUERIES, D_MODEL], refs [LINE_QUERIES, 4] learned
        # How: line_decoder = QueryDecoder("segment", 4); line_cls = Linear(D_MODEL,
        # How: len(LINE_CLASSES) + 1); line_logvar = Linear(D_MODEL, 2) (std per endpoint)
        # How: class bias init -log((1 - 0.01) / 0.01) (most queries are "none")
        # Test: TU-PF-20
        super().__init__()
        raise NotImplementedError

    def forward(self, pyramid, view):
        """Dict of poly_* outputs for global rows and line_* outputs for detail rows, per layer."""
        # How: g = view == 0: poly_decoder on pyramid[:, g] -> poly_xy [L, G, Qp, V, 2] (the refs),
        # How: poly_logit [L, G, Qp, C + 1], poly_corner [L, G, Qp, V], poly_logvar [L, G, Qp, V]
        # How: d = view == 1: line_decoder -> line_seg [L, Nd, Ql, 4], line_logit, line_logvar,
        # How: line_embed [Nd, Ql, D_MODEL] (last layer, for the relation head)
        # Fast: each decoder runs once on its view rows (VIEW_QUERIES); no padding queries
        # Test: TU-PF-20
        raise NotImplementedError


class AnnotationHead(nn.Module):
    """Dimension lines with extension lines, text regions and symbols as rotated boxes."""

    def __init__(self):
        """Annotation queries, their decoder and output MLPs."""
        # TODO PF-22 (M2): Annotation and relation heads
        # How: anno_embed [ANNO_QUERIES, D_MODEL], refs [ANNO_QUERIES, 5] (cx cy w h angle)
        # How: anno_decoder = QueryDecoder("box", 5) (own decoder: staged separately from vector)
        # How: anno_cls = Linear(D_MODEL, len(ANNO_CLASSES) + 1)
        # How: ext = MLP(D_MODEL, D_MODEL, 8): the two extension lines as (foot, tip) offsets from
        # How: the dimension line ends in the box frame, scaled by box w (decoded in engine)
        # Test: TU-PF-21
        super().__init__()
        raise NotImplementedError

    def forward(self, pyramid, view):
        """anno_box [L, Nd, Qa, 5], anno_logit, anno_ext [L, Nd, Qa, 2, 4], anno_embed (last)."""
        # How: detail rows only; dimension line = box long axis: centre +- w / 2 (cos, sin)(angle)
        # Fast: one decoder call over all detail views
        # Test: TU-PF-21
        raise NotImplementedError


class RelationHead(nn.Module):
    """Typed pair scores between line and annotation queries (REL_TYPES, REL_GROUPS)."""

    def __init__(self):
        """Per relation: source and target projections to REL_DIM and a pair-geometry MLP."""
        # How: src[r], dst[r] = Linear(D_MODEL, REL_DIM); symmetric relations share one projection
        # How: geom = MLP(6, 32, len(REL_TYPES)) on detached pair geometry of the predicted refs:
        # How: centre dx, dy, distance, |cos| and |sin| of the angle difference, min endpoint gap
        # Test: TU-PF-21
        super().__init__()
        raise NotImplementedError

    def forward(self, line_embed, anno_embed, line_seg, anno_box):
        """rel_logit dict: relation -> [Nd, Q_src, Q_dst] (last decoder layer)."""
        # How: logit_r = einsum("bqd,bkd->bqk", src[r](h_s), dst[r](h_t)) / sqrt(REL_DIM)
        # How: + geom(pair features)[..., r]; symmetric: (logit + logit.transpose(1, 2)) / 2
        # How: diagonal of same-group relations masked to -inf (no self relations)
        # Fast: one einsum per relation over the whole batch; geometry features computed once per
        # Fast: group pair and shared by its relations
        # Test: TU-PF-21
        raise NotImplementedError
