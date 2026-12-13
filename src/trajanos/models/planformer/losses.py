"""PlanFormer losses of plan 4.1 (LOSS_WEIGHTS); total_loss returns (loss, parts)."""

import torch
import torch.nn.functional as F

from trajanos.models.distillation.losses import kd_loss
from trajanos.models.planformer.config import (
    DICE_WEIGHT,
    FOCAL_ALPHA,
    FOCAL_BETA,
    LOSS_WEIGHTS,
    OFFSET_WEIGHT,
    OPENING_BATCH_DICE,
    OPENING_POS_WEIGHT,
    PEAK_STRIDE,
    STAGES,
)
from trajanos.models.planformer.data import peak_targets
from trajanos.models.shards import TARGET_STRIDE

# Loss term -> the output field it needs; a head that did not run skips its terms
TERM_OUTPUT = {
    "seg": "dense",
    "junction": "peak",
    "vector": "line_seg",
    "annotation": "anno_box",
    "topology": "rel_logit",
    "association": "rel_logit",
    "reproj": "line_seg",
    "nll": "line_logvar",
    "metric": "line_seg",
    "kd": "p16",
}


def seg_loss(dense, target, valid=None):
    """L_seg = mean BCE + DICE_WEIGHT * (1 - Dice) over the wall and opening channels."""
    z = dense[:, :2].float()  # [Nd, 2, h, w] logits, float32 outside autocast
    y = target[:, :2].float() / 255  # Soft anti-aliased masks
    m = torch.ones_like(z[:, :1]) if valid is None else valid.float()  # [Nd, 1, h, w], 0 = ignore

    positive = None
    if OPENING_POS_WEIGHT != 1:
        positive = z.new_tensor([1.0, OPENING_POS_WEIGHT]).view(2, 1, 1)
    bce = F.binary_cross_entropy_with_logits(z, y, weight=m, pos_weight=positive, reduction="sum")
    bce = bce / (2 * m.sum()).clamp(min=1)  # Mean over the counted pixels of both channels

    # Dice per view and channel, +1 smoothing (an empty channel asks for p = 0)
    p, y = torch.sigmoid(z) * m, y * m
    overlap = 2 * (p * y).sum(dim=(2, 3))
    mass = p.sum(dim=(2, 3)) + y.sum(dim=(2, 3))
    dice = (overlap + 1) / (mass + 1)
    if OPENING_BATCH_DICE:
        opening = (overlap[:, 1].sum() + 1) / (mass[:, 1].sum() + 1)
        dice = torch.stack([dice[:, 0].mean(), opening])
    return bce + DICE_WEIGHT * (1 - dice.mean())


def junction_loss(peak, peaks, valid=None):
    """L_junction = penalty-reduced focal loss of both heatmaps + OFFSET_WEIGHT * offset L1."""
    # Focal loss (CornerNet / CenterNet) on the PEAK_STRIDE grid: targets rendered from the exact
    # points (data.peak_targets); positives are the cells of 255, exactly one per point
    z = peak[:, :2].float()  # [Nd, 2, H, W] junction and endpoint logits
    h, w = z.shape[-2:]
    target = peak_targets(peaks, h, w)
    y = target / 255
    pos = target == 255
    m = 1.0 if valid is None else F.interpolate(valid.float(), size=(h, w))  # 0 = ignore
    p = torch.sigmoid(z)
    l_pos = -((1 - p) ** FOCAL_ALPHA) * F.logsigmoid(z)  # logsigmoid: log p without a clamp
    l_neg = -((1 - y) ** FOCAL_BETA) * p**FOCAL_ALPHA * F.logsigmoid(-z)  # log(1 - p)
    focal = (torch.where(pos, l_pos, l_neg) * m).sum() / (pos * m).sum().clamp(min=1)

    # Offsets at the peak cells only: peak channel c has dx at channel 2 + 2c and dy at 3 + 2c
    keep = peaks[..., 2] >= 0  # [Nd, P], padding rows are -1
    xy = peaks[..., :2] * (TARGET_STRIDE // PEAK_STRIDE)  # Target cells -> heatmap cells
    cell = xy.floor()  # [Nd, P, 2] x, y of the cell that contains the peak
    col = cell[..., 0].long().clamp(0, w - 1)
    row = cell[..., 1].long().clamp(0, h - 1)
    n = torch.arange(len(peaks), device=peak.device)[:, None, None]  # [Nd, 1, 1]
    c = 2 + 2 * peaks[..., 2:3].long().clamp(min=0) + torch.arange(2, device=peak.device)
    pred = torch.sigmoid(peak[n, c, row[..., None], col[..., None]].float())  # [Nd, P, 2]
    err = (pred - (xy - cell)).abs() * keep[..., None]
    offset = err.sum() / (2 * keep.sum()).clamp(min=1)  # Mean over the x and y of all peaks
    return focal + OFFSET_WEIGHT * offset


def vector_loss(outputs, batch, matches):
    """L_vector: polygon and line terms after matching, averaged over decoder layers."""
    # TODO PF-24 (M2): Vector and annotation losses after matching
    # How: polygons, matched (layer l, row g, query q, target t, shift s):
    # How: L_cls = CE(poly_logit, type) with weight EOS_WEIGHT on "none" for unmatched queries
    # How: aligned = gt rolled by alignment_index[s]; L_l1 = |poly_xy[q] - aligned|_1 mean
    # How: L_corner = BCE(poly_corner[q], aligned corner flags)
    # How: L_edge = mean over k of 1 - cos(e_pred_k, e_gt_k), e_k = xy[k + 1] - xy[k] (cyclic),
    # How: only edges that start at a true corner (collinear padding has no own direction)
    # How: lines: L_cls = CE(line_logit, cls, EOS_WEIGHT); L_l1 = |seg - gt (reversed if shift)|_1
    # How: L_vector = CLS_WEIGHT L_cls + L1_WEIGHT L_l1 + CORNER_WEIGHT L_corner + EDGE_WEIGHT
    # How: L_edge, summed over polygons and lines, normalised by matched targets, mean over layers
    # How: queries matched to ignore targets contribute nothing (masked out of every term)
    # Fast: gathers by the Matches index tensors; all layers in one batched computation
    # Test: TU-PF-30
    raise NotImplementedError


def annotation_loss(outputs, batch, matches):
    """L_annotation: class, rotated box, angle and extension-line terms after matching."""
    # How: L_cls = CE(anno_logit, cls, EOS_WEIGHT)
    # How: L_box = |(cx, cy, w, h) - gt|_1; L_angle = 1 - cos(dtheta) for text and symbols,
    # How: 1 - |cos(dtheta)| for dimensions
    # How: L_ext = |ext - gt ext|_1 for dimensions, gt ext order swapped where shift = 1
    # How: L_annotation = CLS_WEIGHT L_cls + L1_WEIGHT L_box + ANGLE_WEIGHT L_angle + EXT_WEIGHT
    # How: L_ext, normalised by matched targets, mean over layers; the class of the target picks
    # How: the fields (texts and symbols have no ext term)
    # Fast: masks by class instead of per-class loops
    # Test: TU-PF-31
    raise NotImplementedError


def relation_loss(rel_logit, batch, matches, names):
    """Mean BCE of typed pair scores against adjacency labels mapped through the matching."""
    # How: per relation r in names: A [Nd, Q_src, Q_dst] = 0; matched query pairs (q, k) whose
    # How: targets (t, u) form a labelled pair of type r in batch.rel get 1
    # How: (scatter of the label pairs through target -> query maps of the last layer)
    # How: pairs with a query matched to an ignore target are masked out; unmatched queries are
    # How: negatives; symmetric relations use the upper triangle only
    # How: BCE with pos_weight = negatives / positives per relation (clamped to 100), mean over r
    # Fast: dense [Nd, Q, Q] targets built by one scatter per relation; no pair loops
    # Test: TU-PF-32
    raise NotImplementedError


def topology_loss(outputs, batch, matches):
    """L_topology = relation_loss over STRUCT_RELS (hosts, parallel, orthogonal adjacency)."""
    # TODO PF-28 (M3): Topology and association losses
    # How: relation_loss(outputs.rel_logit, batch, matches["line"], STRUCT_RELS)
    # How: explicit labels only (labels.json relations), never inferred from predictions
    # Test: TU-PF-32
    raise NotImplementedError


def association_loss(outputs, batch, matches):
    """L_association = relation_loss over ASSOC_RELS (dimension-wall, text-dimension, chains)."""
    # How: relation_loss(outputs.rel_logit, batch, matches, ASSOC_RELS) with the "anno" and
    # How: "line" matches for the two ends of each pair
    # Test: TU-PF-32
    raise NotImplementedError


def soft_lines(seg, prob, size):
    """Soft raster [B, size, size] of segments: 1 - prod_k (1 - p_k exp(-d_k^2 / 2 s^2))."""
    # TODO PF-29 (M3): Reprojection loss by soft rasterisation of walls and openings
    # How: grid centres [size * size, 2] in [0, 1] view coords; d_k = point-to-segment distance
    # How: (projection t clamped to [0, 1]) in grid cells; s = RASTER_SIGMA
    # How: log(1 - m) = sum_k log1p(-p_k g_k) (stable product); m = -expm1(log(1 - m))
    # Fast: [B, K, size^2] on the GPU in float32 at 1 / RASTER_STRIDE resolution (128 x 128),
    # Fast: queries with p < 0.05 dropped before the distance computation
    # Test: TU-PF-33
    raise NotImplementedError


def reproj_loss(outputs, batch):
    """L_reproj = 1 - Dice(soft raster of predicted walls / openings, max-pooled true masks)."""
    # How: p = 1 - softmax(line_logit[-1])[..., none] split by class: walls (wall_face) and
    # How: openings (door + window); m_c = soft_lines(line_seg[-1], p_c, S / RASTER_STRIDE)
    # How: y_c = F.max_pool2d(target masks / 255, RASTER_STRIDE / TARGET_STRIDE) (building
    # How: features only: wall and opening masks, never text or dimensions)
    # How: L_reproj = mean_c (1 - Dice(m_c, y_c)); gradients reach geometry and class scores
    # Test: TU-PF-33
    raise NotImplementedError


def nll_loss(outputs, batch, matches):
    """L_NLL = 0.5 mean(r^2 / s^2 + log s^2) of matched endpoints and corners, s^2 floored."""
    # TODO PF-30 (M3): Positional uncertainty heads trained by Gaussian NLL
    # How: s^2 = SIGMA_MIN_PX^2 + softplus(logvar) in view px^2 (line_logvar per endpoint,
    # How: poly_logvar per true-corner vertex); r = coordinate residual in view px after the
    # How: matching alignment (reversed lines, shifted rings), last decoder layer only
    # How: the geometry is detached inside this term so the NLL trains the variance, not the means
    # Fast: elementwise on the matched entries
    # Test: TU-PF-34
    raise NotImplementedError


def metric_loss(outputs, batch, matches):
    """L_metric: gauge-free station error after the conditional solve against metric truth."""
    # TODO PF-31 (M3): Metric loss after the conditional solver
    # How: per detail view: stations = truth stations of matched wall-face queries
    # How: (batch.line_station); predicted drawn position of station j = mean perpendicular
    # How: coordinate of its matched lines, in metres via batch.meter (differentiable)
    # How: rows: truth dimensions of the view whose two ends hit stations (+1 / -1), y = anno_value
    # How: prior mu0 = drawn positions, cov0 = METRIC_PRIOR_SIGMA_M^2 I; noise sigma =
    # How: engines.reconstruction.config.SIGMA_MIN_M
    # How: prior = linear.prior_factors(mu0, cov0); mean = linear.posterior_from_rows(idx, coef, y,
    # How: sigma, prior) in float64 (CPU if DEVICE is MPS)
    # How: e = mean - station_pos, minus its mean per axis (gauge); L = mean(e^2) / METRIC_SCALE_M^2
    # How: assignments come from the matching (no gradient through it); views without a row skip
    # Fast: views padded to one [K, ...] problem batch: one batched Cholesky for the whole step
    # Test: TU-PF-35
    raise NotImplementedError


def total_loss(outputs, batch, matches, stage, teacher=None, weights=None):
    """(loss, parts): sum of LOSS_WEIGHTS[t] * L_t over the terms of STAGES[stage]["losses"]."""
    w = LOSS_WEIGHTS | (weights or {})
    terms = STAGES[stage]["losses"] + (("kd",) if w["kd"] > 0 else ())
    parts = {}
    for term in terms:
        if w[term] == 0 or getattr(outputs, TERM_OUTPUT[term]) is None:
            continue  # Not computed at all
        if term == "seg":
            parts[term] = seg_loss(outputs.dense, batch.dense)
        elif term == "junction":
            parts[term] = junction_loss(outputs.peak, batch.peaks)
        elif term == "vector":
            parts[term] = vector_loss(outputs, batch, matches)
        elif term == "annotation":
            parts[term] = annotation_loss(outputs, batch, matches)
        elif term == "topology":
            parts[term] = topology_loss(outputs, batch, matches)
        elif term == "association":
            parts[term] = association_loss(outputs, batch, matches)
        elif term == "reproj":
            parts[term] = reproj_loss(outputs, batch)
        elif term == "nll":
            parts[term] = nll_loss(outputs, batch, matches)
        elif term == "metric":
            parts[term] = metric_loss(outputs, batch, matches)
        elif term == "kd":
            parts[term] = kd_loss(outputs, teacher, batch, matches)  # Raises in product mode

    # Parts stay detached device tensors: the engine syncs them every PRINT_STEPS only
    loss = sum(w[term] * value for term, value in parts.items())
    parts = {term: value.detach() for term, value in parts.items()}
    parts["total"] = loss.detach()
    return loss, parts
