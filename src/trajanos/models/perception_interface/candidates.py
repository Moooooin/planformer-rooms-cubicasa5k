"""CandidateGraph layout, its NODE_TYPES, EDGE_TYPES and FIELDS tables, and npz storage."""

from collections import namedtuple

import numpy as np
import orjson

from trajanos.core.errors import InvalidInput
from trajanos.core.geometry.transform import FRAMES

LOGP_TOL = 1e-6  # Allowed |logsumexp| of the OCR value priors of one text

# Keys of graph.sheet. Inputs to perceive() carry extra payload keys (see perceive.py), never here
# document: doc id, sheet: page number, frame: "sheet_px" | "paper_mm" | "model_m"
# size: (width, height) in frame units, dpi: raster resolution or None
# scales: list of (metres per frame unit, log prior), best first, plan_type: "floor_plan" | ...
# plot_scale: drawing scale denominator (100 for 1:100) or None if unknown
SHEET_KEYS = ("document", "sheet", "frame", "size", "dpi", "scales", "plan_type", "plot_scale")

# Node type -> array fields of that node type; the first field defines the node count
NODE_TYPES = {
    "wall": ("wall_seg", "wall_score"),
    "junction": ("junction_xy", "junction_score"),
    "room": ("room_score",),  # Geometry in room_xy / room_offsets (ragged)
    "opening": ("opening_seg", "opening_type", "opening_score"),
    "dimension": ("dim_seg", "dim_ext", "dim_text", "dim_score"),
    "text": ("text_box", "text_score", "ocr_logp", "ocr_value_m", "ocr_value_logp"),
}

# Typed relations, index into this tuple = edge_type: (name, source node type, target node type)
# edge_src indexes the source type's arrays, edge_dst the target type's arrays
EDGE_TYPES = (
    ("connects", "junction", "wall"),  # Junction lies on an end of the wall face
    ("bounds", "wall", "room"),  # Wall face is part of the room boundary
    ("hosts", "wall", "opening"),  # Opening sits in the wall
    ("touches", "dimension", "wall"),  # An extension line ends near the wall face
    ("touches_opening", "dimension", "opening"),  # An extension line ends near an opening jamb
    ("labels", "text", "dimension"),  # Text is a candidate value of the dimension line
    ("parallel", "wall", "wall"),  # Faces of one wall (thickness pair)
    ("orthogonal", "wall", "wall"),  # Faces meeting at a corner
    ("chain", "dimension", "dimension"),  # Consecutive dimensions of one chain (shared ext line)
    ("contradicts", "dimension", "dimension"),  # Overlapping spans whose readings disagree
)
EDGE_NAMES = tuple(name for name, _, _ in EDGE_TYPES)

# Array field -> (numpy dtype, trailing shape); leading dim = node count of its type
# Ragged: room_xy [V, 2] float64 with room_offsets [Nr + 1] int64
# Not arrays: sheet (dict), ocr_text (Nt lists of K strings), evidence (dict), source (str)
FIELDS = {
    "wall_seg": ("float64", (4,)),
    "wall_score": ("float32", ()),
    "junction_xy": ("float64", (2,)),
    "junction_score": ("float32", ()),
    "room_xy": ("float64", (2,)),
    "room_offsets": ("int64", ()),
    "room_score": ("float32", ()),
    "opening_seg": ("float64", (4,)),
    "opening_type": ("int8", ()),
    "opening_score": ("float32", ()),
    "dim_seg": ("float64", (4,)),
    "dim_ext": ("float64", (2, 4)),
    "dim_text": ("int64", ()),  # -1 = no text found for this dimension line
    "dim_score": ("float32", ()),
    "text_box": ("float64", (5,)),
    "text_score": ("float32", ()),
    "ocr_logp": ("float32", (None,)),  # [Nt, K]
    "ocr_value_m": ("float64", (None,)),  # [Nt, A], nan padding
    "ocr_value_logp": ("float64", (None,)),  # [Nt, A], -inf padding
    "edge_type": ("int16", ()),
    "edge_src": ("int64", ()),
    "edge_dst": ("int64", ()),
    "edge_score": ("float32", ()),
}
META_FIELDS = ("sheet", "ocr_text", "evidence", "source")  # Stored as one JSON blob

# Candidates of one sheet (numpy, coordinates in the sheet frame)
# sheet: dict with SHEET_KEYS
# wall_seg [Nw, 4] x0 y0 x1 y1 of wall-face lines, wall_score [Nw]
# junction_xy [Nj, 2], junction_score [Nj]
# room_xy [V, 2], room_offsets [Nr + 1], room_score [Nr]: ragged polygons
# opening_seg [No, 4], opening_type [No] 0 door 1 window, opening_score [No]
# dim_seg [Nd, 4], dim_ext [Nd, 2, 4] the two extension lines, dim_text [Nd] text index, dim_score
# text_box [Nt, 5] cx cy w h angle, text_score [Nt]
# ocr_text: Nt lists of top-K strings, ocr_logp [Nt, K]
# ocr_value_m [Nt, A] parsed alternatives in metres (nan padding), ocr_value_logp [Nt, A]
# edge_type, edge_src, edge_dst, edge_score [E]: sorted by (edge_type, edge_src)
# evidence: dict node type -> list of evidence ids (filled by modules/capture, else empty)
# source: "oracle" | "vectors" | "classical" | "planformer", plus "@<version>"
CandidateGraph = namedtuple(
    "CandidateGraph",
    "sheet wall_seg wall_score junction_xy junction_score room_xy room_offsets room_score "
    "opening_seg opening_type opening_score dim_seg dim_ext dim_text dim_score "
    "text_box text_score ocr_text ocr_logp ocr_value_m ocr_value_logp "
    "edge_type edge_src edge_dst edge_score evidence source",
)


def make_graph(sheet, source, **arrays):
    """CandidateGraph with every field not given filled by an empty array of the right layout."""
    # Arrays (np.asarray: no copy when the dtype already matches)
    fields = {}
    for name, (dtype, shape) in FIELDS.items():
        empty = np.zeros((0, *(0 if n is None else n for n in shape)))
        fields[name] = np.asarray(arrays.get(name, empty), dtype=dtype)
    if "room_offsets" not in arrays:
        fields["room_offsets"] = np.zeros(1, dtype=np.int64)

    # Edges sorted once by (edge_type, edge_src), so edges_of needs two binary searches only
    order = np.lexsort((fields["edge_src"], fields["edge_type"]))
    for name in ("edge_type", "edge_src", "edge_dst", "edge_score"):
        fields[name] = fields[name][order]

    return CandidateGraph(
        sheet={k: sheet.get(k) for k in SHEET_KEYS},  # Drops payload keys such as "image"
        ocr_text=arrays.get("ocr_text", []),
        evidence=arrays.get("evidence", {t: [] for t in NODE_TYPES}),
        source=source,
        **fields,
    )


def validate_graph(graph):
    """Raise InvalidInput if a graph from a file, a model or research code is inconsistent."""
    # Dtypes and trailing shapes (None = any size)
    for name, (dtype, shape) in FIELDS.items():
        value = getattr(graph, name)
        if not isinstance(value, np.ndarray):
            raise InvalidInput(f"{name} must be a numpy array, got {type(value).__name__}")
        trailing = value.shape[1:]
        fits = value.ndim == len(shape) + 1
        fits = fits and all(n is None or n == m for n, m in zip(shape, trailing, strict=True))
        if value.dtype != dtype or not fits:
            raise InvalidInput(f"{name} must be {dtype} with trailing shape {shape}, "
                               f"got {value.dtype} {value.shape}")

    # Counts: every field of a node type has the count of its first field
    counts = {t: len(getattr(graph, names[0])) for t, names in NODE_TYPES.items()}
    groups = {**NODE_TYPES, "edge": ("edge_type", "edge_src", "edge_dst", "edge_score")}
    for group, names in groups.items():
        lengths = [len(getattr(graph, name)) for name in names]
        if len(set(lengths)) > 1:
            raise InvalidInput(f"{group} fields {names} disagree on the count: {lengths}")
    if not isinstance(graph.ocr_text, (list, tuple)) or len(graph.ocr_text) != counts["text"]:
        raise InvalidInput(f"ocr_text must hold one list of strings per text ({counts['text']})")
    if graph.ocr_value_m.shape != graph.ocr_value_logp.shape:
        raise InvalidInput("ocr_value_m and ocr_value_logp must have the same shape [Nt, A]")

    # Ragged rooms
    offsets = graph.room_offsets  # [Nr + 1]
    if (
        len(offsets) != counts["room"] + 1
        or offsets[0] != 0
        or offsets[-1] != len(graph.room_xy)
        or np.any(np.diff(offsets) < 0)
    ):
        raise InvalidInput("room_offsets must run non-decreasing from 0 to len(room_xy), Nr + 1")

    # Edges: known type, both ends inside their node types, sorted by (edge_type, edge_src)
    edge_type, edge_src, edge_dst = graph.edge_type, graph.edge_src, graph.edge_dst
    if np.any((edge_type < 0) | (edge_type >= len(EDGE_TYPES))):
        raise InvalidInput(f"edge_type must lie in [0, {len(EDGE_TYPES)})")
    src_count = np.array([counts[src] for _, src, _ in EDGE_TYPES])  # [len(EDGE_TYPES)]
    dst_count = np.array([counts[dst] for _, _, dst in EDGE_TYPES])
    outside = (edge_src < 0) | (edge_src >= src_count[edge_type])
    outside |= (edge_dst < 0) | (edge_dst >= dst_count[edge_type])
    if np.any(outside):
        i = np.flatnonzero(outside)[0]
        raise InvalidInput(f"{outside.sum()} edges point outside their node types, first: edge "
                           f"{i} ({EDGE_NAMES[edge_type[i]]} {edge_src[i]} -> {edge_dst[i]})")
    same_type = np.diff(edge_type) == 0
    if np.any(np.diff(edge_type) < 0) or np.any(same_type & (np.diff(edge_src) < 0)):
        raise InvalidInput("edges must be sorted by (edge_type, edge_src), as make_graph does")

    # Text references and scores
    if np.any((graph.dim_text < -1) | (graph.dim_text >= counts["text"])):
        raise InvalidInput(f"dim_text must lie in [-1, {counts['text']})")
    for name in [n for n in FIELDS if n.endswith("_score")]:
        score = getattr(graph, name)
        if not np.all((score >= 0) & (score <= 1)):
            raise InvalidInput(f"{name} must be finite and in [0, 1]")

    # OCR value priors: finite or -inf padding, normalised per text with any finite alternative
    logp = graph.ocr_value_logp  # [Nt, A]
    if not np.all(np.isfinite(logp) | (logp == -np.inf)):
        raise InvalidInput("ocr_value_logp must be finite or -inf (padding)")
    read = np.isfinite(logp).any(axis=1)  # [Nt]
    lse = np.logaddexp.reduce(logp[read], axis=1)  # [R]
    if np.any(np.abs(lse) > LOGP_TOL):
        i = np.flatnonzero(read)[np.argmax(np.abs(lse))]
        raise InvalidInput(f"ocr_value_logp of text {i} is not normalised (logsumexp "
                           f"{np.max(np.abs(lse)):.3g} != 0)")

    # Sheet frame
    frame = graph.sheet.get("frame") if isinstance(graph.sheet, dict) else None
    if frame not in FRAMES:
        raise InvalidInput(f"sheet frame must be one of {FRAMES}, got {frame!r}")


def edges_of(graph, name):
    """Source indices, target indices and scores of one edge type, as views."""
    t = EDGE_NAMES.index(name)
    lo, hi = np.searchsorted(graph.edge_type, [t, t + 1])
    return graph.edge_src[lo:hi], graph.edge_dst[lo:hi], graph.edge_score[lo:hi]


def save_graph(graph, file):
    """Write a graph as one .npz to a Path or a binary buffer (storage callers pass BytesIO)."""
    # Uncompressed: graphs are kilobytes and training reads them many times
    meta = {name: getattr(graph, name) for name in META_FIELDS}
    blob = np.array(orjson.dumps(meta, option=orjson.OPT_SERIALIZE_NUMPY))  # 0-d bytes array
    arrays = {name: getattr(graph, name) for name in FIELDS}
    np.savez(file, allow_pickle=False, meta=blob, **arrays)


def load_graph(file):
    """Graph from a .npz written by save_graph, checked by validate_graph."""
    # allow_pickle=False always: a stored file is outside input and must not run code
    try:
        with np.load(file, allow_pickle=False) as data:
            missing = sorted({*FIELDS, "meta"} - set(data.files))
            if missing:
                raise InvalidInput(f"candidate graph file lacks {missing}")
            arrays = {name: data[name] for name in FIELDS}
            meta = orjson.loads(data["meta"].tobytes())
    except ValueError as error:
        raise InvalidInput(f"not a candidate graph file: {error}") from error
    if not isinstance(meta, dict) or sorted(meta) != sorted(META_FIELDS):
        raise InvalidInput(f"candidate graph meta must have exactly the keys {META_FIELDS}")

    graph = CandidateGraph(**arrays, **meta)
    validate_graph(graph)
    return graph
