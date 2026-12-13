"""CandidateGraph layout, its NODE_TYPES, EDGE_TYPES and FIELDS tables, and npz storage."""

from collections import namedtuple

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
    # TODO PI-01 (M0): Construction, boundary check and edge access of candidate graphs
    # How: for each name in FIELDS: np.asarray(arrays.get(name, empty), dtype=FIELDS[name][0])
    # How: empty = np.zeros((0, *shape)) with None in shape -> 0; room_offsets empty = [0]
    # How: ocr_text defaults to [], evidence to {t: [] for t in NODE_TYPES}
    # How: sheet = {k: sheet.get(k) for k in SHEET_KEYS} (drops payload keys such as "image")
    # How: sort edges once: order = np.lexsort((edge_src, edge_type)), applied to all four arrays
    # Fast: no copies when dtypes already match (np.asarray), one lexsort for the edges
    # Test: TU-PI-01
    raise NotImplementedError


def validate_graph(graph):
    """Raise InvalidInput if a graph from a file, a model or research code is inconsistent."""
    # How: every FIELDS array has its dtype and trailing shape; counts agree per NODE_TYPES entry
    # How: room_offsets starts at 0, is non-decreasing and ends at len(room_xy)
    # How: edge_type in [0, len(EDGE_TYPES)); edge_src / edge_dst < count of their node type
    # How: dim_text in [-1, Nt); len(ocr_text) == Nt; scores finite and in [0, 1]
    # How: logsumexp of ocr_value_logp per text is 0 where any alternative is finite
    # How: sheet["frame"] is one of the frames of contracts section 1
    # Fast: vectorised comparisons, once per graph at the boundary
    # Test: TU-PI-02
    raise NotImplementedError


def edges_of(graph, name):
    """Source indices, target indices and scores of one edge type, as views."""
    # How: t = index of name in EDGE_TYPES; lo, hi = np.searchsorted(graph.edge_type, [t, t + 1])
    # How: return graph.edge_src[lo:hi], graph.edge_dst[lo:hi], graph.edge_score[lo:hi]
    # Fast: two binary searches, no copies, because make_graph sorted the edges by type
    # Test: TU-PI-04
    raise NotImplementedError


def save_graph(graph, file):
    """Write a graph as one .npz to a Path or a binary buffer (storage callers pass BytesIO)."""
    # TODO PI-02 (M0): Array storage of candidate graphs
    # How: np.savez(file, **{name: getattr(graph, name) for name in FIELDS}, meta=meta)
    # How: meta = np.array(orjson.dumps({"sheet", "ocr_text", "evidence", "source"})) as bytes
    # How: uncompressed: graphs are kilobytes and training reads them many times
    # Fast: one file per sheet, no pickling (object arrays never written)
    # Test: TU-PI-03
    raise NotImplementedError


def load_graph(file):
    """Graph from a .npz written by save_graph, checked by validate_graph."""
    # How: with np.load(file, allow_pickle=False) as data: arrays by FIELDS, meta via orjson.loads
    # How: CandidateGraph(**arrays, **meta) -> validate_graph -> return
    # Fast: allow_pickle=False always: a stored file is outside input and must not run code
    # Test: TU-PI-03
    raise NotImplementedError
