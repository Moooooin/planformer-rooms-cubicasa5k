"""Ragged polygon layout with holes, validity, areas, control areas, perimeters and centroids."""

from collections import namedtuple

import numpy as np
import shapely

# Polygons with holes as a ragged array (numpy)
# xy [V, 2] float64, or [..., V, 2] with leading sample dims sharing one topology
# offsets [P + 1] int: ring p is xy[..., offsets[p]:offsets[p + 1], :], open (first vertex not
#   repeated), at least 3 vertices
# parent [P] int: -1 for an outer ring, else the index of the outer ring this hole cuts
# After orient_rings: outer rings counter-clockwise, holes clockwise. An island inside a hole is
# a new outer ring. Polygon q is the q-th outer ring in ring order together with its holes
Polygons = namedtuple("Polygons", "xy offsets parent")

AREA_EPS_M2 = 1e-10  # Rings with |area| below this are reported as degenerate
VALIDITY_CODES = ("bad_offsets", "too_few_vertices", "non_finite", "duplicate_vertex",
                  "bad_parent", "degenerate", "self_intersection", "hole_outside",
                  "holes_overlap", "invalid_other")
# GEOS is_valid_reason text (before the location) -> validity code, anything else invalid_other
GEOS_CODES = {"Self-intersection": "self_intersection",
              "Ring Self-intersection": "self_intersection",
              "Hole lies outside shell": "hole_outside",
              "Interior is disconnected": "holes_overlap",
              "Holes are nested": "holes_overlap",
              "Too few distinct points in geometry component": "too_few_vertices"}


def ring_index(offsets):
    """Per vertex: ring index, next and previous vertex in the same ring, each [V]."""
    # Computed once per topology: callers keep the three arrays and pass them on
    n_vertices = offsets[-1]
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    nxt = np.arange(n_vertices) + 1
    nxt[offsets[1:] - 1] = offsets[:-1]
    prv = np.arange(n_vertices) - 1
    prv[offsets[:-1]] = offsets[1:] - 1
    return ring, nxt, prv


def ring_polygon_matrix(parent):
    """Matrix M [P, Q] with +1 for the outer ring of polygon q and -1 for each of its holes."""
    # Dense is fine (hundreds of rings): polygon areas = |ring areas| @ M, inside = parity @ M
    n_rings = len(parent)
    outer = parent < 0
    polygon = np.cumsum(outer) - 1  # [P] polygon of each outer ring
    owner = np.where(outer, np.arange(n_rings), parent)
    m = np.zeros((n_rings, outer.sum()))
    m[np.arange(n_rings), polygon[owner]] = np.where(outer, 1.0, -1.0)
    return m


def to_shapely(polygons):
    """Array [..., Q] of shapely Polygons, built without a Python loop."""
    xy, offsets, parent = polygons
    n_rings = len(parent)
    lead = xy.shape[:-2]

    # Ring order: each outer ring followed by its holes
    is_hole = parent >= 0
    order = np.lexsort((is_hole, np.where(is_hole, parent, np.arange(n_rings))))  # [P]
    starts, counts = offsets[:-1][order], np.diff(offsets)[order]

    # Closed rings by one gather (ring vertices + its first vertex)
    closed = np.append(0, np.cumsum(counts + 1))  # [P + 1] ring offsets into one sample
    ring = np.repeat(np.arange(n_rings), counts + 1)  # [V + P]
    idx = starts[ring] + (np.arange(closed[-1]) - closed[ring]) % counts[ring]
    coords = xy[..., idx, :].reshape(-1, 2)

    # Offsets of all samples: sample s starts s * (V + P) vertices and s * P rings later
    polygon_starts = np.append(np.flatnonzero(~is_hole[order]), n_rings)  # [Q + 1]
    s = np.arange(int(np.prod(lead)))[:, None]
    ring_offsets = np.append(0, (closed[1:] + s * closed[-1]).ravel())
    polygon_offsets = np.append(0, (polygon_starts[1:] + s * n_rings).ravel())

    geoms = shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords,
                                      (ring_offsets, polygon_offsets))
    return geoms.reshape(*lead, len(polygon_starts) - 1)


def from_shapely(geoms):
    """Polygons and owner [Q'] (index of the input geometry) from an array of shapely geometries."""
    # Polygonal parts: collection -> its parts -> polygons of each multi polygon, empties dropped
    parts, owner = shapely.get_parts(np.ravel(geoms), return_index=True)
    polygonal = np.isin(shapely.get_type_id(parts), (3, 6))
    parts, index = shapely.get_parts(parts[polygonal], return_index=True)
    owner = owner[polygonal][index]
    filled = ~shapely.is_empty(parts)
    parts, owner = parts[filled], owner[filled]
    if len(parts) == 0:
        return Polygons(np.zeros((0, 2)), np.zeros(1, int), np.zeros(0, int)), owner

    # One ragged array; each ring loses its closing vertex
    _, coords, (ring_offsets, polygon_offsets) = shapely.to_ragged_array(parts, include_z=False)
    xy = np.delete(coords, ring_offsets[1:] - 1, axis=0)
    offsets = ring_offsets - np.arange(len(ring_offsets))

    # First ring of each polygon is its outer ring, the others are its holes
    first = polygon_offsets[:-1]  # [Q']
    parent = np.repeat(first, np.diff(polygon_offsets))  # [P]
    parent[first] = -1
    return Polygons(xy, offsets, parent), owner


def as_problems(code, message, bad=None, batched=False):
    """Problem records: one per True in bad [S, P] (sample, ring), or one for the whole input."""
    if bad is None:
        return [{"code": code, "ring": None, "sample": None, "message": message}]
    return [{"code": code, "ring": int(r), "sample": int(s) if batched else None,
             "message": message} for s, r in np.argwhere(bad)]


def validate(polygons):
    """List of problems {"code", "ring", "sample", "message"}; empty if the polygons are valid."""
    xy = np.asarray(polygons.xy, dtype=np.float64)
    offsets, parent = np.asarray(polygons.offsets), np.asarray(polygons.parent)

    # Layout: xy [..., V, 2], integer offsets rising from 0 to V, one integer parent per ring
    if xy.ndim < 2 or xy.shape[-1] != 2:
        return as_problems("invalid_other", f"xy has shape {xy.shape}, expected [..., V, 2]")
    if (offsets.ndim != 1 or len(offsets) == 0 or offsets.dtype.kind not in "iu"
            or offsets[0] != 0 or offsets[-1] != xy.shape[-2] or np.any(np.diff(offsets) < 0)):
        return as_problems("bad_offsets", f"offsets must rise from 0 to V = {xy.shape[-2]}")
    n_rings = len(offsets) - 1
    if parent.shape != (n_rings,) or parent.dtype.kind not in "iu":
        return as_problems("bad_parent", f"parent must hold one integer per ring ({n_rings})")

    # Rings, shared by all samples: at least 3 vertices, parent -1 or an outer ring
    owner = np.clip(parent, 0, max(n_rings - 1, 0))
    bad_parent = (parent < -1) | (parent >= n_rings) | ((parent >= 0) & (parent[owner] >= 0))
    problems = as_problems("too_few_vertices", "fewer than 3 vertices", np.diff(offsets)[None] < 3)
    problems += as_problems("bad_parent", "parent is not -1 or an outer ring", bad_parent[None])
    if problems:
        return problems  # The checks below need a sound ring layout

    # Per sample and ring: finite coordinates, no vertex equal to its successor
    batched = xy.ndim > 2
    xy = xy.reshape(int(np.prod(xy.shape[:-2])), *xy.shape[-2:])  # [S, V, 2]
    _, nxt, _ = ring_index(offsets)
    starts = offsets[:-1]
    non_finite = np.logical_or.reduceat(~np.isfinite(xy).all(axis=-1), starts, axis=-1)  # [S, P]
    repeated = np.logical_or.reduceat((xy == xy[:, nxt]).all(axis=-1), starts, axis=-1)  # [S, P]
    problems += as_problems("non_finite", "non-finite coordinate", non_finite, batched)
    problems += as_problems("duplicate_vertex", "vertex equals its successor", repeated, batched)

    # Ring areas of the finite samples, every ring as its own polygon (nan rings cannot be built)
    finite = np.flatnonzero(~non_finite.any(axis=-1))  # [S']
    degenerate = np.zeros_like(non_finite)
    rings_alone = Polygons(xy[finite], offsets, np.full(n_rings, -1))
    degenerate[finite] = shapely.area(to_shapely(rings_alone)) <= AREA_EPS_M2
    problems += as_problems("degenerate", f"|area| <= {AREA_EPS_M2:g} m2", degenerate, batched)

    # GEOS validity of the polygons of the finite samples, reported at their outer ring
    reasons = shapely.is_valid_reason(to_shapely(Polygons(xy[finite], offsets, parent)))  # [S', Q]
    outer = np.flatnonzero(parent < 0)
    for s, q in np.argwhere(reasons != "Valid Geometry"):
        reason = reasons[s, q]
        problems.append({"code": GEOS_CODES.get(reason.split("[")[0], "invalid_other"),
                         "ring": int(outer[q]), "sample": int(finite[s]) if batched else None,
                         "message": reason})
    return problems


def orient_rings(polygons):
    """Same polygons with outer rings counter-clockwise and holes clockwise."""
    xy, offsets, parent = polygons
    ring, _, _ = ring_index(offsets)
    nominal = xy[(0,) * (xy.ndim - 2)]  # [V, 2] first sample decides for all (one topology)
    flip = shapely.is_ccw(shapely.linearrings(nominal, indices=ring)) == (parent >= 0)  # [P]

    # Flipped rings reversed in place: vertex v -> start + end - 1 - v
    v = np.arange(len(ring))
    idx = np.where(flip[ring], (offsets[:-1] + offsets[1:] - 1)[ring] - v, v)
    return Polygons(xy[..., idx, :], offsets, parent)


def areas(xy, offsets):
    """Signed ring areas [..., P] by the shoelace formula; positive counter-clockwise."""
    # TODO GEOM-06 (M1): Batched shoelace
    # How: d = xy - xy[..., offsets[ring], :] (each ring relative to its first vertex: less
    # How: cancellation for coordinates far from the origin)
    # How: t = d[..., 0] * d[..., nxt, 1] - d[..., nxt, 0] * d[..., 1]          # [..., V]
    # How: 0.5 * np.add.reduceat(t, offsets[:-1], axis=-1)
    # Fast: one gather, two products, one reduceat; all calcs x 2,000 samples within the kernel
    # Fast: budget of performance.md
    # Test: TU-GEOM-06, TP-GEOM-02, TD-GEOM-02, TM-GEOM-01
    raise NotImplementedError


def polygon_areas(xy, offsets, parent):
    """Areas of the polygons [..., Q]: outer ring minus its holes."""
    # How: np.abs(areas(xy, offsets)) @ ring_polygon_matrix(parent)
    # Fast: the matrix is built once per topology by the caller and can be passed through
    raise NotImplementedError


def control_areas(xy, offsets, parent=None):
    """Polygon areas [..., Q] by an independent triangulation, the check of polygon_areas."""
    # TODO GEOM-07 (M1): Control path by ear-clipping triangulation
    # How: triangulate the first sample once per polygon with mapbox_earcut.triangulate_float64
    # How: (outer ring + its holes, ring end indices) -> triangles T [Nt, 3] as global vertex ids
    # How: s0 = sign of each triangle's area in the first sample (earcut fixes no orientation)
    # How: per sample a = 0.5 * s0 * cross(b - a, c - a) for all triangles, one gather [..., Nt]
    # How: summed per polygon with np.add.reduceat (triangles sorted by polygon); parent None
    # How: means every ring is its own polygon, so Q = P as in the contract
    # How: samples with any a < 0 (a triangle flipped) are retriangulated alone (rare, counted
    # How: with telemetry.log)
    # Fast: triangulation cached in a module dict keyed by hash_bytes of offsets, parent and the
    # Fast: first sample's xy; the hot path is a gather, a cross product and a reduceat
    # Test: TU-GEOM-07, TD-GEOM-01
    raise NotImplementedError


def perimeters(xy, offsets):
    """Ring perimeters [..., P]."""
    # TODO GEOM-08 (M1): Perimeters and centroids
    # How: np.add.reduceat(np.linalg.norm(xy[..., nxt, :] - xy, axis=-1), offsets[:-1], axis=-1)
    # Fast: one gather, one norm, one reduceat
    # Test: TU-GEOM-08, TM-GEOM-01
    raise NotImplementedError


def centroids(xy, offsets, parent):
    """Area centroids of the polygons [..., Q, 2], holes subtracted."""
    # How: per ring relative to its first vertex o: t as in areas, cx = sum((x + x_n) t) / 6,
    # How: cy alike -> first moments m [..., P, 2] = cx, cy (signed); add back o * area
    # How: polygon moments = (m with ring signs fixed) @ M, divided by polygon_areas
    # Fast: same gathers as areas; no loop over polygons
    # Test: TU-GEOM-08, TM-GEOM-02
    raise NotImplementedError
