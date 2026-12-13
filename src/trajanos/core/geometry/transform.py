"""Planar frame transforms as 3x3 float64 matrices with source frame, target frame and sigma."""

import numpy as np

from trajanos.core.errors import InvalidInput, NumericalFailure, Unsupported

FRAMES = ("sheet_px", "paper_mm", "model_m")  # Plus "crs:EPSG:<code>" for georeferenced frames
TRANSFORM_KINDS = ("translation", "similarity", "scale", "pixel_to_paper", "affine", "homography")
PLANAR_SOURCES = ("sheet_px",)  # Homographies only rectify photos and scans of a flat sheet
MIN_ABS_DET = 1e-12  # Transforms with a smaller linear determinant are refused as singular


def make_transform(kind, params, src, dst):
    """Transform dict {"kind", "matrix" [3, 3], "from", "to", "sigma"} from parameters."""
    # Frames
    for frame in (src, dst):
        if frame not in FRAMES and not str(frame).startswith("crs:"):
            raise InvalidInput(f"unknown frame {frame!r}, expected one of {FRAMES} or 'crs:...'")
    if kind == "homography" and src not in PLANAR_SOURCES:
        raise Unsupported(f"homography from {src!r}: only a photo or scan of a flat sheet")

    # Matrix
    m = np.eye(3)
    if kind == "translation":
        m[:2, 2] = params["t"]
    elif kind == "similarity":
        c, s = np.cos(params["angle"]), np.sin(params["angle"])
        m[:2, :2] = params["scale"] * np.array([[c, -s], [s, c]])
        m[:2, 2] = params["t"]
    elif kind == "scale":
        m[0, 0], m[1, 1] = params["sx"], params["sy"]
    elif kind == "pixel_to_paper":
        k = 25.4 / params["dpi"]  # mm per pixel
        m[0, 0], m[1, 1], m[1, 2] = k, -k, k * params["height_px"]  # sheet_px y down, paper_mm up
    elif kind == "affine":
        m[:2] = params["matrix"]
    elif kind == "homography":
        m = np.array(params["matrix"], dtype=np.float64)
        m = m / m[2, 2]
    else:
        raise InvalidInput(f"unknown transform kind {kind!r}, expected one of {TRANSFORM_KINDS}")
    require_regular(m)

    return {"kind": kind, "matrix": m, "from": src, "to": dst, "sigma": params.get("sigma")}


def require_regular(m):
    """Raise NumericalFailure if the 3x3 matrix is singular or not finite."""
    det = np.linalg.det(m)
    if not np.isfinite(det) or abs(det) < MIN_ABS_DET:
        raise NumericalFailure(f"singular transform: det {det:.3g}, minimum {MIN_ABS_DET:g}")


def apply_transform(t, xy):
    """Points [..., 2] mapped by a transform."""
    m = t["matrix"]
    h = xy @ m[:2, :2].T + m[:2, 2]  # [..., 2]
    if t["kind"] != "homography":
        return h
    w = xy @ m[2, :2] + m[2, 2]  # [...]
    return h / w[..., None]


def compose(a, b):
    """Transform that applies a, then b; requires a["to"] == b["from"]."""
    if a["to"] != b["from"]:
        raise InvalidInput(f"cannot compose {a['from']}->{a['to']} with {b['from']}->{b['to']}")
    m = b["matrix"] @ a["matrix"]

    # Kind: the more general of the two; scale and pixel_to_paper compose to affine
    kinds = [k if k in ("translation", "similarity", "homography") else "affine"
             for k in (a["kind"], b["kind"])]
    kind = max(kinds, key=TRANSFORM_KINDS.index)

    # Sigma of a carried through b (a homography has no single scale), then b's own
    sigma = None
    if a["sigma"] is not None and b["sigma"] is not None and b["kind"] != "homography":
        sigma = float(np.hypot(transform_scale(b) * a["sigma"], b["sigma"]))

    return {"kind": kind, "matrix": m / m[2, 2], "from": a["from"], "to": b["to"], "sigma": sigma}


def invert(t):
    """Inverse transform with swapped frames."""
    require_regular(t["matrix"])
    m = np.linalg.inv(t["matrix"])

    sigma = None
    if t["sigma"] is not None and t["kind"] != "homography":
        sigma = t["sigma"] / transform_scale(t)

    return {"kind": t["kind"], "matrix": m / m[2, 2], "from": t["to"], "to": t["from"],
            "sigma": sigma}


def transform_scale(t):
    """Mean linear scale factor sqrt(|det|) of the transform's linear part."""
    if t["kind"] == "homography":
        raise Unsupported("a homography has no single scale factor")
    return float(np.sqrt(abs(np.linalg.det(t["matrix"][:2, :2]))))
