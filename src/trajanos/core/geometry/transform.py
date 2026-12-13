"""Planar frame transforms as 3x3 float64 matrices with source frame, target frame and sigma."""

FRAMES = ("sheet_px", "paper_mm", "model_m")  # Plus "crs:EPSG:<code>" for georeferenced frames
TRANSFORM_KINDS = ("translation", "similarity", "scale", "pixel_to_paper", "affine", "homography")
PLANAR_SOURCES = ("sheet_px",)  # Homographies only rectify photos and scans of a flat sheet
MIN_ABS_DET = 1e-12  # Transforms with a smaller linear determinant are refused as singular


def make_transform(kind, params, src, dst):
    """Transform dict {"kind", "matrix" [3, 3], "from", "to", "sigma"} from parameters."""
    # TODO GEOM-01 (M0): Transform records
    # How: translation {"t": [tx, ty]}; similarity {"scale", "angle" rad, "t"}: s R(angle) + t
    # How: scale {"sx", "sy"}; affine {"matrix": 2x3}; homography {"matrix": 3x3}, normalised so
    # How: m[2, 2] = 1
    # How: pixel_to_paper {"dpi", "height_px"}: x_mm = 25.4 / dpi * x, y_mm = 25.4 / dpi *
    # How: (height_px - y) (sheet_px is y down, paper_mm y up)
    # How: frames must be in FRAMES or start with "crs:"; homography with src not in
    # How: PLANAR_SOURCES raises Unsupported; |det| < MIN_ABS_DET raises NumericalFailure
    # How: sigma = params.get("sigma"): isotropic std of the registration in dst units, or None
    # Test: TU-GEOM-01
    raise NotImplementedError


def apply_transform(t, xy):
    """Points [..., 2] mapped by a transform."""
    # TODO GEOM-02 (M0): Apply, compose, invert
    # How: affine kinds: xy @ m[:2, :2].T + m[:2, 2]
    # How: homography: h = xy @ m[:2, :2].T + m[:2, 2]; w = xy @ m[2, :2] + m[2, 2]
    # How: result h / w[..., None]
    # Fast: one matmul over all points and leading dims; the affine path skips the divide
    # Test: TU-GEOM-02, TP-GEOM-01
    raise NotImplementedError


def compose(a, b):
    """Transform that applies a, then b; requires a["to"] == b["from"]."""
    # How: matrix = b.m @ a.m, normalised by m[2, 2]; kind = the more general of the two
    # How: in TRANSFORM_KINDS order; mismatched frames raise InvalidInput
    # How: sigma = sqrt((s_b * sigma_a)^2 + sigma_b^2) with s_b = transform_scale(b); None if
    # How: either sigma is None or b is a homography (no single scale)
    raise NotImplementedError


def invert(t):
    """Inverse transform with swapped frames."""
    # How: np.linalg.inv of the 3x3 matrix (closed form is not worth it), normalised by m[2, 2]
    # How: sigma / transform_scale(t) (None for a homography); |det| < MIN_ABS_DET raises
    # How: NumericalFailure
    raise NotImplementedError


def transform_scale(t):
    """Mean linear scale factor sqrt(|det|) of the transform's linear part."""
    # How: np.sqrt(abs(np.linalg.det(m[:2, :2]))); a homography has no single scale and raises
    # How: Unsupported
    raise NotImplementedError
