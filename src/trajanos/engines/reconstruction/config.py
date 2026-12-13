"""Settings shared by the reconstruction engine."""

from trajanos.models.perception_interface.relations import C_MAX  # noqa: F401 (re-exported)

# Problem size
A_MAX = 4  # Value alternatives per observation (parsed OCR top-K)
Q_MAX = 4  # Non-zeros per candidate row (2 for a distance between two stations)

# Priors
PRIOR_SIGMA_M = 0.25  # Std of a station around its drawn position after scaling
SCALE_REL_SIGMA = 0.02  # Relative std of the sheet scale, shared by all stations of a sheet
OFFSET_SIGMA_M = 100.0  # Std of the free translation per axis (gauge, never a result)
SIGMA_MIN_M = 0.002  # Floor of the inlier std
RANGE_M = 50.0  # Support [0, RANGE_M] of the uniform density of outlier and null readings

# Search
SEARCH = "beam"  # "beam" or "enumerate"
BEAM_WIDTH = 32  # Note: Study B sweeps 16 / 32 / 64
ENUM_LIMIT = 200_000  # Largest hypothesis count the exhaustive oracle accepts
RESCORE_TOL = 1e-8  # Largest accepted |incremental - full| log evidence

# Diagnostics
RESIDUAL_WARN = 3.0  # Whitened residual above which an inlier is reported
AMBIGUITY_RATIO = 0.2  # Second-best weight / best weight above which the result is ambiguous
