"""Scaling, WLS, Huber and Student-t IRLS baselines sharing one solver (HUBER_C, STUDENT_NU)."""

HUBER_C = 1.345  # Huber threshold in whitened residuals (95 % efficiency under Gaussian noise)
STUDENT_NU = 4.0  # Degrees of freedom of the Student-t loss
IRLS_ITERS = 50  # Iteration cap
IRLS_TOL_M = 1e-9  # Stop when no station moves more than this
OUTLIER_Z = 3.0  # |whitened residual| above which a reading is reported as outlier
LOSSES = ("l2", "huber", "student_t")


def case_problem(case):
    """Problem of a case with fixed factors, identical for every Study B method."""
    # TODO BASE-02 (M1): Shared observations and top rows for the classical baselines
    # How: factors = engines.reconstruction.fixed_factors(graph, stations, targets)
    # How: scale_m = first entry of graph.sheet["scales"]; problem =
    # How: engines.reconstruction.build.build_problem(graph, stations, targets, factors, scale_m)
    # How: cached per (dataset, building, seed) in a module dict so all methods share it
    # Test: TU-BASE-05
    raise NotImplementedError


def top_rows(problem):
    """Rows of the classical reading: best non-null candidate and best alternative per reading."""
    # How: part of BASE-02; c = cand_logp[:, 1:].argmax(1) + 1; a = val_logp.argmax(1)
    # How: idx = cand_idx[t, c], coef = cand_coef[t, c], y = val[t, a], sigma = problem.sigma
    # How: readings without a finite non-null candidate get coef 0 (kept in place, R = m)
    # How: returned as [1, m, Q], [1, m] tensors for engines.reconstruction.linear
    # Fast: torch.gather, no Python loop over readings
    # Test: TU-BASE-05
    raise NotImplementedError


def scaling(case, settings):
    """Drawn positions times the sheet scale; no dimension is used (Study B floor)."""
    # TODO BASE-03 (M1): Scaling baseline
    # How: x = stations.pos_px * scale_m, shifted so each axis starts at 0 (gauge)
    # How: std None, assign / outlier None, notes ["no dimensions used"]
    # Test: TU-BASE-06
    raise NotImplementedError


def irls(problem, rows, losses):
    """Means [L, n], covariances [L, n, n] and outlier flags [L, m] for L losses at once."""
    # TODO BASE-04 (M1): One IRLS solver for WLS, Huber and Student-t
    # How: prior = engines.reconstruction.linear.prior_factors(mu0, cov0) once (the wide prior
    # How: fixes the gauge and keeps unidentified stations at their drawn positions)
    # How: the losses form the hypothesis dim: idx, coef, y broadcast to [L, m, Q]
    # How: loop: mean, cov, L = linear.posterior_from_rows(idx, coef, y, sigma / sqrt(w), prior)
    # How:   r = (y - h^T mean) / sigma; w = weights(loss, r) per row of the batch
    # How:   stop when max |mean - previous| < IRLS_TOL_M or after IRLS_ITERS
    # How: outlier = |r| > OUTLIER_Z; l2 needs one iteration (w = 1)
    # How: robust std from the final weighted covariance (no sandwich correction, documented)
    # Fast: one batched Cholesky per iteration for all losses; loop over iterations only
    # Test: TU-BASE-07, TU-BASE-08
    raise NotImplementedError


def weights(loss, r):
    """IRLS weights of whitened residuals r for one loss."""
    # How: part of BASE-04; l2: 1; huber: min(1, HUBER_C / |r|)
    # How: student_t: (STUDENT_NU + 1) / (STUDENT_NU + r^2)
    # Test: TU-BASE-07
    raise NotImplementedError


def wls(case, settings):
    """Weighted least squares on the top rows."""
    # How: part of BASE-04; problem = case_problem(case); irls(problem, top_rows(problem),
    # How: ("l2",)) -> methods.make_prediction(x, std, var_ref, assign = top candidate, outlier)
    # How: "from research.baselines import methods" as a module, attributes read at call time,
    # How: so the methods <-> adjustment imports form no cycle problem
    # Test: TU-BASE-07
    raise NotImplementedError


def huber(case, settings):
    """Huber IRLS on the top rows."""
    # How: part of BASE-04; as wls with ("huber",)
    raise NotImplementedError


def student_t(case, settings):
    """Student-t IRLS on the top rows."""
    # How: part of BASE-04; as wls with ("student_t",)
    raise NotImplementedError
