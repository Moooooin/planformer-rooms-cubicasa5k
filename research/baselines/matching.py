"""Classical text-geometry matching baseline, labelled Liang-oriented (MATCH_ROUNDS, TAU)."""

# Note: oriented on Liang, Fukuda, Yabuki (2026), optimisation-based text-geometry matching
# (plan section 21, source 4). Not an exact reproduction until the original's details are checked;
# every prediction carries the note LABEL and the paper says so.
LABEL = "liang_oriented"
MATCH_ROUNDS = 3  # Alternations of matching and geometry
TAU = 3.0  # Cost of leaving a reading unmatched, in the units of the cost matrix
GAP_SIGMA_PX = 8.0  # Scale of the extension-line gap term
VALUE_REL_TOL = 0.02  # Scale of the value term relative to the read value


def cost_matrix(problem, targets, lengths):
    """Cost [m, P + m] of matching each reading to each station pair or to nothing."""
    # TODO BASE-08 (M2): Liang-oriented matching baseline
    # How: unique station pairs P from cand_idx[:, 1:] (torch.unique on the pair index i * n + j)
    # How: geometric term = 0.5 * (gap_i^2 + gap_j^2) / GAP_SIGMA_PX^2 from targets.feat
    # How: value term = min over alternatives of ((val - lengths[pair]) / (VALUE_REL_TOL val))^2
    # How: (lengths = drawn length x scale in round 1, solved geometry afterwards)
    # How: entries scattered into [m, P]; non-candidates = inf; m dummy columns: TAU on the
    # How: diagonal, inf elsewhere
    # Fast: scatter into a dense matrix, m and P are at most a few hundred
    # Test: TU-BASE-09
    raise NotImplementedError


def liang_oriented(case, settings):
    """Prediction of the matching baseline: one-to-one assignment, then least squares geometry."""
    # How: part of BASE-08; problem = adjustment.case_problem(case)
    # How: rounds: rows, cols = scipy.optimize.linear_sum_assignment(cost_matrix(...)) (one
    # How: reading per span and vice versa); matched rows -> adjustment.irls(..., ("l2",));
    # How: lengths from the solution; stop early when the assignment does not change
    # How: unmatched readings: assign 0, outlier True; notes [LABEL]
    # Fast: at most MATCH_ROUNDS Hungarian solves and batched solves
    # Test: TU-BASE-09
    raise NotImplementedError
