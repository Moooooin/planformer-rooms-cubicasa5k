"""Settings shared by the decision engine: Monte Carlo budgets, ranking sizes, losses and costs."""

# Monte Carlo (ADR-013)
S_POOL = 2000  # Posterior samples in the shared pool, drawn once per snapshot
S_OUTCOME = 200  # Simulated outcomes per action; the same draws serve every action
S_COND = 500  # Pool rows pushed through margins_fn per outcome in the conditional fallback
ESS_MIN_FRAC = 0.05  # ESS below ESS_MIN_FRAC * S_POOL sends an outcome to the fallback
ACTION_CHUNK = 16  # Actions per weight block [ACTION_CHUNK, S_OUTCOME, S_POOL], 51 MB float64
COND_MAX_ROWS = 200_000  # Largest batch of conditional samples per margins_fn call
Z_MC = 2.0  # An EVSI policy acts only if net > Z_MC * mc_error
QUANTILE_GRID = 256  # Equal-probability nodes of the 1-D outcome integral of the closed form
FD_STEP_M = 1e-4  # Central-difference step of the margin gradients
LINEAR_TOL = 0.05  # Largest residual std / margin std for which a margin counts as linear
SEED = 0  # Default seed of the outcome draws (Note: Study D varies it)

# Ranking
TOP_K = 10  # Continuous candidates passed from the variance screen to full EVSI
TOP_K_DISCRETE = 5  # Passed by hypothesis value, so discrete ambiguities are never screened out
JOINT_MAX = 6  # Largest joint-loss group solved by enumeration (3^6 = 729 decision vectors)

# Losses in engineer-minute equivalents, counted once at the final decision
# Note: placeholders, frozen in the Study D pre-registration (OD-06)
LOSS = {  # Rule class -> (C_FA accepted but violated, C_FR rejected but satisfied, C_manual)
    "critical": (2400.0, 60.0, 30.0),
    "standard": (600.0, 60.0, 30.0),
}

# Action costs: minutes of whom, weighted into the loss unit (Note: costs.py replaces them, M5)
WHO_WEIGHT = {"system": 1.0, "engineer": 1.0, "site": 1.5, "expert": 2.0, "surveyor": 2.5}
DEFAULT_COSTS = {  # Kind -> (minutes, who)
    "confirm_dimension": (2.0, "engineer"),
    "measure_span": (30.0, "site"),
    "rerun_ocr": (0.1, "system"),
    "find_document": (15.0, "engineer"),
    "add_section": (20.0, "engineer"),
    "survey": (480.0, "surveyor"),
    "expert_review": (30.0, "expert"),
}
DEFAULT_NOISE = {  # Kind -> sigma in metres, p_correct, or (tpr, fpr), per its observation model
    "confirm_dimension": 0.002,  # Stated tolerance 0.005 m / 3, as in reconstruction/update.py
    "measure_span": 0.003,  # Hand-held laser distance meter
    "rerun_ocr": 0.9,  # Probability an independent engine reads the written value correctly
    "find_document": 0.005,
    "add_section": 0.01,
    "survey": 0.002,
    "expert_review": (0.95, 0.05),  # Manual review is a noisy observation, never infallible
}
P_FIND = 0.3  # Prior probability that a searched document exists and holds the span

# Budget per acquisition run (Note: Study D uses the same budget for every policy)
BUDGET = {"minutes": 120.0, "steps": 30}
