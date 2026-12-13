"""Information actions: info_action records, ACTION_KINDS, candidate generation, array packing."""

from collections import namedtuple

from trajanos.engines.decision.config import DEFAULT_COSTS, DEFAULT_NOISE, P_FIND

# Observation models: how an outcome y depends on one pool sample (x_s, k_s)
# linear:      y = h^T x + e, e ~ N(0, r), h a fixed sparse row (idx, coef)
# reading:     outcome (c, a, y) of existing observation i: its candidate c and alternative a under
#              hypothesis k, y = h_c^T x + e; one confirmation resolves assignment, written value
#              and length at once (c = 0: "this dimension measures nothing", no y)
# categorical: re-read alternative of observation i: correct with p_correct, else uniform over
#              the other finite alternatives
# indicator:   verdict on rule j: P(y = 1) = tpr if g_j > 0 else fpr
# perfect:     reveals every margin (survey); its EVSI is the EVPI, which equals R(b)
OBS_MODELS = ("linear", "reading", "categorical", "indicator", "perfect")

# One action kind
# model: entry of OBS_MODELS; noise: sigma in metres, p_correct, or (tpr, fpr) per model
# minutes, who: default cost (who keys config.WHO_WEIGHT); discrete: informs the hypothesis, so
# the hierarchical policy keeps it by hypothesis value instead of variance reduction
ActionKind = namedtuple("ActionKind", "model noise minutes who discrete")

ACTION_KINDS = {
    kind: ActionKind(model, DEFAULT_NOISE[kind], *DEFAULT_COSTS[kind], discrete)
    for kind, model, discrete in (
        ("confirm_dimension", "reading", True),
        ("measure_span", "linear", False),
        ("rerun_ocr", "categorical", True),
        ("find_document", "linear", False),
        ("add_section", "linear", False),
        ("survey", "perfect", False),
        ("expert_review", "indicator", True),
    )
}

# Keys of the context dict given to candidate_actions
# rules: rule ids in pool column order; used_keys: set of independence keys already observed
# (evidence["independence_key"] of the snapshot plus executed actions); confirmed_obs: observation
# indices already confirmed; documents: searchable document queries [(query, var_i, var_j)];
# ocr_engines: engine names available, the first is the one that produced the readings;
# relevant_vars: [n] bool, variables some open rule depends on; roles: who is available
CONTEXT_KEYS = (
    "rules", "used_keys", "confirmed_obs", "documents", "ocr_engines", "relevant_vars", "roles",
)

# Actions packed into arrays once per (pool, action list), torch unless noted
# ids: list of action ids; model [A] int8 index into OBS_MODELS
# idx [A, K, Q] int64, coef [A, K, Q]: row of each action under each hypothesis (fixed rows are
#   broadcast over K; reading rows gathered from the hypothesis' assignment; zeros = no row)
# noise_var [A] (inf = uninformative); obs [A], rule [A] int64 (-1 = none)
# p_success [A], p_correct [A], tpr [A], fpr [A]; cost [A] in loss units (minutes x WHO_WEIGHT)
ActionArrays = namedtuple(
    "ActionArrays", "ids model idx coef noise_var obs rule p_success p_correct tpr fpr cost"
)


def make_action(kind, independence_key, row=None, obs=None, rule=None, noise=None, cost=None,
                p_success=1.0):
    """info_action dict with the kind's defaults filled in (contracts section 2, plus additions)."""
    # TODO DEC-01 (M0): info_action and evsi_estimate makers and the ACTION_KINDS table
    # How: spec = ACTION_KINDS[kind] (unknown kind -> core.errors.InvalidInput)
    # How: returns {"id": "act:" + core.hashing.content_hash([kind, independence_key, row,
    # How: obs, rule])[7:23] (content id: the same action gets the same id in every run),
    # How: "kind", "model": spec.model, "row": {"idx": [...], "coef": [...]} or None,
    # How: "obs": obs, "rule": rule, "noise_sigma": float sigma (linear / reading) or None,
    # How: "confusion": {"p_correct": p} | {"tpr": t, "fpr": f} | None,
    # How: "cost": cost or {"minutes": spec.minutes, "who": spec.who},
    # How: "independence_key": independence_key, "discrete": spec.discrete,
    # How: "p_success": P_FIND for find_document unless given, else p_success}
    # How: validate_action(result) before returning
    # Test: TU-DEC-01
    raise NotImplementedError


def validate_action(action):
    """Raise InvalidInput if an action from an agent, the API or research code is inconsistent."""
    # How: model "linear" needs a row with 1..Q_MAX non-zeros and finite coefficients; "reading"
    # How: and "categorical" need obs >= 0; "indicator" needs a rule; noise_sigma > 0
    # How: 0 < p_success <= 1; cost minutes >= 0; who in config.WHO_WEIGHT; key non-empty
    # Fast: plain dict checks, once per action at the boundary
    # Test: TU-DEC-01
    raise NotImplementedError


def action_cost(action):
    """Cost C(a) in loss units: minutes times WHO_WEIGHT of who does it."""
    # How: action["cost"]["minutes"] * config.WHO_WEIGHT[action["cost"]["who"]]
    # Test: TU-DEC-01
    raise NotImplementedError


def candidate_actions(problem, posterior, context):
    """Admissible info actions for this belief; repeated reads of one source are not offered."""
    # TODO DEC-04 (M3): Candidate generation with independence keys
    # How: confirm_dimension per observation i not in confirmed_obs whose candidate rows touch a
    # How: relevant variable in any retained hypothesis; key "confirm:" + obs_ref[i]
    # How: measure_span for station pairs on one axis among relevant variables: per axis sort
    # How: the variables by mean[MAP] position, pair neighbours (n - 1 per axis) plus the spans
    # How: of the open rules' vertices; row idx (i, j), coef (-1, +1); key "measure:i|j"
    # How: rerun_ocr per observation with > 1 finite alternative and an alternative that differs
    # How: between retained hypotheses, one per engine in ocr_engines[1:]; key
    # How: "ocr:<engine>:" + obs_ref[i]; the producing engine ocr_engines[0] is never offered:
    # How: a re-run of the same engine on the same region is not a new independent measurement
    # How: find_document per context["documents"] entry (row of its span); key "doc:<query>"
    # How: add_section per latent height variable (var_axis == 2) that is relevant
    # How: survey once per project ("survey:<project>"); expert_review per open rule
    # How: ("review:<rule id>"), both only if their role is in context["roles"]
    # How: finally drop every action whose independence_key is in context["used_keys"] or whose
    # How: key equals the group of an existing observation (update.add_observations would
    # How: replace that reading, so it adds no information)
    # Fast: one pass over observations with tensor masks; O(n + m) candidates, never all pairs
    # Test: TU-DEC-02, TU-DEC-03, TP-DEC-05
    raise NotImplementedError


def stack_actions(problem, posterior, actions):
    """ActionArrays of a list of actions under every retained hypothesis of the posterior."""
    # How: part of DEC-04; fixed rows padded to Q_MAX and broadcast to [A, K, Q]
    # How: reading rows: c = posterior.assign[:, obs] -> idx = problem.cand_idx[obs, c] [K, Q],
    # How: coef = problem.cand_coef[obs, c] * (~posterior.outlier[:, obs] & (c > 0)) (zero row
    # How: where the hypothesis treats the reading as null or outlier)
    # How: noise_var = noise_sigma^2 (inf when None for linear / reading rows means no row)
    # How: cost = action_cost per action; model index by OBS_MODELS.index
    # Fast: one torch gather per field for all reading actions; built once per (pool key, ids)
    # Test: TU-DEC-02
    raise NotImplementedError
