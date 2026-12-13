"""Information actions: info_action records, ACTION_KINDS, candidate generation, array packing."""

import math
from collections import namedtuple

from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import content_hash
from trajanos.engines.decision.config import DEFAULT_COSTS, DEFAULT_NOISE, P_FIND, WHO_WEIGHT
from trajanos.engines.reconstruction.config import Q_MAX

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

# Keys of an info_action (contracts section 2 plus model, obs, rule, confusion, p_success)
ACTION_KEYS = ("id", "kind", "model", "row", "obs", "rule", "noise_sigma", "confusion", "cost",
               "independence_key", "discrete", "p_success")
CONFUSION_KEYS = {"categorical": ("p_correct",), "indicator": ("tpr", "fpr")}  # Model -> keys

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
                p_success=None):
    """info_action dict with the kind's defaults filled in (contracts section 2, plus additions)."""
    if kind not in ACTION_KINDS:
        raise InvalidInput(f"kind {kind!r} is not one of {tuple(ACTION_KINDS)}")
    spec = ACTION_KINDS[kind]

    # Sparse row as plain lists: {"idx", "coef"} or an (idx, coef) pair of sequences or tensors
    if row is not None:
        idx, coef = (row["idx"], row["coef"]) if isinstance(row, dict) else row
        row = {"idx": [int(i) for i in idx], "coef": [float(c) for c in coef]}
    obs = None if obs is None else int(obs)

    # Noise in the form the observation model reads it
    noise = spec.noise if noise is None else noise
    noise_sigma = float(noise) if spec.model in ("linear", "reading") else None
    confusion = None
    if spec.model == "categorical":
        confusion = {"p_correct": float(noise)}
    elif spec.model == "indicator":
        confusion = {"tpr": float(noise[0]), "fpr": float(noise[1])}
    if p_success is None:
        p_success = P_FIND if kind == "find_document" else 1.0

    # Content id: the same action gets the same id in every run
    action = {
        "id": "act:" + content_hash([kind, independence_key, row, obs, rule])[7:23],
        "kind": kind,
        "model": spec.model,
        "row": row,
        "obs": obs,
        "rule": rule,
        "noise_sigma": noise_sigma,
        "confusion": confusion,
        "cost": dict(cost) if cost else {"minutes": spec.minutes, "who": spec.who},
        "independence_key": independence_key,
        "discrete": spec.discrete,
        "p_success": float(p_success),
    }
    validate_action(action)
    return action


def validate_action(action):
    """Raise InvalidInput if an action from an agent, the API or research code is inconsistent."""
    if not isinstance(action, dict):
        raise InvalidInput(f"info_action must be a dict, got {type(action).__name__}")
    missing = [key for key in ACTION_KEYS if key not in action]
    if missing:
        raise InvalidInput(f"info_action misses keys {missing}")
    problems = []

    # Kind and its observation model
    spec = ACTION_KINDS.get(action["kind"])
    model = action["model"]
    if spec is None:
        problems.append(f"kind {action['kind']!r} is not one of {tuple(ACTION_KINDS)}")
    elif model != spec.model:
        problems.append(f"model {model!r} is not the model {spec.model!r} of {action['kind']}")

    # What each model needs: a sparse row, an observation index, a rule
    row = action["row"]
    if model == "linear":
        idx, coef = (row.get("idx"), row.get("coef")) if isinstance(row, dict) else (None, None)
        if not isinstance(idx, list) or not isinstance(coef, list) or len(idx) != len(coef):
            problems.append(f"row must be {{'idx': [...], 'coef': [...]}} of equal length, "
                            f"got {row!r}")
        elif not (
            len(idx) <= Q_MAX
            and all(isinstance(c, (int, float)) and math.isfinite(c) for c in coef)
            and any(c != 0 for c in coef)
            and all(isinstance(i, int) and i >= 0 for i in idx)
        ):
            problems.append(f"row must have 1 to Q_MAX = {Q_MAX} entries, finite coefficients "
                            f"(one non-zero) and indices >= 0, got {row}")
    obs = action["obs"]
    if model in ("reading", "categorical") and not (isinstance(obs, int) and obs >= 0):
        problems.append(f"obs must be an observation index >= 0 for model {model}, got {obs!r}")
    if model == "indicator" and action["rule"] is None:
        problems.append("rule is required for model indicator")

    # Noise, confusion probabilities of the discrete models, success probability
    sigma = action["noise_sigma"]
    if sigma is not None and not (isinstance(sigma, (int, float)) and sigma > 0):
        problems.append(f"noise_sigma must be > 0, got {sigma!r}")
    confusion, keys = action["confusion"], CONFUSION_KEYS.get(model)
    if keys and not (
        isinstance(confusion, dict)
        and set(confusion) == set(keys)
        and all(isinstance(p, (int, float)) and 0 <= p <= 1 for p in confusion.values())
    ):
        problems.append(f"confusion must map {keys} to probabilities for model {model}, "
                        f"got {confusion!r}")
    p_success = action["p_success"]
    if not (isinstance(p_success, (int, float)) and 0 < p_success <= 1):
        problems.append(f"p_success must lie in (0, 1], got {p_success!r}")

    # Cost and independence key
    cost = action["cost"] if isinstance(action["cost"], dict) else {}
    minutes = cost.get("minutes")
    if not (isinstance(minutes, (int, float)) and 0 <= minutes < math.inf):
        problems.append(f"cost minutes must be finite and >= 0, got {minutes!r}")
    if cost.get("who") not in WHO_WEIGHT:
        problems.append(f"cost who must be one of {tuple(WHO_WEIGHT)}, got {cost.get('who')!r}")
    key = action["independence_key"]
    if not isinstance(key, str) or not key:
        problems.append(f"independence_key must be a non-empty string, got {key!r}")

    if problems:
        raise InvalidInput(f"invalid info_action {action.get('id')!r}: {'; '.join(problems)}")


def action_cost(action):
    """Cost C(a) in loss units: minutes times WHO_WEIGHT of who does it."""
    return action["cost"]["minutes"] * WHO_WEIGHT[action["cost"]["who"]]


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
