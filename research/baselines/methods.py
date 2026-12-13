"""METHODS table: every compared method as (study, fn(case, settings) -> prediction, licence)."""

from collections import namedtuple
from functools import partial

import numpy as np
import torch

from research.baselines import adjustment, llm_agent, matching, raster2seq
from trajanos.core.errors import InvalidInput
from trajanos.engines.decision.acquire import POLICIES

STUDIES = ("A", "B", "D", "E")

# Keys of a case dict, filled by research/benchmarks/run.py with what the dataset provides.
# The ground truth is never in a case; methods see only what a real system would see.
# dataset, building, seed; graph (CandidateGraph), stations, targets; image, sheet (Study A);
# rules, margins_fn, context, simulator (Study D: simulator(action) -> answer rows, built by
# the runner from research/generator/answers.py); documents (Study E)
CASE_KEYS = (
    "dataset", "building", "seed", "graph", "stations", "targets", "image", "sheet",
    "rules", "margins_fn", "context", "simulator", "documents",
)

# Keys of a prediction dict; a method fills what it produces and leaves the rest None
# x [n] station positions (model_m), std [n] or None, var_ref: station refs of x
# assign [m] candidate index (0 = null), alt [m], outlier [m] bool
# hypotheses: list of (assign [m], alt [m], logw) or None; spans: (idx, coef, mean, std) on the
#   common NLL targets, or None
# rooms (Polygons, sheet frame), walls [Nw, 4], openings [No, 4] (Study A)
# trajectory: list of steps (Study D), decisions: rule id -> DECISIONS entry
# abstain: True if the method declined the case; seconds: wall time; notes: list of strings
PREDICTION_KEYS = (
    "x", "std", "var_ref", "assign", "alt", "outlier", "hypotheses", "spans",
    "rooms", "walls", "openings", "trajectory", "decisions", "abstain", "seconds", "notes",
)

# One compared method; licence: entry of the LICENCE vocabulary (contracts section 6)
Method = namedtuple("Method", "study fn licence")


def make_prediction(**fields):
    """Prediction dict with every PREDICTION_KEYS entry, unknown keys rejected."""
    unknown = sorted(set(fields) - set(PREDICTION_KEYS))
    if unknown:
        raise InvalidInput(f"unknown prediction keys {unknown}, expected {PREDICTION_KEYS}")
    prediction = {key: fields.get(key) for key in PREDICTION_KEYS}
    prediction["abstain"] = fields.get("abstain", False)
    prediction["notes"] = fields.get("notes", [])

    # Tensors -> numpy; float arrays -> float64 (no copy if already); index and mask arrays kept
    for key, value in prediction.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            value = value.astype(np.float64, copy=False)
        prediction[key] = value
    return prediction


def trajanos_fixed(case, settings):
    """Multi-hypothesis reconstruction with fixed proximity factors (Study B)."""
    # TODO BASE-05 (M1): Adapter for the product reconstruction with fixed factors
    # How: factors = engines.reconstruction.fixed_factors(graph, stations, targets)
    # How: problem, posterior = engines.reconstruction.reconstruct(graph, stations, targets,
    # How: factors, search=settings["search"], width=settings["width"])
    # How: x = mean of the MAP hypothesis, std from engines.reconstruction.posterior
    # How: .marginal_std, hypotheses from assign / alt / logw, spans from posterior.linear_forms
    # How: on the case's common targets; seconds by time.perf_counter around the call
    # Test: TU-BASE-02
    raise NotImplementedError


def trajanos_dagn(case, settings):
    """DAGN factors, calibrated, then the same reconstruction (Study B)."""
    # TODO BASE-09 (M2): Adapters for DAGN + solver and PlanFormer
    # How: model = models.dagn.infer.load_model(settings.get("model")) once per worker and
    # How: model id (module-level dict); settings["model"] is a registry version, None = current
    # How: variant = settings.get("variant", "full"): "no_assignment_head", "fixed_variance",
    # How: "no_outlier_head" switch that head off (DAGN-09 switches, USE_*_HEAD in
    # How: models/dagn/config.py); "single_hypothesis" sets width 1; "no_solver_in_loop"
    # How: needs a settings["model"] trained with SOLVER_IN_LOOP False, else InvalidInput
    # How: factors = models.dagn.infer.predict_factors(model, graph, stations, targets) ->
    # How: models.calibration.calibrators.apply_calibration -> as trajanos_fixed from reconstruct
    # Test: TU-BASE-03
    raise NotImplementedError


def planformer(case, settings):
    """PlanFormer candidates in the Study A output taxonomy."""
    # How: part of BASE-09; model = models.planformer.infer.load_model(settings.get("model"))
    # How: once per worker and model id; settings.get("variant") only labels the rows
    # How: models.planformer.infer.predict_sheet(model, image, sheet) ->
    # How: rooms / walls / openings from the CandidateGraph in the sheet frame
    # Test: TU-BASE-03
    raise NotImplementedError


def run_acquisition(case, settings, choose):
    """Study D loop shared by every acquisition method; only `choose` differs between methods."""
    # TODO BASE-13 (M3): Shared acquisition loop and policy adapters
    # How: problem, posterior from trajanos_fixed's reconstruction (same start for everyone)
    # How: per step: x, k = engines.reconstruction.posterior.sample(posterior, S_POOL, gen);
    # How: pool = engines.decision.evsi.make_pool(x, k, margins_fn(x), rules, margins_fn, ...)
    # How: actions = engines.decision.acquire.candidate_actions(problem, posterior, context)
    # How: choice = choose(problem, posterior, pool, actions, budget); None -> stop
    # How: rows = case["simulator"](action); problem, posterior =
    # How: engines.reconstruction.update.add_observations(problem, posterior, rows)
    # How: budget["minutes"] -= action_cost, budget["steps"] -= 1, context["used_keys"] += key
    # How: final decisions for every method: risk.rule_risk on the final pool (Bayes decision),
    # How: so methods differ only in which information they bought
    # How: trajectory step = {"action", "kind", "minutes", "estimate", "risk_before", "seconds"}
    # Fast: one pool per step; the posterior update is incremental (K rank-1 updates)
    # Test: TU-BASE-04
    raise NotImplementedError


def run_policy(case, settings, policy):
    """Acquisition with one POLICIES entry of the decision engine."""
    # How: part of BASE-13; choose = lambda ...: engines.decision.acquire.next_action(problem,
    # How: posterior, pool, actions, policy, budget, generator) with the case seed
    # Test: TU-BASE-04
    raise NotImplementedError


# Method name -> Method. The runner loops over the entries of one study; defined after the
# functions it points at. Licence "unknown" until checked (OD-05 backbone, OD-08 LLM provider)
METHODS = {
    # Study B: reconstruction on identical observations
    "scaling": Method("B", adjustment.scaling, "product_ok"),
    "wls": Method("B", adjustment.wls, "product_ok"),
    "huber": Method("B", adjustment.huber, "product_ok"),
    "student_t": Method("B", adjustment.student_t, "product_ok"),
    "matching_liang": Method("B", matching.liang_oriented, "product_ok"),
    "trajanos_fixed": Method("B", trajanos_fixed, "product_ok"),
    "trajanos_dagn": Method("B", trajanos_dagn, "product_ok"),
    # Study A: vision under the official protocol
    "raster2seq": Method("A", raster2seq.predict, "research_only"),
    "raster2seq_vlm": Method("A", raster2seq.refine_vlm, "research_only"),
    "planformer": Method("A", planformer, "unknown"),
    # Study D: acquisition policies with the same tools and budget
    **{f"policy_{name}": Method("D", partial(run_policy, policy=name), "product_ok")
       for name in POLICIES},
    "llm_agent": Method("D", llm_agent.llm_agent, "unknown"),
    # Study E: plain LLM workflow comparator
    "llm_workflow": Method("E", llm_agent.llm_workflow, "unknown"),
}
