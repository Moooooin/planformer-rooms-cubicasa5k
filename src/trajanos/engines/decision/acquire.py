"""Acquisition: the POLICIES table, ranking, next_action, myopic stopping, budget, escalation."""

from trajanos.engines.decision.actions import candidate_actions  # noqa: F401 (contracts §5)

# Why next_action returned None; the caller escalates every open risk to manual review
STOP_REASONS = ("nothing_open", "no_action", "budget", "no_positive_net", "cannot_pay")

# Keys of the budget dict: minutes left (loss units), steps left, roles available
BUDGET_KEYS = ("minutes", "steps", "roles")


def random_policy(problem, posterior, pool, actions, generator):
    """Admissible actions in random order (Study D comparator)."""
    # TODO DEC-10 (M3): Comparator policies random, max_variance, rule_variance
    # How: order = torch.randperm(len(actions), generator=generator)
    # How: estimates via evsi.make_estimate(..., evsi=None, method="random", score=None)
    # How: every policy returns its estimates ranked best first, same signature for all
    # Test: TU-DEC-14
    raise NotImplementedError


def max_variance_policy(problem, posterior, pool, actions, generator):
    """Actions ranked by total geometric variance reduction per unit cost."""
    # How: arrays = actions.stack_actions(...); scr = evsi.screen(posterior, pool, arrays)
    # How: score = (exp(logw)[None] * scr.red_geom).sum(1) / arrays.cost   # [A]
    # How: red_geom = ||Sigma_k h||^2 / (h^T Sigma_k h + r): variance removed from all stations
    # How: zero-row actions (categorical, indicator, perfect) score 0; ties broken by action id
    # Fast: one screen call, gathers only
    # Test: TU-DEC-14
    raise NotImplementedError


def rule_variance_policy(problem, posterior, pool, actions, generator):
    """Actions ranked by rule-relevant margin variance reduction per unit cost."""
    # How: R_j = risk.rule_risk(q0, ...)[0] with q0 = pool.viol.double().mean(0); open = R_j > 0
    # How: score = sum_k w_k sum_j open_j * red_rule[:, k, j] / var_g[k, j] / cost
    # How: red_rule / var_g = share of margin variance removed, comparable across rules
    # Fast: [A, K, J] reduction, one screen call shared with the other policies
    # Test: TU-DEC-14
    raise NotImplementedError


def myopic_evsi_policy(problem, posterior, pool, actions, generator):
    """All admissible actions ranked by EVSI(a) - C(a) (full myopic EVSI)."""
    # TODO DEC-11 (M3): EVSI policies myopic_evsi and hierarchical_evsi
    # How: est = evsi.estimate_evsi(problem, posterior, pool, actions) for every action
    # How: sort by net descending, ties by mc_error ascending then action id
    # How: a* = argmax_a [EVSI(a) - C(a)] (plan 10)
    # Fast: pooled blocks for all A; 100 actions < 1 s (performance.md)
    # Test: TU-DEC-15, TP-DEC-01
    raise NotImplementedError


def hierarchical_evsi_policy(problem, posterior, pool, actions, generator):
    """Cheap screen, discrete ambiguities kept separately, full EVSI on the shortlist."""
    # How: (1) continuous: rule_variance score (as above) -> top TOP_K among non-discrete kinds
    # How: (2) discrete: evsi.hypothesis_value -> tv / cost -> top TOP_K_DISCRETE among
    # How:     actions with ActionKind.discrete, so ambiguities are never removed by variance
    # How: (3) the union plus survey (EVPI, free to evaluate) -> evsi.estimate_evsi(which=...)
    # How: (4) ranked by net; unevaluated actions are not returned
    # How: (5) the caller executes the best and re-infers (update.add_observations)
    # Fast: full EVSI on <= TOP_K + TOP_K_DISCRETE + 1 actions, screen on all
    # Test: TU-DEC-15, TP-DEC-01
    raise NotImplementedError


def two_step_policy(problem, posterior, pool, actions, generator):
    """Hierarchical ranking extended by joint value of action pairs (complementary readings)."""
    # TODO DEC-16 (M5): Two-step lookahead on pairs of the shortlist
    # How: shortlist = hierarchical_evsi_policy(...)[:TOP_K]; pairs (a, b), a < b
    # How: joint outcomes from the same pool row s_o with independent noise eps[o, 0], eps[o, 1]
    # How: ll_ab = ll_a + ll_b (evsi.outcome_loglik) -> w -> risk.weighted_risk -> EVSI(a, b)
    # How: pair value = EVSI(a, b) - C(a) - C(b); if the best pair beats the best single net
    # How: and is > 0, return its member with the higher single net first, method "pooled_mc",
    # How: score = pair value; non-adaptive pair value, reported as an approximation
    # Fast: 45 pairs x [O, S] weights in ACTION_CHUNK blocks
    # Test: TU-DEC-18
    raise NotImplementedError


def learned_policy(problem, posterior, pool, actions, generator):
    """Pre-ranking by a regressor Q(b, a) ~ EVSI(a) - C(a); final choice still by EVSI."""
    # TODO DEC-17 (M5): Optional learned policy (never presented as decision-focused learning)
    # How: features per action: kind one-hot, cost, red_rule / var_g sum, red_geom, tv, mi,
    # How: R(b), K, max hypothesis weight (all from evsi.screen and evsi.hypothesis_value)
    # How: model = sklearn HistGradientBoostingRegressor trained in research on simulator runs
    # How: with pooled EVSI - C as label, loaded once through models.registry.load_weights
    # How: top TOP_K by prediction -> evsi.estimate_evsi -> ranked by net
    # Fast: one predict call on [A, F]; full EVSI only on the top TOP_K
    # Test: TU-DEC-19
    raise NotImplementedError


# Policy name -> function(problem, posterior, pool, actions, generator) -> ranked estimates.
# Defined after the functions it points at; research adds entries, never edits next_action
POLICIES = {
    "random": random_policy,
    "max_variance": max_variance_policy,
    "rule_variance": rule_variance_policy,
    "myopic_evsi": myopic_evsi_policy,
    "hierarchical_evsi": hierarchical_evsi_policy,
    "two_step": two_step_policy,
    "learned": learned_policy,
}
EVSI_POLICIES = ("myopic_evsi", "hierarchical_evsi", "two_step", "learned")


def next_action(problem, posterior, margins, actions, policy, budget=None, generator=None):
    """(action, estimate) of the next information action, or None when acquisition stops."""
    # TODO DEC-12 (M3): Myopic stopping rule, budget and escalation
    # How: margins is the MarginPool of the snapshot (evsi.make_pool); budget defaults to
    # How: config.BUDGET with all roles; generator defaults to torch.Generator().manual_seed(SEED)
    # How: reason = stop_reason(margins, actions, budget) -> None if a reason applies
    # How: admissible = actions with action_cost <= budget["minutes"] and who in roles
    # How: ranked = POLICIES[policy](problem, posterior, margins, admissible, generator)
    # How: EVSI policies: stop ("no_positive_net") unless best net > max(0, Z_MC * mc_error)
    # How: other policies: stop ("cannot_pay") when R(b), the EVPI and an upper bound on every
    # How: EVSI, is below the cheapest admissible cost; else take their first action
    # How: stopping never releases an open risk; the caller lists acquire.open_risks and
    # How: creates manual review tasks for them (agents/acquisition.py, escalation)
    # Fast: one pool per snapshot reused across steps of different actions and policies
    # Test: TU-DEC-16, TU-DEC-17, TP-DEC-05
    raise NotImplementedError


def stop_reason(pool, actions, budget):
    """First applicable entry of STOP_REASONS before ranking, or None."""
    # How: "nothing_open": every R_j == 0; "no_action": actions empty after filtering
    # How: "budget": budget["minutes"] <= 0 or budget["steps"] <= 0
    # How: the ranking-dependent reasons are decided in next_action
    # Test: TU-DEC-16
    raise NotImplementedError


def open_risks(pool):
    """Rules with risk left after stopping, each to be escalated, never released automatically."""
    # How: q = viol.mean(0); risk, decision = risk.rule_risk(q, ...)
    # How: [{"rule", "q", "risk", "decision": DECISIONS[d], "status": "open"}] for risk > 0,
    # How: sorted by risk descending; the release gate decides independently of this list
    # Test: TU-DEC-16
    raise NotImplementedError
