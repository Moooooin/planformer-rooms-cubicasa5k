"""LLM agent with the same tools and budget (Study D) and a plain LLM workflow (Study E)."""

PURPOSE_D = "study_d_llm_agent"  # Gateway purpose tag, used for usage logs and the replay cache
PURPOSE_E = "study_e_llm_workflow"
TOP_HYPOTHESES = 5  # Hypotheses shown in the belief summary
MAX_INVALID = 1  # Invalid tool calls tolerated per step before the agent is stopped

# Tools offered to the LLM agent: exactly the choices the policies have
TOOLS_D = (
    {"name": "choose_action", "description": "Execute one offered information action by id.",
     "input_schema": {"type": "object", "properties": {"action_id": {"type": "string"}},
                      "required": ["action_id"]}},
    {"name": "stop", "description": "Stop acquiring information; open risks go to review.",
     "input_schema": {"type": "object", "properties": {}}},
)


def belief_summary(problem, posterior, pool, actions, budget):
    """Text summary of the belief, the open rules and the offered actions for the LLM."""
    # TODO BASE-12 (M3): LLM agent with the same tools and cost budget (Study D)
    # How: rules: id, q, risk, current Bayes decision (risk.rule_risk on the pool)
    # How: top TOP_HYPOTHESES weights and what distinguishes them (differing assignments)
    # How: offered actions: id, kind, what it observes in words, cost in minutes and who
    # How: budget left; no raw arrays; numbers rounded for the prompt only
    # Test: TU-BASE-15
    raise NotImplementedError


def llm_agent(case, settings):
    """Study D prediction: trajectory chosen by an LLM through methods.run_acquisition."""
    # How: part of BASE-12; choose(problem, posterior, pool, actions, budget):
    # How:   integrations.llm.gateway.complete(messages=[system prompt, belief_summary(...)],
    # How:   tools=TOOLS_D, purpose=PURPOSE_D) -> tool call
    # How:   choose_action with an id not offered -> re-ask once (MAX_INVALID), then stop
    # How:   stop -> None; the chosen action gets an estimate with method "llm_agent"
    # How: methods.run_acquisition(case, settings, choose): same start, same simulator, same
    # How: budget and the same final Bayes decisions as the policies, so only the choice of
    # How: actions differs; tokens and provider cost recorded per step, separate from minutes
    # How: replay cache of the gateway keyed by prompt hash makes reruns deterministic
    # Fast: one LLM call per step, belief summary built from the pool already computed
    # Test: TU-BASE-15, TU-BASE-16
    raise NotImplementedError


def llm_workflow(case, settings):
    """Study E comparator: an ordinary LLM workflow with comparable tools, no solver, no gates."""
    # TODO BASE-14 (M5): Plain LLM workflow comparator (Study E)
    # How: inputs: the case documents (rendered pages and extracted text), tools: page view,
    # How: text search, calculator; integrations.llm.gateway.complete with purpose PURPOSE_E
    # How: asks for living area, GRZ, GFZ and a proof draft in a fixed JSON schema
    # How: output scored like Trajanos' results against the professional ground truth
    # How: real documents only where OD-03 and OD-08 allow sending them to the provider
    # Test: TU-BASE-17
    raise NotImplementedError
