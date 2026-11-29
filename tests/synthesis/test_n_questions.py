"""Synthèse pour un nombre quelconque de questions de recherche (plus seulement RQ1–RQ3)."""

from slrresearch.core.evidence import EvidenceItem
from slrresearch.pipeline.slr_pipeline import limitation_replanner, make_rule_based_planner, synthesis_stage
from slrresearch.synthesis.plan_and_execute import (
    STRATEGY_RQ_ORDER,
    apply_strategy_protocol,
    build_planning_prompt,
    strategy_rq_order,
)


def items(rqs):
    return [EvidenceItem(id=f"E{i}", rq_id=rq, paper_id=f"P{i}", text=f"Finding number {i} for the study.", facets=["f"],
                         page=1, finding=f"Constat numéro {i} de l'étude.") for i, rq in enumerate(rqs, 1)]


def test_ordre_du_td07_conserve_pour_trois_questions():
    assert STRATEGY_RQ_ORDER == {"direct": ["RQ1", "RQ2", "RQ3"], "cot": ["RQ3", "RQ1", "RQ2"], "tot": ["RQ2", "RQ1", "RQ3"]}


def test_ordre_generalise_et_tri_naturel():
    assert strategy_rq_order("direct", ["RQ10", "RQ2", "RQ1"]) == ["RQ1", "RQ2", "RQ10"]
    assert strategy_rq_order("cot", ["RQ1", "RQ2", "RQ3", "RQ4"]) == ["RQ4", "RQ1", "RQ2", "RQ3"]
    assert strategy_rq_order("tot", ["RQ1", "RQ2", "RQ3", "RQ4"]) == ["RQ2", "RQ1", "RQ3", "RQ4"]
    assert strategy_rq_order("tot", ["RQ1"]) == ["RQ1"]


def test_synthese_a_quatre_questions_plans_valides_pour_les_trois_strategies():
    evidence = items(["RQ1", "RQ2", "RQ3", "RQ4"])
    outcome = synthesis_stage(evidence, make_rule_based_planner({}), limitation_replanner, "Produire une note.")
    assert all(c["metrics"].valid and c["metrics"].rq_coverage == 1.0 for c in outcome.comparisons)
    tot = next(c["plan"] for c in outcome.comparisons if c["strategy"] == "tot")
    assert [s.depends_on for s in tot.steps] == [[], [], ["S1", "S2"], ["S1", "S2"]]
    assert outcome.adaptive.status == "completed" and len(outcome.adaptive.sections) == 4


def test_protocole_de_strategie_et_prompt_suivent_les_rq_presentes():
    evidence = items(["RQ1", "RQ2", "RQ3", "RQ4"])
    plan = make_rule_based_planner({})("direct", "Objectif.", evidence)
    tot = apply_strategy_protocol(plan, "tot")
    assert [s.rq_id for s in tot.steps] == ["RQ2", "RQ1", "RQ3", "RQ4"]
    prompt = build_planning_prompt("cot", "Objectif.", evidence)
    assert "RQ1, RQ2, RQ3 et RQ4" in prompt and "RQ4 → RQ1 → RQ2 → RQ3" in prompt
    assert "chacune de RQ1, RQ2 et RQ3 ;" in build_planning_prompt("direct", "Objectif.", items(["RQ1", "RQ2", "RQ3"]))
