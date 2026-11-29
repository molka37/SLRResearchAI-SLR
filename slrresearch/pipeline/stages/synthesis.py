"""Synthèse (TD07) : planificateurs, replanning et Plan-and-Execute sur les preuves vérifiées."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from slrresearch.rag.agentic_rag_models import EvidenceFacet
from slrresearch.synthesis.plan_and_execute import (
    compare_planning_strategies,
    run_classic,
    run_with_replanning,
    strategy_rq_order,
)
from slrresearch.synthesis.planning_models import EvidenceItem, ExecutionResult, PlanCandidate, PlanStep


def make_rule_based_planner(facets_by_rq: dict[str, list[EvidenceFacet]]):
    """Planner déterministe générique (remplace controlled_planner, lié à E1..E8)."""

    def planner(strategy: str, objective: str, evidence: list[EvidenceItem]) -> PlanCandidate:
        rqs = sorted({item.rq_id for item in evidence})
        order = strategy_rq_order(strategy, rqs)
        steps: list[PlanStep] = []
        for index, rq in enumerate(order):
            items = [item for item in evidence if item.rq_id == rq]
            wanted = [f.id for f in facets_by_rq.get(rq, [])] or sorted({f for item in items for f in item.facets})
            if strategy == "tot":
                depends = [] if index < 2 else [steps[0].id, steps[1].id]
            else:
                depends = [steps[-1].id] if steps else []
            steps.append(
                PlanStep(
                    id=f"S{index + 1}",
                    rq_id=rq,
                    objective=f"Synthétiser les preuves vérifiées pour {rq}.",
                    evidence_ids=[item.id for item in items],
                    required_facets=wanted or ["any"],
                    depends_on=depends,
                )
            )
        return PlanCandidate(
            strategy=strategy,
            objective=objective,
            steps=steps,
            reasoning_summary=[f"Ordre {strategy} : {' → '.join(order)}"],
            explored_alternatives=["organisation par RQ", "par étude", "par risque"] if strategy == "tot" else [],
            llm_calls=0,
        )

    return planner


def resilient_planner(llm_planner, fallback_planner, on_fallback: Callable[[str, Exception], None] | None = None):
    """Un plan LLM inutilisable (même après réparation des dépendances) ne doit pas faire échouer toute l'analyse :
    la stratégie concernée bascule sur le planificateur à règles, et le repli est signalé."""

    def planner(strategy: str, objective: str, evidence: list[EvidenceItem]) -> PlanCandidate:
        try:
            return llm_planner(strategy, objective, evidence)
        except Exception as exc:  # noqa: BLE001 - plan invalide, sortie structurée refusée, quota…
            if on_fallback:
                on_fallback(strategy, exc)
            return fallback_planner(strategy, objective, evidence)

    return planner


def limitation_replanner(plan: PlanCandidate, failed_step: PlanStep, available_facets: set[str]) -> PlanCandidate:
    """Replanning générique : on n'invente aucune preuve, on explicite la limite."""
    revised = []
    for step in plan.steps:
        if step.id != failed_step.id:
            revised.append(step)
            continue
        supported = [facet for facet in step.required_facets if facet in available_facets]
        revised.append(
            step.model_copy(
                update={
                    "objective": f"Synthétiser ce que les preuves étayent pour {step.rq_id} et signaler explicitement les aspects non couverts.",
                    "required_facets": supported or step.required_facets[:1],
                    "mode": "limitation",
                }
            )
        )
    return plan.model_copy(update={"steps": revised})


@dataclass
class SynthesisOutcome:
    comparisons: list[dict]
    chosen_strategy: str
    classic: ExecutionResult
    adaptive: ExecutionResult


def synthesis_stage(evidence, planner, replanner, objective: str, max_revisions: int | None = None) -> SynthesisOutcome:
    required = {item.rq_id for item in evidence}
    comparisons = compare_planning_strategies(planner, objective, evidence, required)
    valid = [c for c in comparisons if c["metrics"].valid]
    if not valid:
        raise ValueError("Aucun plan valide : " + "; ".join(e for c in comparisons for e in c["metrics"].errors))
    best = max(valid, key=lambda c: (c["metrics"].rq_coverage, c["metrics"].consistency, c["metrics"].section_coverage))
    plan = best["plan"]
    # une étape peut être révisée une fois : budget = (échec + reprise) par étape + marge
    max_revisions = len(plan.steps) if max_revisions is None else max_revisions
    budget = 2 * len(plan.steps) + 2
    classic = run_classic(plan, evidence, required, max_retries=1, max_actions=budget)
    adaptive = run_with_replanning(plan, evidence, required, replanner, max_revisions=max_revisions, max_actions=budget)
    return SynthesisOutcome(comparisons, best["strategy"], classic, adaptive)
