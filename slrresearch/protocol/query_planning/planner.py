"""Point d'entrée : sujet + RQ -> QueryPlan validé. Indépendant des clients d'API de recherche."""

from __future__ import annotations

from slrresearch.protocol.query_planning.builder import build_rq_queries, build_topic_query
from slrresearch.protocol.query_planning.decomposition import QueryPlanningError, decompose_research_questions
from slrresearch.protocol.query_planning.legacy import ENGINES
from slrresearch.protocol.query_planning.models import LegacyMapping, QueryPlan, RQConceptMap, ValidationIssue
from slrresearch.protocol.query_planning.validator import revise_plan, validate_plan


def build_query_plan_from_maps(topic: str, maps: list[RQConceptMap], notes: list[str] | None = None) -> QueryPlan:
    """Partie déterministe (testable sans LLM) : cartes de concepts -> requêtes -> validation/révision."""
    if not maps:
        raise QueryPlanningError("Aucune carte de concepts")
    topic_query, strategy, topic_concepts = build_topic_query(maps)
    shared = [c.label for c in topic_concepts]
    rq_plans = [build_rq_queries(m, topic_concepts) for m in maps]
    issues = [ValidationIssue(severity="warning", code="TERM_FILTER", message=n) for n in (notes or [])]
    if strategy.startswith("fallback"):
        issues.append(ValidationIssue(severity="warning", code="NO_SHARED_CONCEPT",
                                      message="Aucun concept essentiel commun à toutes les RQ : requête transversale dérivée de la première RQ"))
    if strategy.endswith("+domain_anchor"):
        issues.append(ValidationIssue(severity="warning", code="DOMAIN_ANCHOR",
                                      message=f"Requête transversale complétée par un concept de domaine : {shared[-1]}"))
    plan = QueryPlan(
        topic=topic, rq_plans=rq_plans, topic_query=topic_query, issues=issues,
        legacy_mapping=LegacyMapping(
            strategy=strategy, shared_essential_concepts=shared,
            engines={
                ENGINES[0]: "boolean_query of TOPIC-core",
                ENGINES[1]: "keyword_query of TOPIC-core (canonical term of each shared essential concept)",
                ENGINES[2]: "keyword_query of TOPIC-core (canonical term of each shared essential concept)",
            },
        ),
    )
    initial_errors = [i for i in validate_plan(plan) if i.severity == "error" and i.query_id == "TOPIC-core"]
    if initial_errors:
        raise QueryPlanningError("; ".join(i.message for i in initial_errors))
    return revise_plan(plan)


def build_query_plan(model, topic: str, questions) -> QueryPlan:
    """Décompose les RQ avec le LLM puis construit et valide le plan. Lève QueryPlanningError."""
    maps, notes = decompose_research_questions(model, topic, questions)
    return build_query_plan_from_maps(topic, maps, notes)
