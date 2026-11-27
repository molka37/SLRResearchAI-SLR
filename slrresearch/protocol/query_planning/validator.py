"""Contrôle qualité du plan de requêtes : syntaxe, couverture, généricité, redondance, équilibre."""

from __future__ import annotations

from slrresearch.protocol.query_planning.boolean import QuerySyntaxError, normalize, parse_boolean, uses_not
from slrresearch.protocol.query_planning.decomposition import GENERIC_SINGLE_WORDS, QueryPlanningError
from slrresearch.protocol.query_planning.models import (
    Concept,
    ConceptFacet,
    ConceptRole,
    PlannedQuery,
    QueryPlan,
    RQQueryPlan,
    ValidationIssue,
)

REDUNDANCY_JACCARD = 0.85  # deux requêtes d'une même RQ dont les termes se recouvrent à plus de 85 %
_RELAXABLE = {ConceptFacet.OUTCOME, ConceptFacet.BASELINE}
_STRICT_TYPES = {"core", "technical"}  # doivent contenir TOUS les concepts essentiels


def _all_forms(concept: Concept) -> set[str]:
    return {normalize(t) for t in concept.terms + concept.specialized_terms + concept.french_terms}


def _term_set(query: PlannedQuery) -> set[str]:
    return {normalize(t) for t in parse_boolean(query.boolean_query)}


def _issue(severity, code, message, query: PlannedQuery | None = None, rq_id: str | None = None) -> ValidationIssue:
    return ValidationIssue(severity=severity, code=code, message=message, query_id=query.query_id if query else None,
                           rq_id=query.rq_id if query else rq_id)


def validate_query(query: PlannedQuery, rq: RQQueryPlan) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    try:
        terms = {normalize(t) for t in parse_boolean(query.boolean_query)}
    except QuerySyntaxError as exc:
        return [_issue("error", "SYNTAX", f"Requête booléenne invalide : {exc}", query)]
    if uses_not(query.boolean_query):
        issues.append(_issue("error", "NOT_UNJUSTIFIED", "NOT n'est autorisé que s'il est scientifiquement justifié", query))
    for term in terms:
        if len(term.split()) == 1 and term in GENERIC_SINGLE_WORDS:
            issues.append(_issue("warning", "GENERIC_TERM", f"Terme trop générique : {term}", query))
    if query.query_type == "focused":  # par construction : sujet commun + un angle de la RQ, pas tous ses concepts
        return issues
    essentials = [c for c in rq.concepts if c.role == ConceptRole.ESSENTIAL]
    keyword = normalize(query.keyword_query)
    for concept in essentials:
        present = bool(_all_forms(concept) & terms)
        if not present:
            allowed = (query.query_type not in _STRICT_TYPES and concept.label in query.relaxed_concepts
                       and concept.facet in _RELAXABLE)
            if not allowed:
                issues.append(_issue("error", "ESSENTIAL_MISSING", f"Concept essentiel absent : {concept.label}", query))
        elif not any(form in keyword for form in _all_forms(concept)):
            issues.append(_issue("error", "KEYWORD_ESSENTIAL_MISSING",
                                 f"Le concept essentiel « {concept.label} » est perdu dans la forme sans opérateurs", query))
    concept_count = len(query.essential_concepts) + len(query.complementary_concepts) + len(query.contextual_concepts)
    if concept_count < 2:
        issues.append(_issue("warning", "TOO_BROAD", "Un seul concept dans la requête : risque de bruit élevé", query))
    return issues


def validate_rq(rq: RQQueryPlan) -> list[ValidationIssue]:
    if not rq.queries:
        return [_issue("error", "RQ_NO_QUERIES", f"{rq.rq_id} n'a aucune requête dédiée", rq_id=rq.rq_id)]
    issues: list[ValidationIssue] = []
    if not any(q.query_type == "core" and q.language == "en" for q in rq.queries):
        issues.append(_issue("error", "NO_CORE", f"{rq.rq_id} n'a pas de requête core", rq_id=rq.rq_id))
    parsed: dict[str, set[str]] = {}
    for query in rq.queries:
        found = validate_query(query, rq)
        issues += found
        # `focused` peut recouvrir `core` (mêmes termes) : elle ne doit pas être retirée, c'est celle qu'on exécute.
        if query.query_type != "focused" and not any(i.severity == "error" for i in found):
            parsed[query.query_id] = _term_set(query)
    by_id = {q.query_id: q for q in rq.queries}
    ids = list(parsed)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            if by_id[first].language != by_id[second].language:
                continue
            a, b = parsed[first], parsed[second]
            jaccard = len(a & b) / len(a | b) if a | b else 1.0
            if jaccard >= REDUNDANCY_JACCARD:
                issues.append(_issue("warning", "REDUNDANT", f"{second} recouvre {first} à {jaccard:.0%}", by_id[second]))
    types = {q.query_type for q in rq.queries} - {"focused"}
    if types == {"core"}:
        issues.append(_issue("warning", "NO_BROAD_OR_FOCUSED_VARIANT",
                             f"{rq.rq_id} n'a que la requête core : équilibre précision/rappel non évaluable", rq_id=rq.rq_id))
    return issues


def validate_plan(plan: QueryPlan) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for rq in plan.rq_plans:
        issues += validate_rq(rq)
    if plan.topic_query is not None:
        issues += [i for i in validate_query(plan.topic_query, plan.rq_plans[0]) if i.severity == "error"
                   and i.code in {"SYNTAX", "NOT_UNJUSTIFIED"}]
    return issues


def revise_plan(plan: QueryPlan) -> QueryPlan:
    """Retire les requêtes invalides ou redondantes (sauf core) ; échoue si une requête core est invalide."""
    revisions = list(plan.revisions)
    rq_plans: list[RQQueryPlan] = []
    for rq in plan.rq_plans:
        issues = validate_rq(rq)
        for issue in issues:
            if issue.severity == "error" and issue.query_id and issue.query_id.endswith("-core"):
                raise QueryPlanningError(f"Requête core invalide pour {rq.rq_id} : {issue.message}")
            if issue.severity == "error" and issue.code in {"RQ_NO_QUERIES", "NO_CORE"}:
                raise QueryPlanningError(f"{rq.rq_id}: {issue.message}")
        drop = {i.query_id for i in issues if i.query_id and (i.severity == "error" or i.code == "REDUNDANT")}
        for issue in issues:
            if issue.query_id in drop and (issue.severity == "error" or issue.code == "REDUNDANT"):
                revisions.append(f"{issue.query_id} retirée : {issue.message}")
        rq_plans.append(rq.model_copy(update={"queries": [q for q in rq.queries if q.query_id not in drop]}))
    revised = plan.model_copy(update={"rq_plans": rq_plans, "revisions": revisions})
    remaining = validate_plan(revised)
    errors = [i for i in remaining if i.severity == "error"]
    if errors:
        raise QueryPlanningError("; ".join(i.message for i in errors))
    return revised.model_copy(update={"issues": [*plan.issues, *remaining]})
