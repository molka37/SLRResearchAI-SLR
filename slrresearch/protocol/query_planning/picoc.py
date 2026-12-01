"""PICOC dérivé du plan de requêtes : aucun appel LLM supplémentaire.

La décomposition des RQ classe déjà chaque concept par facette ; ces facettes recouvrent le PICOC :
- Population : l'activité / le domaine étudié (`task`) et les données concernées (`data`) ;
- Intervention : la technologie (`technology`) et les méthodes / modèles (`method`) ;
- Comparaison : l'approche de référence (`baseline`) ;
- Résultat : le critère mesuré (`outcome`) ;
- Contexte : le cadre d'application (`context`).
"""

from __future__ import annotations

from slrresearch.core.picoc import PICOC_ELEMENTS, Picoc, PicocTerm
from slrresearch.protocol.query_planning.models import ConceptFacet, ConceptRole, QueryPlan, RQConceptMap

FACET_TO_PICOC: dict[ConceptFacet, str] = {
    ConceptFacet.TASK: "population",
    ConceptFacet.DATA: "population",
    ConceptFacet.TECHNOLOGY: "intervention",
    ConceptFacet.METHOD: "intervention",
    ConceptFacet.BASELINE: "comparison",
    ConceptFacet.OUTCOME: "outcome",
    ConceptFacet.CONTEXT: "context",
}


def picoc_from_maps(maps: list[RQConceptMap]) -> Picoc:
    """Regroupe les concepts de toutes les RQ par élément PICOC (un concept partagé n'apparaît qu'une fois).

    Ordre dans chaque élément : concepts essentiels d'abord, puis les plus partagés entre RQ, puis l'ordre
    d'apparition (déterministe).
    """
    merged: dict[tuple[str, str], PicocTerm] = {}
    order: dict[tuple[str, str], int] = {}
    coverage: dict[str, list[str]] = {}
    for rq_map in maps:
        covered: set[str] = set()
        for concept in rq_map.concepts:
            element = FACET_TO_PICOC[concept.facet]
            covered.add(element)
            key = (element, concept.key)
            entry = merged.get(key)
            if entry is None:
                order[key] = len(order)
                entry = merged[key] = PicocTerm(label=concept.label, terms=list(concept.terms))
            else:
                seen = {t.lower() for t in entry.terms}
                entry.terms.extend(t for t in concept.terms if t.lower() not in seen)
            entry.essential = entry.essential or concept.role == ConceptRole.ESSENTIAL
            if rq_map.rq_id not in entry.rq_ids:
                entry.rq_ids.append(rq_map.rq_id)
        coverage[rq_map.rq_id] = [e for e in PICOC_ELEMENTS if e in covered]
    by_element: dict[str, list[PicocTerm]] = {e: [] for e in PICOC_ELEMENTS}
    for key in sorted(merged, key=lambda k: (not merged[k].essential, -len(merged[k].rq_ids), order[k])):
        by_element[key[0]].append(merged[key])
    return Picoc(**by_element, rq_coverage=coverage, source="query_plan")


def picoc_from_plan(plan: QueryPlan) -> Picoc:
    maps = [RQConceptMap(rq_id=rq.rq_id, question=rq.question, concepts=rq.concepts) for rq in plan.rq_plans]
    return picoc_from_maps(maps)
