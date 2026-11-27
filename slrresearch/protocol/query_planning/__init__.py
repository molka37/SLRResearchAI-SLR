"""Génération de requêtes bibliographiques pilotée par les questions de recherche."""

from slrresearch.protocol.query_planning.decomposition import QueryPlanningError
from slrresearch.protocol.query_planning.legacy import ENGINES, to_legacy_queries
from slrresearch.protocol.query_planning.models import (
    Concept,
    ConceptFacet,
    ConceptRole,
    PlannedQuery,
    QueryPlan,
    RQConceptMap,
    RQQueryPlan,
    ValidationIssue,
)
from slrresearch.protocol.query_planning.planner import build_query_plan, build_query_plan_from_maps

__all__ = [
    "Concept", "ConceptFacet", "ConceptRole", "ENGINES", "PlannedQuery", "QueryPlan", "QueryPlanningError",
    "RQConceptMap", "RQQueryPlan", "ValidationIssue", "build_query_plan", "build_query_plan_from_maps",
    "to_legacy_queries",
]
