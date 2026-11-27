"""Modèles de données du plan de requêtes (aucune dépendance vers les clients d'API de recherche).

Un `QueryPlan` conserve, pour chaque question de recherche (RQ), la carte des concepts et chaque
requête séparément (une requête = une RQ + un type), de façon traçable et lisible par une machine.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ConceptRole(str, Enum):
    ESSENTIAL = "essential"  # sans ce concept, un article ne peut pas répondre à la RQ
    COMPLEMENTARY = "complementary"  # précise ou élargit, jamais indispensable
    CONTEXTUAL = "contextual"  # cadre d'application (secteur, environnement)


class ConceptFacet(str, Enum):
    TECHNOLOGY = "technology"
    TASK = "task"  # activité / domaine étudié
    OUTCOME = "outcome"  # critère mesuré (précision, coût…)
    DATA = "data"
    METHOD = "method"
    CONTEXT = "context"
    BASELINE = "baseline"  # approche de comparaison


QueryType = Literal["core", "broad", "technical", "methodological", "application", "focused"]
QUERY_TYPES: tuple[str, ...] = ("core", "broad", "technical", "methodological", "application", "focused")


class Concept(BaseModel):
    """Un concept scientifique et ses formulations (acronymes et formes développées inclus)."""

    label: str = Field(min_length=2, description="Nom canonique du concept, en anglais")
    facet: ConceptFacet
    role: ConceptRole
    terms: list[str] = Field(
        min_length=1,
        description="Formulations générales équivalentes ; la première est la forme canonique",
    )
    specialized_terms: list[str] = Field(
        default_factory=list, description="Terminologie technique plus étroite (ex. GAN, VAE)"
    )
    french_terms: list[str] = Field(
        default_factory=list,
        description="Équivalents français UNIQUEMENT s'ils sont d'usage scientifique établi",
    )

    @property
    def key(self) -> str:
        return " ".join(self.label.lower().split())


class RQConceptMap(BaseModel):
    rq_id: str = Field(pattern=r"^RQ[0-9]+$")
    question: str
    concepts: list[Concept] = Field(min_length=1)

    def by_role(self, role: ConceptRole) -> list[Concept]:
        return [c for c in self.concepts if c.role == role]


class PlannedQuery(BaseModel):
    """Une requête, traçable jusqu'à sa RQ et son type."""

    query_id: str  # ex. RQ1-core, RQ1-core-fr
    rq_id: str
    query_type: QueryType
    language: Literal["en", "fr"] = "en"
    boolean_query: str
    keyword_query: str  # forme sans opérateurs, pour les moteurs qui ignorent AND/OR
    essential_concepts: list[str] = Field(default_factory=list)
    complementary_concepts: list[str] = Field(default_factory=list)
    contextual_concepts: list[str] = Field(default_factory=list)
    relaxed_concepts: list[str] = Field(
        default_factory=list, description="Concepts essentiels volontairement relâchés (requête broad)"
    )
    essential_terms: list[str] = Field(default_factory=list)
    rationale: str
    expected_coverage: str


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    query_id: str | None = None
    rq_id: str | None = None


class RQQueryPlan(BaseModel):
    rq_id: str
    question: str
    concepts: list[Concept]
    queries: list[PlannedQuery]


class LegacyMapping(BaseModel):
    """Comment le champ historique `queries` (un texte par moteur) a été dérivé du plan."""

    strategy: str
    shared_essential_concepts: list[str] = Field(default_factory=list)
    engines: dict[str, str] = Field(default_factory=dict)  # moteur -> description de la dérivation


class QueryPlan(BaseModel):
    schema_version: str = "2.0"
    topic: str
    language: Literal["en"] = "en"
    rq_plans: list[RQQueryPlan] = Field(min_length=1)
    topic_query: PlannedQuery | None = None  # requête transversale utilisée pour le champ `queries`
    legacy_mapping: LegacyMapping | None = None
    revisions: list[str] = Field(default_factory=list)  # corrections appliquées par la validation
    issues: list[ValidationIssue] = Field(default_factory=list)  # avertissements restants

    def all_queries(self) -> list[PlannedQuery]:
        return [q for rq in self.rq_plans for q in rq.queries]

    def get(self, query_id: str) -> PlannedQuery:
        for query in self.all_queries():
            if query.query_id == query_id:
                return query
        raise KeyError(query_id)
