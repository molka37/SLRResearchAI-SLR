"""Adaptation du plan au champ historique `queries` (un texte par moteur), sans perte de concept essentiel."""

from __future__ import annotations

from slrresearch.protocol.query_planning.models import QueryPlan

# Doit rester identique à `slrresearch.protocol.handoff.EXPECTED_TOOLS` (vérifié par un test).
ENGINES: tuple[str, ...] = ("openalex", "crossref", "semantic_scholar")


def to_legacy_queries(plan: QueryPlan) -> dict[str, str]:
    """OpenAlex reçoit la requête booléenne ; Crossref et Semantic Scholar, qui n'interprètent pas
    AND/OR de façon fiable, reçoivent la forme sans opérateurs : le terme canonique de CHAQUE concept
    de la requête transversale (aucun concept essentiel retiré, aucun terme tronqué)."""
    if plan.topic_query is None:
        raise ValueError("Le plan ne contient pas de requête transversale")
    topic = plan.topic_query
    return {"openalex": topic.boolean_query, "crossref": topic.keyword_query, "semantic_scholar": topic.keyword_query}
