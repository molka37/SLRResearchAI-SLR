"""Construction déterministe des requêtes à partir des cartes de concepts (aucun appel LLM).

Chaque type de requête a un rôle précis ; un type sans matière distincte est OMIS (jamais comblé
artificiellement) :
- core-fr (optionnel) : version française du core, seulement si TOUS les concepts essentiels ont un équivalent français établi.
- core            : tous les concepts essentiels, formulations générales.
- broad           : essentiels, groupes élargis (+ termes spécialisés) ; les concepts de facette
                    `outcome`/`baseline` sont relâchés et listés dans `relaxed_concepts`.
- technical       : essentiels, terminologie spécialisée quand elle existe.
- methodological  : essentiels (hors outcome/baseline) AND termes de méthode/modèle/algorithme.
- application     : essentiels (hors outcome/baseline) AND termes du contexte industriel/applicatif.
- focused         : concepts de la requête transversale AND (OU des termes propres à la RQ). C'est la requête
                    exécutée pour la RQ : elle diffère de la requête transversale sans exiger tous les concepts à la fois.
"""

from __future__ import annotations

from slrresearch.protocol.query_planning.boolean import and_join, normalize, or_group, sanitize_term
from slrresearch.protocol.query_planning.models import (
    Concept,
    ConceptFacet,
    ConceptRole,
    PlannedQuery,
    RQConceptMap,
    RQQueryPlan,
    QueryType,
)

_RELAXABLE_FACETS = {ConceptFacet.OUTCOME, ConceptFacet.BASELINE}


def _dedupe(terms: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        key = normalize(term)
        if key and key not in seen:
            seen.add(key)
            out.append(sanitize_term(term))
    return out


def general_terms(concept: Concept) -> list[str]:
    return _dedupe(concept.terms)


def widened_terms(concept: Concept) -> list[str]:
    return _dedupe(concept.terms + concept.specialized_terms)


_TECHNICAL_FACETS = {ConceptFacet.TECHNOLOGY, ConceptFacet.DATA, ConceptFacet.METHOD}


def technical_terms(concept: Concept) -> list[str]:
    """Terminologie spécialisée uniquement pour les concepts « comment » (technologie, données, méthode) ;
    les concepts de tâche/critère gardent leurs termes généraux comme ancrage, sinon la requête serait trop étroite."""
    if concept.facet in _TECHNICAL_FACETS and concept.specialized_terms:
        return _dedupe(concept.specialized_terms)
    return general_terms(concept)


def _canonical(terms: list[str]) -> str:
    return sanitize_term(terms[0])


def _make_query(
    rq_id: str, query_type: QueryType, slug: str, groups: list[tuple[Concept | None, list[str]]],
    *, language: str = "en", relaxed: list[Concept] | None = None, rationale: str, coverage: str,
) -> PlannedQuery:
    """`groups` : (concept ou None pour un groupe fusionné, termes). Les concepts non listés ne sont pas dans la requête."""
    boolean = and_join([or_group(terms) for _, terms in groups])
    keyword = " ".join(_canonical(terms) for _, terms in groups)
    used = [c for c, _ in groups if c is not None]
    return PlannedQuery(
        query_id=f"{rq_id}-{slug}", rq_id=rq_id, query_type=query_type, language=language,
        boolean_query=boolean, keyword_query=keyword,
        essential_concepts=[c.label for c in used if c.role == ConceptRole.ESSENTIAL],
        complementary_concepts=[c.label for c in used if c.role == ConceptRole.COMPLEMENTARY],
        contextual_concepts=[c.label for c in used if c.role == ConceptRole.CONTEXTUAL],
        relaxed_concepts=[c.label for c in (relaxed or [])],
        essential_terms=_dedupe([t for c, terms in groups if c is not None and c.role == ConceptRole.ESSENTIAL for t in terms]),
        rationale=rationale, expected_coverage=coverage,
    )


def _merged_group(concepts: list[Concept]) -> list[str]:
    return _dedupe([t for c in concepts for t in general_terms(c)])


def distinctive_concepts(rq: RQConceptMap, topic_concepts: list[Concept]) -> list[Concept]:
    """Concepts essentiels qui font la particularité de la RQ : ni la technologie, ni un concept déjà
    couvert par la requête transversale (même terme, ou terme canonique qui contient un terme de domaine)."""
    domain_terms = [t for c in topic_concepts if c.facet != ConceptFacet.TECHNOLOGY for t in c.terms]
    return [
        c for c in rq.by_role(ConceptRole.ESSENTIAL)
        if c.facet != ConceptFacet.TECHNOLOGY
        and not any(_overlap(c, t) for t in topic_concepts)
        and not any(_contains(c.terms[0], d) for d in domain_terms)
    ]


def build_rq_queries(rq: RQConceptMap, topic_concepts: list[Concept] | None = None) -> RQQueryPlan:
    """`topic_concepts` : concepts de la requête transversale, qui complètent une requête `broad` réduite à un
    seul concept après relâchement des critères et comparaisons (sinon elle perdrait le domaine étudié)."""
    essentials = rq.by_role(ConceptRole.ESSENTIAL)
    focus = [c for c in essentials if c.facet not in _RELAXABLE_FACETS] or essentials
    labels = ", ".join(c.label for c in essentials)
    queries: list[PlannedQuery] = []

    def add(query: PlannedQuery) -> None:
        if all(query.boolean_query != existing.boolean_query for existing in queries):
            queries.append(query)

    add(_make_query(
        rq.rq_id, "core", "core", [(c, general_terms(c)) for c in essentials],
        rationale="Combine every essential concept with its general synonym group; highest precision for this RQ.",
        coverage=f"All essential concepts of {rq.rq_id}: {labels}.",
    ))

    relaxed = [c for c in essentials if c not in focus]
    anchors: list[Concept] = []
    if relaxed and len(focus) < 2:
        anchors = [t for t in topic_concepts or [] if not any(_overlap(t, c) for c in focus)]
    broad_concepts = [*focus, *anchors]
    if relaxed or any(c.specialized_terms for c in focus):
        add(_make_query(
            rq.rq_id, "broad", "broad", [(c, widened_terms(c)) for c in broad_concepts], relaxed=relaxed,
            rationale="Widen each concept group with specialised terms"
            + (f" and relax outcome/baseline concepts ({', '.join(c.label for c in relaxed)}) that titles/abstracts often omit." if relaxed else "."),
            coverage=f"Maximises discovery on {', '.join(c.label for c in broad_concepts)}; relaxed concepts must be re-checked at screening.",
        ))

    specialised = [c for c in essentials if c.facet in _TECHNICAL_FACETS and c.specialized_terms]
    if specialised:
        add(_make_query(
            rq.rq_id, "technical", "technical", [(c, technical_terms(c)) for c in essentials],
            rationale="Target specialised vocabulary (specific model families, technical data names) for "
            + ", ".join(c.label for c in specialised) + "; the other essential concepts keep their general terms as anchors.",
            coverage=f"Technical formulations of {', '.join(c.label for c in specialised)} within: {labels}.",
        ))

    methods = [c for c in rq.concepts if c.facet == ConceptFacet.METHOD and c.role != ConceptRole.ESSENTIAL]
    if methods:
        add(_make_query(
            rq.rq_id, "methodological", "methodological",
            [(c, general_terms(c)) for c in focus] + [(None, _merged_group(methods))], relaxed=relaxed,
            rationale="Restrict to publications that name an approach, model, algorithm or technique for the essential concepts.",
            coverage=f"{', '.join(c.label for c in focus)} combined with methods: {', '.join(c.label for c in methods)}.",
        ).model_copy(update={"complementary_concepts": [c.label for c in methods]}))

    contexts = [c for c in rq.concepts if c.facet == ConceptFacet.CONTEXT and c.role != ConceptRole.ESSENTIAL]
    if contexts:
        add(_make_query(
            rq.rq_id, "application", "application",
            [(c, general_terms(c)) for c in focus] + [(None, _merged_group(contexts))], relaxed=relaxed,
            rationale="Restrict to the industrial or practical setting in which the RQ is asked.",
            coverage=f"{', '.join(c.label for c in focus)} within: {', '.join(c.label for c in contexts)}.",
        ).model_copy(update={"contextual_concepts": [c.label for c in contexts]}))

    angle = distinctive_concepts(rq, topic_concepts or [])
    if topic_concepts and angle:
        covered = {c.label for c in angle}
        add(_make_query(
            rq.rq_id, "focused", "focused",
            [(c, general_terms(c)) for c in topic_concepts] + [(None, _merged_group(angle))],
            relaxed=[c for c in essentials if c.label not in covered
                     and not any(_overlap(c, t) for t in topic_concepts)],
            rationale="Keep the topic-wide concepts and require at least one term specific to this RQ (OR group).",
            coverage=f"Topic-wide concepts combined with any of: {', '.join(c.label for c in angle)}.",
        ).model_copy(update={"complementary_concepts": [c.label for c in angle]}))

    if all(c.french_terms for c in essentials):  # jamais de requête « française » partielle ou mélangée
        add(_make_query(
            rq.rq_id, "core", "core-fr", [(c, _dedupe(c.french_terms)) for c in essentials], language="fr",
            rationale="French-language counterpart of the core query, built only from established French scientific terms supplied for this RQ.",
            coverage=f"French-language literature on: {labels}.",
        ))
    return RQQueryPlan(rq_id=rq.rq_id, question=rq.question, concepts=rq.concepts, queries=queries)


def _overlap(a: Concept, b: Concept) -> bool:
    return a.key == b.key or bool({normalize(t) for t in a.terms} & {normalize(t) for t in b.terms})


def shared_essentials(maps: list[RQConceptMap]) -> list[Concept]:
    """Concepts essentiels présents dans TOUTES les RQ (formulations fusionnées), hors outcome/baseline."""
    first = [c for c in maps[0].by_role(ConceptRole.ESSENTIAL) if c.facet not in _RELAXABLE_FACETS]
    shared: list[Concept] = []
    for concept in first:
        merged = list(concept.terms)
        found_everywhere = True
        for other in maps[1:]:
            match = next((c for c in other.by_role(ConceptRole.ESSENTIAL) if _overlap(concept, c)), None)
            if match is None:
                found_everywhere = False
                break
            merged += match.terms
        if found_everywhere:
            shared.append(concept.model_copy(update={"terms": _dedupe(merged)}))
    return shared


def _contains(term: str, phrase: str) -> bool:
    """`phrase` apparaît en mots entiers dans `term`."""
    return f" {normalize(phrase)} " in f" {normalize(term)} "


def domain_anchor(maps: list[RQConceptMap], taken: list[Concept]) -> Concept | None:
    """Groupe « domaine » qui complète une requête transversale réduite à moins de deux concepts.

    1. Expression de domaine récurrente : le terme d'au moins deux mots retrouvé (même à l'intérieur d'une
       expression plus longue, quel que soit le rôle du concept) dans le plus de RQ, à condition de couvrir la
       MAJORITÉ d'entre elles.
    2. Sinon UN SEUL concept : la tâche essentielle, à défaut une autre tâche, à défaut un contexte. Les
       concepts ne sont jamais réunis : un OU de secteurs (« energy », « automotive »…) élargit trop."""
    taken_terms = {normalize(t) for c in taken for t in c.terms}
    candidates = [
        c for m in maps for c in m.concepts
        if c.facet not in _RELAXABLE_FACETS | {ConceptFacet.TECHNOLOGY}
        and not any(_overlap(c, used) for used in taken)
    ]

    def coverage(term: str) -> int:
        """Nombre de RQ dont un concept contient ce terme."""
        return sum(any(_contains(other, term) for c in m.concepts for other in c.terms) for m in maps)

    scored = [
        (coverage(t), concept, t) for concept in candidates for t in concept.terms
        if len(normalize(t).split()) >= 2 and normalize(t) not in taken_terms
    ]
    best = max((score for score, _, _ in scored), default=0)
    if best * 2 > len(maps):
        concept = next(c for score, c, _ in scored if score == best)  # premier ex aequo : ordre des RQ
        recurring = [t for score, c, t in scored if c is concept and score == best]
        return concept.model_copy(update={
            "label": recurring[0], "role": ConceptRole.ESSENTIAL, "terms": _dedupe(recurring + concept.terms),
        })
    tasks = [c for c in candidates if c.facet == ConceptFacet.TASK]
    ranked = (
        [c for c in tasks if c.role == ConceptRole.ESSENTIAL] + tasks
        + [c for c in candidates if c.facet == ConceptFacet.CONTEXT]
    )
    if not ranked:
        return None
    return ranked[0].model_copy(update={"role": ConceptRole.ESSENTIAL, "terms": general_terms(ranked[0])})


def build_topic_query(maps: list[RQConceptMap]) -> tuple[PlannedQuery, str, list[str]]:
    """Requête transversale (sujet entier) pour le champ historique `queries`.

    Retourne (requête, stratégie, concepts retenus)."""
    shared = shared_essentials(maps)
    strategy = "shared_essential_concepts"
    if not shared:
        strategy = "fallback_first_rq_core"
        essentials = maps[0].by_role(ConceptRole.ESSENTIAL)
        # Sans les critères mesurés ni les comparaisons : ils rendraient la requête beaucoup trop étroite.
        shared = [c for c in essentials if c.facet not in _RELAXABLE_FACETS] or essentials
    if len(shared) < 2 and (anchor := domain_anchor(maps, shared)) is not None:
        shared = [*shared, anchor]
        strategy += "+domain_anchor"
    query = _make_query(
        "TOPIC", "core", "core", [(c, general_terms(c)) for c in shared],
        rationale="Topic-wide query run on every engine: essential concepts common to the RQs"
        + (", completed by a domain anchor." if strategy.endswith("+domain_anchor") else "."),
        coverage="Topic-wide concepts: " + ", ".join(c.label for c in shared) + ".",
    )
    return query, strategy, shared
