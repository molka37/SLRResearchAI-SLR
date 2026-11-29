"""Recherche (TD03) : requêtes planifiées, ReAct contrôlé, déduplication → artefact bibliographique."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone

from slrresearch.protocol.handoff import SearchPlanArtifact
from slrresearch.protocol.query_planning import QueryPlan
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper, SearchArtifact, SearchMetadata
from slrresearch.search.contracts import SearchState
from slrresearch.search.policies import ScriptedPolicy
from slrresearch.search.react_agent import run_react_agent


TOPIC_QUERY_LIMIT = 6  # résultats par moteur pour la requête transversale
RQ_RESULTS_BUDGET = 12  # résultats partagés entre les requêtes dédiées aux RQ
RQ_ENGINE = "openalex"  # seul des trois moteurs à appliquer fiablement AND/OR


def select_rq_queries(query_plan: QueryPlan) -> list:
    """Une requête par RQ : `focused` (sujet + angle propre à la RQ) ; à défaut `broad` si elle garde au moins
    deux concepts, sinon `core`."""
    selected = []
    for rq in query_plan.rq_plans:
        english = {q.query_type: q for q in rq.queries if q.language == "en"}
        broad = english.get("broad")
        if "focused" in english:
            selected.append(english["focused"])
        elif broad and len(broad.essential_concepts) >= 2:
            selected.append(broad)
        elif "core" in english:
            selected.append(english["core"])
    return selected


def planned_searches(plan: SearchPlanArtifact) -> list[dict]:
    """Actions de recherche dérivées du plan. Le plafond total reste proche de l'ancien (3 × 10 résultats),
    pour ne pas augmenter le nombre d'articles envoyés au screening LLM."""
    searches = [
        {"action": "search", "tool": tool, "query": query, "limit": TOPIC_QUERY_LIMIT}
        for tool, query in plan.queries.items()
    ]
    rq_queries = select_rq_queries(plan.query_plan) if plan.query_plan else []
    if rq_queries:
        limit = max(2, min(20, RQ_RESULTS_BUDGET // len(rq_queries)))
        by_key = {(s["tool"], s["query"]): s for s in searches}
        for q in rq_queries:
            same = by_key.get((RQ_ENGINE, q.boolean_query))
            if same:  # requête déjà prévue : on lui ajoute le quota de la RQ au lieu de la rejouer
                same["limit"] = min(20, same["limit"] + limit)
            else:
                by_key[(RQ_ENGINE, q.boolean_query)] = search = {
                    "action": "search", "tool": RQ_ENGINE, "query": q.boolean_query, "limit": limit}
                searches.append(search)
    return searches


def sequential_policy(queries: dict[str, str], limit: int = 10) -> ScriptedPolicy:
    """Politique reproductible : chaque outil une fois, puis finish."""
    decisions = [
        {"action": "search", "tool": tool, "query": query, "limit": limit}
        for tool, query in queries.items()
    ]
    return ScriptedPolicy([*decisions, {"action": "finish"}])


NOISE_TITLE = re.compile(
    r"^supplemental (information|material)|^supplementary (information|material|file)"
    r"|^title page\b|^(front|back) matter\b|^table of contents\b|^cover\b|^editorial board\b",
    re.I,
)


def clean_title(title: str) -> str:
    """Crossref renvoie parfois '&lt;title&gt;…&lt;/title&gt;' : on décode puis on retire les balises."""
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(title or "")).split())


def _norm_title(t: str) -> str:
    t = re.sub(r"\((pre-?print|version \d+)\)", " ", (t or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _norm_doi(d: str) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").lower()).strip()


def paper_identity(paper) -> set[str]:
    """Clés d'identité d'un article (DOI et titre normalisés), mêmes règles que `dedupe_papers`."""
    keys = {f"doi:{_norm_doi(paper.doi)}" if _norm_doi(paper.doi) else "", f"title:{_norm_title(clean_title(paper.title))}"}
    return {k for k in keys if k and k not in {"doi:", "title:"}}


def dedupe_papers(papers: list) -> list:
    """Déduplication inter-sources (DOI puis titre normalisé) + retrait des annexes sans résumé.

    Le TD03 ne dédoublonne que par identifiant : le même article remonté par OpenAlex (W…) et
    Crossref (DOI) ou sous deux versions (preprint / éditeur) est compté deux fois.
    """
    norm_title, norm_doi = _norm_title, _norm_doi
    best: dict[str, object] = {}
    for paper in papers:
        paper = paper.model_copy(update={"title": clean_title(paper.title)})
        if NOISE_TITLE.match(paper.title) and not paper.abstract:
            continue
        key = norm_doi(paper.doi) or norm_title(paper.title)
        for existing_key, existing in list(best.items()):
            if norm_title(existing.title) == norm_title(paper.title) and norm_title(paper.title):
                key = existing_key
                break
        current = best.get(key)
        if current is None or (not current.abstract and paper.abstract):
            best[key] = paper
    return list(best.values())


def search_stage(plan: SearchPlanArtifact, registry, decide, max_steps: int = 6, target_papers: int = 50) -> SearchState:
    return run_react_agent(
        objective=f"Trouver des articles pour la revue : {plan.topic}",
        queries=plan.queries,
        registry=registry,
        decide=decide,
        max_steps=max_steps,
        target_papers=target_papers,
    )


def state_to_artifact(
    state: SearchState,
    topic: str,
    *,
    pedagogical_fixture: bool = False,
    created_at: str | None = None,
) -> SearchArtifact:
    """Handoff TD03 → TD04 automatique (amélioration demandée par le sujet).

    Propriétés garanties : origin == "TD03", requêtes et sources tentées
    conservées, unique_results == len(papers), erreurs d'API (ex. 429) tracées.
    """
    if not state.finished:
        raise ValueError("Le SearchState doit être terminé avant l'export")
    if not state.papers:
        raise ValueError("Aucun article collecté : rien à transmettre au screening")
    searched = [a for a in state.actions_executed if a.action == "search" and a.tool]
    attempted = list(dict.fromkeys(a.tool for a in searched))
    queries = dict(state.queries)
    for action in searched:  # les requêtes dédiées aux RQ sont tracées en plus de la requête transversale
        if action.query not in queries.values():
            extra = sum(key.startswith(f"{action.tool}#") for key in queries) + 2
            queries[f"{action.tool}#{extra}"] = action.query
    failures = [
        f"{o.tool or 'inconnu'}: {o.status}" + (f" ({o.error})" if o.error else "")
        for o in state.observations
        if o.status not in {"success", "empty"}
    ]
    note = "Erreurs de collecte : " + "; ".join(failures) if failures else ""
    return SearchArtifact(
        schema_version="1.0",
        origin="TD03",
        topic=topic,
        created_at=created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        pedagogical_fixture=pedagogical_fixture,
        note=note,
        search=SearchMetadata(
            queries=queries,
            sources_attempted=attempted,
            stop_reason=state.stop_reason or "unknown",
            raw_results=sum(o.count for o in state.observations),
            unique_results=len(state.papers),
        ),
        papers=[ArtifactPaper(**paper.model_dump()) for paper in state.papers],
    )
