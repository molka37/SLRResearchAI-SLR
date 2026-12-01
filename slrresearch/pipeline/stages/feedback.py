"""Rétroaction vers la recherche : une étape aval qui manque de matière relance une recherche ciblée.

Deux déclencheurs, chacun au plus une fois par run (budget `SLRComponents.feedback_rounds`) :

* **sélection → recherche** : moins de `FEEDBACK_MIN_INCLUDED` études retenues. On exécute, pour chaque RQ,
  la requête la plus large du plan qui n'a pas encore été lancée (`broad`, sinon `core`) ;
* **preuves → recherche** : des RQ restent sans aucune preuve vérifiée. Même règle, pour ces seules RQ ;
  les nouveaux articles retenus sont téléchargés et le RAG ne cherche que pour ces RQ, dans ces seuls documents.

Les requêtes viennent du plan déjà construit (aucun appel LLM pour les écrire). Seuls les articles
NOUVEAUX (DOI / titre normalisé) sont criblés : le coût d'un tour est borné par `FEEDBACK_RESULTS`.
Ce module ne contient que des fonctions sur les artefacts ; `slr_pipeline` décide quand les appeler.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from slrresearch.pipeline.stages.evidence import EvidenceOutcome
from slrresearch.pipeline.stages.screening import ScreeningOutcome
from slrresearch.pipeline.stages.search import RQ_ENGINE, dedupe_papers, paper_identity
from slrresearch.protocol.query_planning import QueryPlan
from slrresearch.rag.rag_artifacts import DocumentManifest
from slrresearch.reporting.agreement import cohen_kappa
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper, SearchArtifact
from slrresearch.search.policies import ScriptedPolicy
from slrresearch.search.react_agent import run_react_agent

FEEDBACK_MIN_INCLUDED = 3  # en dessous, la sélection demande une recherche complémentaire
FEEDBACK_RESULTS = 12  # résultats partagés entre les requêtes d'un tour (même ordre de grandeur que les RQ)
WIDENING_ORDER = ("broad", "core")  # de la plus large à la plus stricte


@dataclass
class FeedbackSearch:
    """Résultat d'un tour de recherche complémentaire."""

    trigger: str  # "screening" | "evidence"
    rq_ids: list[str]
    queries: list[dict]
    raw_results: int
    new_papers: list[ArtifactPaper] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def widening_queries(plan: QueryPlan, executed: set[str], rq_ids: list[str] | None = None) -> list:
    """Pour chaque RQ (ou celles de `rq_ids`), la requête anglaise la plus large du plan pas encore exécutée."""
    selected = []
    for rq in plan.rq_plans:
        if rq_ids is not None and rq.rq_id not in rq_ids:
            continue
        english = {q.query_type: q for q in rq.queries if q.language == "en"}
        for kind in WIDENING_ORDER:
            query = english.get(kind)
            if query is not None and query.boolean_query not in executed:
                selected.append(query)
                break
    return list({q.boolean_query: q for q in selected}.values())  # deux RQ peuvent partager la même requête


def novel_papers(existing: list, candidates: list) -> list:
    """Articles de `candidates` absents de `existing` (même DOI ou même titre normalisé = même article)."""
    known: set[str] = set()
    for paper in existing:
        known |= paper_identity(paper)
    return [paper for paper in dedupe_papers(candidates) if not paper_identity(paper) & known]


def feedback_search(query_plan: QueryPlan, search: SearchArtifact, registry, *, trigger: str,
                    rq_ids: list[str] | None = None) -> FeedbackSearch | None:
    """Exécute les requêtes d'élargissement ; None s'il n'en reste aucune à lancer."""
    executed = set(search.search.queries.values())
    queries = widening_queries(query_plan, executed, rq_ids)
    if not queries:
        return None
    limit = max(2, min(20, FEEDBACK_RESULTS // len(queries)))
    decisions = [{"action": "search", "tool": RQ_ENGINE, "query": q.boolean_query, "limit": limit} for q in queries]
    state = run_react_agent(
        objective=f"Recherche complémentaire ({trigger}) : {search.topic}",
        queries={f"{RQ_ENGINE}#{q.query_id}": q.boolean_query for q in queries},
        registry=registry, decide=ScriptedPolicy([*decisions, {"action": "finish"}]),
        max_steps=len(decisions) + 1, target_papers=10 ** 6,
    )
    new = [ArtifactPaper(**p.model_dump()) for p in novel_papers(search.papers, state.papers)]
    return FeedbackSearch(
        trigger=trigger, rq_ids=list(rq_ids or []),
        queries=[{"query_id": q.query_id, "rq_id": q.rq_id, "query_type": q.query_type, "query": q.boolean_query}
                 for q in queries],
        raw_results=sum(o.count for o in state.observations), new_papers=new, errors=list(state.errors),
    )


def merge_search(search: SearchArtifact, round_: FeedbackSearch, index: int) -> SearchArtifact:
    """Artefact de recherche complété : requêtes tracées (`openalex#feedback1-RQ2-broad`), articles ajoutés."""
    queries = dict(search.search.queries)
    for q in round_.queries:
        queries[f"{RQ_ENGINE}#feedback{index}-{q['query_id']}"] = q["query"]
    papers = [*search.papers, *round_.new_papers]
    meta = search.search.model_copy(update={
        "queries": queries,
        "sources_attempted": list(dict.fromkeys([*search.search.sources_attempted, RQ_ENGINE])),
        "raw_results": search.search.raw_results + round_.raw_results,
        "unique_results": len(papers),
    })
    note = search.note
    if round_.errors:
        note = "; ".join(filter(None, [note, "Erreurs de la recherche complémentaire : " + "; ".join(round_.errors)]))
    return search.model_copy(update={"search": meta, "papers": papers, "note": note})


def merge_screening(old: ScreeningOutcome, new: ScreeningOutcome) -> ScreeningOutcome:
    """Décisions des nouveaux articles ajoutées aux anciennes ; statistiques recalculées sur l'ensemble."""
    records, pending, details = [*old.records, *new.records], [*old.pending, *new.pending], [*old.details, *new.details]
    compared = [d for d in details if d.get("agreement") is not None]
    kappa = cohen_kappa([d["a_decision"] for d in compared], [d["b_decision"] for d in compared])
    stats = {
        "screened": old.stats["screened"] + new.stats["screened"],
        "automatic": sum(r.decided_by == "automatic" for r in records),
        "human": sum(r.decided_by == "human" for r in records),
        "pending": len(pending),
        "included": sum(r.final_decision == "include" for r in records),
        "excluded": sum(r.final_decision == "exclude" for r in records),
        "ab_agreement": sum(bool(d["agreement"]) for d in compared),
        "ab_disagreement": sum(not d["agreement"] for d in compared),
        "ab_kappa": None if kappa is None else round(kappa, 3),
        "ab_kappa_n": len(compared),
        "llm_errors": old.stats["llm_errors"] + new.stats["llm_errors"],
        "llm_used": old.stats["llm_used"] or new.stats["llm_used"],
        "llm_alone": old.stats.get("llm_alone", 0) + new.stats.get("llm_alone", 0),
    }
    return ScreeningOutcome(records, pending, stats, details)


def merge_manifest(old: DocumentManifest, new: DocumentManifest) -> DocumentManifest:
    return old.model_copy(update={"documents": [*old.documents, *new.documents]})


def merge_evidence(old: EvidenceOutcome, new: EvidenceOutcome) -> EvidenceOutcome:
    """Preuves trouvées après la rétroaction, renumérotées à la suite (E7, E8…), traces comprises."""
    offset = len(old.items)
    renamed = {item.id: f"E{offset + i}" for i, item in enumerate(new.items, 1)}
    items = [*old.items, *(item.model_copy(update={"id": renamed[item.id]}) for item in new.items)]
    traces = [*old.traces, *({**t, "evidence_ids": [renamed[e] for e in t.get("evidence_ids", [])]} for t in new.traces)]
    return EvidenceOutcome(items, [*old.rejected, *new.rejected], traces, {**old.facets_by_rq, **new.facets_by_rq},
                           [*old.errors, *new.errors])
