"""Orchestrateur SLR : relie les acquis TD01 → TD08 sans les modifier.

Chaque étape consomme l'artefact validé de la précédente. Le code propre à chaque étape (adaptateurs qui
appellent le code fourni des TD et comblent les « trous » de handoff : SearchState → SearchArtifact,
décisions → ScreeningArtifact, PDF → manifeste, preuves vérifiées → EvidenceItem) vit dans
`pipeline/stages/<étape>.py` ; ce module ne garde que l'orchestration : `run_slr` enchaîne les étapes
`run_<étape>(RunState, StageContext)`, écrit les artefacts et le point de reprise, puis le rapport.
Tous les noms des étapes restent importables d'ici (tests, scripts).

Rien n'est codé en dur : tout est injecté via ``SLRComponents``.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pydantic import BaseModel

from slrresearch.core.failures import FailureLog, error_text
from slrresearch.core.picoc import Picoc
from slrresearch.core.retry import QuotaExhausted
from slrresearch.pipeline.checkpoint import (
    RunState,
    STAGE_LABELS,
    STAGE_ORDER,
    discard_reusable_pages,
    latest_resume_stage,
    prepare_resume,
    reusable_pages,
    save_checkpoint,
)
from slrresearch.pipeline.human_feedback import build_review_queue, feedback_metrics
from slrresearch.pipeline.slr_quality import quality_stage
from slrresearch.pipeline.stages.feedback import (
    FEEDBACK_MIN_INCLUDED,
    feedback_search,
    merge_evidence,
    merge_manifest,
    merge_search,
    merge_screening as merge_feedback_screening,
)
from slrresearch.protocol.handoff import load_search_plan
from slrresearch.protocol.query_planning import build_query_plan
from slrresearch.protocol.search_plan import ResearchQuestion
from slrresearch.rag.agentic_rag import controlled_decider
from slrresearch.rag.diagnostics import rag_behaviour
from slrresearch.rag.rag_artifacts import DocumentManifest, ScreeningArtifact, load_rag_handoff
from slrresearch.rag.retrieval import RetrievalConfig
from slrresearch.reporting.prisma import build_prisma_svg
from slrresearch.reporting.references import write_reference_exports
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper, load_search_artifact
from slrresearch.search.policies import ScriptedPolicy
from slrresearch.synthesis.plan_and_execute import build_llm_planner
from slrresearch.synthesis.planning_models import EvidenceItem

from slrresearch.pipeline.stages.framing import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    ENGINE_MAP,
    HumanReviewRequired,
    MAX_TERM_WORDS,
    METRIC_WORDS,
    SearchConcepts,
    _GENERIC_TASKS,
    _STOP,
    _drop_metrics,
    _on_topic_tasks,
    _short_terms,
    build_boolean_query,
    build_grouped_query,
    build_plain_query,
    derive_concepts,
    plan_screening_terms,
    questions_stage,
    search_plan_stage,
)
from slrresearch.pipeline.stages.search import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    NOISE_TITLE,
    RQ_ENGINE,
    RQ_RESULTS_BUDGET,
    TOPIC_QUERY_LIMIT,
    clean_title,
    dedupe_papers,
    planned_searches,
    search_stage,
    select_rq_queries,
    sequential_policy,
    state_to_artifact,
)
from slrresearch.pipeline.stages.screening import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    Arbiter,
    ScreeningOutcome,
    ScriptedArbiter,
    _screen_all_with_llm,
    LLM_ALONE_REASON,
    console_arbiter,
    llm_decides_alone,
    pending_arbiter,
    picoc_rule_decisions,
    screening_stage,
)
from slrresearch.pipeline.stages.documents import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    ABSTRACT_MIN_WORDS,
    Fetcher,
    PDF_HEADERS,
    PDF_META,
    _try_pdf,
    abstract_fallback_documents,
    documents_stage,
    http_pdf_fetcher,
    open_access_pdf_urls,
    pages_fingerprint,
)
from slrresearch.pipeline.stages.evidence import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    CONTEXT_BLOCK,
    EVIDENCE_CHUNK_OVERLAP,
    EVIDENCE_CHUNK_SIZE,
    EVIDENCE_TOP_K,
    EvidenceFacetList,
    EvidenceOutcome,
    FacetProvider,
    MAX_EVIDENCE_PER_PAIR,
    MIN_QUOTE_WORDS,
    _as_proposals,
    _rejection,
    _without_sentences,
    build_llm_facet_provider,
    closest_sentence,
    default_facet_provider,
    document_chunks,
    evidence_stage,
    evidence_tools,
    extract_pair_evidence,
    grounded_extractor,
    hybrid_decider,
    make_evidence_repairer,
    prewarm_dense_cache,
    rag_payload,
    renumber_facets,
    rq_retrieval_queries,
    to_evidence_item,
)
from slrresearch.pipeline.stages.synthesis import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    SynthesisOutcome,
    limitation_replanner,
    make_rule_based_planner,
    resilient_planner,
    synthesis_stage,
)
from slrresearch.pipeline.stages.report import (  # noqa: F401 - réexport (tests, scripts, monkeypatch)
    _demote,
    build_slr_report,
)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class SLRComponents:
    """Tout ce qui dépend du monde extérieur (LLM, réseau, humain) est injecté ici."""

    model: object  # LLM de questions/planification ; with_structured_output requis en live
    registry: object
    decide_factory: Callable[[dict], Callable]
    embeddings: object
    extractor: Callable
    fetcher: Fetcher
    arbiter: Arbiter = pending_arbiter
    screening_model: object | None = None
    facet_provider: FacetProvider = default_facet_provider
    decider: Callable = controlled_decider
    concepts: dict | None = None
    use_llm_planner: bool = False
    quality_judge: Callable | None = None  # TD08 : juge LLM (build_llm_judge) ; None = règles seules
    relevance_checker: Callable | None = None  # TD08 : la preuve répond-elle à la RQ ? (LLM)
    derive_concepts: bool = False  # live : termes de recherche dérivés du sujet (sinon ceux du TD02)
    mode: str = "offline"
    fixture: bool = False
    query_model: object | None = None  # LLM du plan de requêtes par RQ ; None = `model`
    chunk_size: int = EVIDENCE_CHUNK_SIZE
    chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP
    min_quote_words: int = MIN_QUOTE_WORDS
    top_k: int = EVIDENCE_TOP_K
    evidence_per_pair: int = 1  # live : MAX_EVIDENCE_PER_PAIR (extracteur qui renvoie plusieurs phrases)
    repair_evidence: bool = False  # live : quality→rag relance une recherche pour chaque affirmation signalée
    retrieval: RetrievalConfig | None = None  # lot 2 : hybride / reranking / MMR (None = BM25 du lot 1)
    evidence_memory: int = 4  # chunks gardés par l'agent entre ses deux recherches (lot 2 : 6 en live)
    review_policy: object | None = None  # humain dans la boucle du RAG (human_feedback.ReviewPolicy) ; None = sans
    evidence_workers: int = 1  # couples (RQ, étude) d'une même RQ traités en parallèle (live : 4, comme le screening)
    llm_budget: object | None = None  # core/budget.CallBudget partagé par les modèles ; None = illimité
    feedback_rounds: int = 0  # tours de recherche complémentaire autorisés (live : 2 = sélection + preuves)
    # Synthèse : générer les trois stratégies de plan même quand la première est déjà optimale (comparaison TD07).
    # Live : False, les plans qui ne peuvent plus être retenus ne coûtent plus 5 appels LLM sur 6.
    compare_strategies: bool = True


@dataclass
class SLRConfig:
    topic: str
    workdir: Path
    include_terms: set[str] = field(default_factory=lambda: {"slr", "screening", "systematic review"})
    exclude_terms: set[str] = field(default_factory=lambda: {"medicine", "clinical trial"})
    max_search_steps: int = 9
    objective: str = "Produire une note de synthèse couvrant chaque question de recherche."
    auto_terms: bool = False  # termes d'inclusion du filtre à règles dérivés du sujet (en plus de ceux fournis)
    picoc_screening: bool = True  # PICOC : critères du screening LLM et filtre A « population ET intervention »
    # A s'abstient faute de signal : l'analyse LLM tranche seule au-delà de ce seuil (None = TD05, humain).
    llm_alone_threshold: float | None = 0.80
    on_event: Callable[..., None] | None = None  # suivi en direct : on_event(kind, **données)
    # Reprise : l'étape `resume_from` et la suite sont recalculées ; l'amont est rechargé depuis `resume_dir`
    # (run source ; par défaut `workdir` lui-même). Voir `pipeline/checkpoint.py`.
    resume_from: str | None = None
    resume_dir: Path | None = None


@dataclass
class SLRResult:
    status: str  # completed | halted
    halted_at: str | None
    flow: dict
    stages: list[dict]
    report_path: Path
    report: str
    questions: list = field(default_factory=list)
    included_ids: list[str] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    quota: dict | None = None  # quota LLM épuisé : {"stage", "resume_from", "message"}


def _write_json(path: Path, payload) -> None:
    text = payload.model_dump_json(indent=2) if isinstance(payload, BaseModel) else json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")


def _write_exports(run: RunState, workdir: Path) -> None:
    """Exports de références (BibTeX/RIS/CSV) et diagramme PRISMA ; appelé même si le pipeline s'arrête tôt."""
    if run.search is not None:
        records = run.screening.records if run.screening is not None else []
        run.exports = write_reference_exports(run.search.papers, records, workdir / "exports")
    svg = build_prisma_svg(run.flow)
    if svg:
        (workdir / "prisma_flow.svg").write_text(svg, encoding="utf-8")
        run.prisma = "prisma_flow.svg"


def screening_include_terms(config: SLRConfig, concepts: dict | None) -> set[str]:
    """Termes d'inclusion du filtre à règles : ceux fournis, plus (auto_terms) les concepts du cadrage."""
    include_terms = set(config.include_terms)
    if config.auto_terms:
        include_terms |= {t.lower() for terms in (concepts or {}).values() for t in terms}
        if not include_terms:
            include_terms = {w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", config.topic.lower()) if len(w) > 3}
    return include_terms


def screening_picoc(run: RunState, config: SLRConfig) -> Picoc | None:
    """PICOC transmis au screening LLM (absent sans plan de requêtes ou si l'option est coupée)."""
    return run.plan.picoc if config.picoc_screening and run.plan is not None else None


def _screening_options(run: RunState, config: SLRConfig) -> dict:
    """Avec le PICOC, le filtre A remplace les concepts dérivés du sujet par la règle « population ET
    intervention » ; seuls les termes d'inclusion explicites restent suffisants seuls. Le prompt LLM, lui, garde
    `run.include_terms` comme mots-clés indicatifs (inchangé)."""
    picoc = screening_picoc(run, config)
    return {"picoc": picoc, "picoc_rule": picoc is not None, "rule_include_terms": set(config.include_terms),
            "llm_alone_threshold": config.llm_alone_threshold}


Emit = Callable[..., None]


@dataclass
class StageContext:
    """Ce que chaque étape reçoit en plus de l'état du run."""

    config: SLRConfig
    components: SLRComponents
    artifacts: Path
    emit: Emit

    def failure_event(self, agent: str) -> Callable[[dict], None]:
        def notify(entry: dict) -> None:
            where = " × ".join(str(entry[k]) for k in ("rq_id", "paper_id", "claim_id") if entry.get(k))
            detail = f"Échec isolé ({where}) : {entry['error_type']}" if where else f"Échec isolé : {entry['error_type']}"
            if entry.get("breaker_opened"):
                detail += " · erreurs répétées : les appels restants ne sont plus tentés"
            self.emit("agent_detail", agent=agent, detail=detail)
        return notify


# ---------------------------------------------------------------------------
# Étapes : chacune complète `RunState` et renvoie l'étiquette d'arrêt, ou None pour continuer
# ---------------------------------------------------------------------------


def run_framing(run: RunState, sc: StageContext) -> str | None:
    """Cadrage : questions de recherche validées, plan de requêtes et plan de recherche."""
    components, emit = sc.components, sc.emit
    emit("agent_start", agent="framing", detail="Formulation des questions de recherche")
    try:
        outcome = questions_stage(components.model, run.topic)
    except HumanReviewRequired as exc:
        run.log("TD01-02 questions", "human_required", error=str(exc))
        emit("agent_done", agent="framing", status="halted", summary="Sujet à reformuler : questions non exploitables")
        return "TD01-02 questions"
    except Exception as exc:  # noqa: BLE001 - LLM injoignable, quota, budget : arrêt propre, rien n'est encore fait
        run.log("TD01-02 questions", "error", error=error_text(exc))
        emit("agent_done", agent="framing", status="halted", summary=f"Questions non générées : {type(exc).__name__}")
        return "TD01-02 questions"
    run.questions, run.question_status, run.repair_attempts = outcome.questions, outcome.status, outcome.repair_attempts
    run.log("TD01-02 questions", outcome.status, repair_attempts=outcome.repair_attempts)
    concepts = components.concepts
    query_plan = None
    if concepts is None and components.derive_concepts:
        emit("agent_detail", agent="framing", detail="Construction des requêtes par question de recherche")
        try:
            query_plan = build_query_plan(components.query_model or components.model, run.topic, outcome.questions)
            concepts = plan_screening_terms(query_plan)
        except Exception as exc:  # noqa: BLE001 - plan invalide ou appel en échec : repli sur la stratégie historique
            emit("agent_detail", agent="framing", detail=f"Plan de requêtes par RQ indisponible ({error_text(exc, 160)}) ; requêtes historiques")
            run.log("TD01-02 requêtes", "fallback", error=error_text(exc))
            try:
                concepts = derive_concepts(components.model, run.topic, outcome.questions)  # appel LLM du seul repli
            except Exception as exc2:  # noqa: BLE001 - sans termes propres au sujet, la recherche n'a pas de sens
                run.log("TD01-02 requêtes", "error", error=error_text(exc2))
                emit("agent_done", agent="framing", status="halted", summary=f"Requêtes non construites : {type(exc2).__name__}")
                return "TD01-02 requêtes"
    run.concepts = concepts
    run.plan = search_plan_stage(run.topic, outcome.questions, concepts, query_plan=query_plan)
    _write_json(sc.artifacts / "search_plan.json", run.plan)
    run.include_terms = screening_include_terms(sc.config, concepts)
    emit("agent_done", agent="framing", summary=f"{len(outcome.questions)} questions de recherche · requêtes prêtes")
    save_checkpoint(sc.artifacts, run, "framing", {
        "questions": [{"identifier": q.identifier, "question": q.question} for q in run.questions],
        "question_status": run.question_status, "repair_attempts": run.repair_attempts, "concepts": concepts,
    })
    return None


def run_search(run: RunState, sc: StageContext) -> str | None:
    components, emit, plan = sc.components, sc.emit, run.plan
    emit("agent_start", agent="search", detail="Interrogation des bases bibliographiques")
    if plan.query_plan is not None:  # requête transversale partout, puis une requête dédiée par RQ
        decisions = planned_searches(plan)
        decide, max_steps = ScriptedPolicy([*decisions, {"action": "finish"}]), len(decisions) + 1
    else:
        decide, max_steps = components.decide_factory(plan.queries), sc.config.max_search_steps
    state = search_stage(plan, components.registry, decide, max_steps)
    run.search_errors = state.errors
    if not state.papers:
        run.log("TD03 recherche", "no_results", stop_reason=state.stop_reason, errors=state.errors)
        emit("agent_done", agent="search", status="halted", summary="Aucun article trouvé : élargissez le sujet")
        return "TD03 recherche"
    state.papers = dedupe_papers(state.papers)
    run.search = state_to_artifact(state, run.topic, pedagogical_fixture=components.fixture)
    _write_json(sc.artifacts / "search_results.json", run.search)
    run.flow.update(identified=run.search.search.raw_results, after_dedup=len(run.search.papers))
    run.log("TD03 recherche", state.stop_reason or "done", raw=run.flow["identified"], unique=run.flow["after_dedup"], errors=state.errors)
    emit("agent_done", agent="search", summary=f"{run.flow['after_dedup']} articles uniques ({run.flow['identified']} résultats bruts)")
    save_checkpoint(sc.artifacts, run, "search", {"errors": run.search_errors})
    return None


def run_screening(run: RunState, sc: StageContext) -> str | None:
    components, emit, flow = sc.components, sc.emit, run.flow
    emit("agent_start", agent="screening", detail=f"{flow['after_dedup']} articles à analyser (règles, LLM, arbitrage)")
    screening = screening_stage(
        run.search.papers, run.topic, run.include_terms, sc.config.exclude_terms,
        llm_model=components.screening_model, arbiter=components.arbiter, **_screening_options(run, sc.config),
    )
    _set_screening(run, screening)
    if len(run.included_ids) < FEEDBACK_MIN_INCLUDED:  # trop peu d'études : recherche complémentaire
        feedback_round(run, sc, "screening")
        screening = run.screening
    _write_screening(run, sc)
    run.log("TD04 screening", "done", **screening.stats)
    emit("agent_done", agent="screening", status="done" if run.included_ids else "halted",
         summary=f"{len(run.included_ids)} retenus · {screening.stats['excluded']} exclus · {screening.stats['pending']} à valider")
    save_checkpoint(sc.artifacts, run, "screening", {"stats": screening.stats, "feedback": run.feedback})
    return None if run.included_ids else "TD04 screening"


def _write_screening(run: RunState, sc: StageContext) -> None:
    screening = run.screening
    _write_json(
        sc.artifacts / "screening_decisions.json",
        ScreeningArtifact(schema_version="1.0", origin="TD04", source_artifact="search_results.json", decisions=screening.records),
    )
    _write_json(sc.artifacts / "human_review_queue.json", screening.pending)
    _write_json(sc.artifacts / "screening_details.json", screening.details)


def feedback_round(run: RunState, sc: StageContext, trigger: str, rq_ids: list[str] | None = None) -> list[str]:
    """Rétroaction vers la recherche (stages/feedback.py) : nouvelle recherche ciblée, criblage des seuls
    nouveaux articles, fusion dans les artefacts. Renvoie les identifiants des articles nouvellement retenus."""
    components, emit = sc.components, sc.emit
    if len(run.feedback) >= components.feedback_rounds or run.plan.query_plan is None:
        return []
    if any(r["trigger"] == trigger for r in run.feedback):
        return []  # chaque déclencheur au plus une fois
    agent = "screening" if trigger == "screening" else "evidence"
    reason = (f"{len(run.included_ids)} étude(s) retenue(s) seulement" if trigger == "screening"
              else f"{', '.join(rq_ids or [])} sans preuve")
    emit("agent_detail", agent=agent, detail=f"Rétroaction : {reason} → recherche complémentaire")
    found = feedback_search(run.plan.query_plan, run.search, components.registry, trigger=trigger, rq_ids=rq_ids)
    entry = {"trigger": trigger, "reason": reason, "rq_ids": list(rq_ids or []),
             "queries": found.queries if found else [], "raw_results": found.raw_results if found else 0,
             "new_papers": len(found.new_papers) if found else 0, "new_included": [], "evidence": 0}
    run.feedback.append(entry)
    if found is None:
        entry["status"] = "no_query"  # toutes les requêtes d'élargissement du plan ont déjà été lancées
        run.log("Rétroaction recherche", "no_query", trigger=trigger, reason=reason)
        return []
    run.search = merge_search(run.search, found, len(run.feedback))
    _write_json(sc.artifacts / "search_results.json", run.search)
    run.flow.update(identified=run.search.search.raw_results, after_dedup=len(run.search.papers))
    before = set(run.included_ids)
    if found.new_papers:
        extra = screening_stage(found.new_papers, run.topic, run.include_terms, sc.config.exclude_terms,
                                llm_model=components.screening_model, arbiter=components.arbiter,
                                **_screening_options(run, sc.config))
        _set_screening(run, merge_feedback_screening(run.screening, extra))
    entry["new_included"] = [pid for pid in run.included_ids if pid not in before]
    entry["status"] = "done"
    run.flow.update(feedback_rounds=len(run.feedback), feedback_new_papers=sum(r["new_papers"] for r in run.feedback))
    run.log("Rétroaction recherche", "done", trigger=trigger, reason=reason, queries=len(found.queries),
            new_papers=entry["new_papers"], new_included=len(entry["new_included"]))
    emit("agent_detail", agent=agent, detail=f"Rétroaction : {entry['new_papers']} nouvel(aux) article(s), "
                                             f"{len(entry['new_included'])} retenu(s)")
    # L'artefact de recherche a changé : le point de reprise de la recherche suit (flux PRISMA compris).
    save_checkpoint(sc.artifacts, run, "search", {"errors": run.search_errors},
                    log=[e for e in run.stages if not e["stage"].startswith(("TD04", "Documents", "TD05"))])
    return entry["new_included"]


def _set_screening(run: RunState, screening: ScreeningOutcome) -> None:
    run.screening = screening
    run.included_ids = [r.paper_id for r in screening.records if r.final_decision == "include"]
    run.flow.update(screened=len(run.search.papers), excluded=screening.stats["excluded"],
                    pending_human=screening.stats["pending"], included=len(run.included_ids))


def reusing_fetcher(fetcher: Fetcher, pages: dict[str, list[str]], reused: list[str]) -> Fetcher:
    """Textes intégraux déjà obtenus par le run repris : rendus sans nouveau téléchargement."""
    def fetch(paper: ArtifactPaper):
        if paper.id in pages:
            reused.append(paper.id)
            return pages[paper.id]
        return fetcher(paper)
    return fetch


def prewarming_fetcher(fetcher: Fetcher, components: "SLRComponents", pool) -> Fetcher:
    """Chaque texte intégral obtenu est encodé en arrière-plan (cache de vecteurs du RAG) pendant que le
    téléchargement suivant attend le réseau. Un échec du préchauffage est ignoré : les preuves encoderont alors
    elles-mêmes, avec le même résultat."""
    def fetch(paper: ArtifactPaper):
        pages = fetcher(paper)
        if pages:
            pool.submit(_prewarm_quietly, components, paper.id, pages)
        return pages
    return fetch


def _prewarm_quietly(components: "SLRComponents", paper_id: str, pages: list[str]) -> None:
    try:
        prewarm_dense_cache(components.embeddings, components.retrieval, paper_id, pages,
                            components.chunk_size, components.chunk_overlap)
    except Exception as exc:  # noqa: BLE001 - optimisation seulement : jamais bloquante
        print(f"[documents] préchauffage des vecteurs de {paper_id} ignoré : {error_text(exc)}", file=sys.stderr)


def run_documents(run: RunState, sc: StageContext) -> str | None:
    emit = sc.emit
    emit("agent_start", agent="documents", detail=f"Récupération de {len(run.included_ids)} textes intégraux")
    by_id = run.papers_by_id
    reused: list[str] = []
    fetcher = reusing_fetcher(sc.components.fetcher, run.reusable_pages, reused) if run.reusable_pages else sc.components.fetcher
    # Un seul thread : l'encodage passe de toute façon par le verrou d'inférence commun. Fermé (attendu) avant
    # les preuves, qui sinon encoderaient une seconde fois un document en cours de préchauffage.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="prewarm") as pool:
        manifest, pages = documents_stage([by_id[i] for i in run.included_ids],
                                          prewarming_fetcher(fetcher, sc.components, pool), fixture=sc.components.fixture)
    _write_json(sc.artifacts / "document_manifest.json", manifest)
    _write_json(sc.artifacts / "extracted_pages.json", pages)
    discard_reusable_pages(sc.artifacts)
    _load_documents(run, sc.artifacts)
    full = len(run.documents) - len(run.abstract_ids)
    run.log("Documents", "done", retrieved=full, unavailable=run.flow["fulltext_unavailable"],
            abstract_only=len(run.abstract_ids), **({"reused": len(reused)} if run.reusable_pages else {}))
    emit("agent_done", agent="documents", status="done" if run.documents else "halted",
         summary=f"{full} textes intégraux · {len(run.abstract_ids)} résumés seuls"
         + (f" · {len(reused)} repris du run précédent" if reused else ""))
    save_checkpoint(sc.artifacts, run, "documents", {"feedback": run.feedback})
    return None if run.documents else "Documents"


def _load_documents(run: RunState, artifacts: Path) -> None:
    """Manifeste + pages écrits → documents du RAG (texte intégral, puis résumés en repli)."""
    run.manifest = DocumentManifest.model_validate_json((artifacts / "document_manifest.json").read_text(encoding="utf-8"))
    documents, run.lineage = load_rag_handoff(artifacts)  # code du TD05 : joint les 3 artefacts
    duplicates = sum(1 for d in run.manifest.documents if d.status == "duplicate")
    abstracts = abstract_fallback_documents(run.manifest, run.papers_by_id)
    run.documents = documents + abstracts
    run.abstract_ids = {d.paper_id for d in abstracts}
    run.flow.update(fulltext_retrieved=len(documents), fulltext_duplicate=duplicates,
                    fulltext_unavailable=len(run.included_ids) - len(documents) - duplicates, abstract_only=len(abstracts))


def _write_review(run: RunState, sc: StageContext, flagged: dict[str, str]) -> None:
    """File des cas où le RAG se trompe probablement (humain dans la boucle) + auto-évaluation du RAG."""
    policy = sc.components.review_policy
    titles = {p.id: p.title for p in run.search.papers}
    queue = build_review_queue(run.evidence.rejected, run.evidence.items, flagged, run.questions, titles, policy)
    metrics = feedback_metrics(policy.history) if policy is not None else None
    run.review = (queue, policy, metrics)
    run.flow.update(evidence_review_pending=len(queue), evidence_review_applied=len(policy.applied) if policy else 0)
    _write_json(sc.artifacts / "evidence_review_queue.json", {
        "cases": [c.model_dump() for c in queue],
        "applied": policy.applied if policy else [],
        "self_evaluation": metrics,
    })


def _paper_fields(run: RunState) -> dict:
    papers = run.search.papers
    return {"paper_urls": {p.id: p.url for p in papers}, "paper_years": {p.id: p.year for p in papers},
            "abstract_only": run.abstract_ids}


def run_evidence(run: RunState, sc: StageContext) -> str | None:
    components, emit, flow = sc.components, sc.emit, run.flow
    emit("agent_start", agent="evidence", detail="Recherche de passages citables pour chaque question")
    run.retrieval_queries = rq_retrieval_queries(run.questions, run.plan.query_plan, run.concepts)
    evid = evidence_stage(
        run.documents, run.questions, embeddings=components.embeddings, extractor=components.extractor,
        facet_provider=components.facet_provider, decider=components.decider, **_paper_fields(run),
        chunk_size=components.chunk_size, chunk_overlap=components.chunk_overlap,
        min_quote_words=components.min_quote_words, k=components.top_k,
        retrieval_queries=run.retrieval_queries, max_evidence_per_pair=components.evidence_per_pair,
        retrieval=components.retrieval, memory_limit=components.evidence_memory,
        review_policy=components.review_policy,
        failures=FailureLog(on_failure=sc.failure_event("evidence")),
        max_workers=components.evidence_workers,
    )
    covered = {e.rq_id for e in evid.items}
    uncovered = [q for q in run.questions if q.identifier not in covered]
    if uncovered:
        new_ids = feedback_round(run, sc, "evidence", [q.identifier for q in uncovered])
        if run.feedback and run.feedback[-1]["trigger"] == "evidence" and run.feedback[-1]["status"] == "done":
            evid = _evidence_after_feedback(run, sc, evid, uncovered, new_ids)
    run.evidence = evid
    run.evidence_payload = {"required_rqs": sorted({e.rq_id for e in evid.items}), **rag_payload(evid)}
    _write_json(sc.artifacts / "slr_evidence.json", run.evidence_payload)
    abstained = sum(1 for r in evid.rejected if r["status"] == "no_evidence")
    duplicates = sum(1 for r in evid.rejected if r["status"] == "duplicate")
    behaviour = rag_behaviour(run.evidence_payload)
    flow.update(proposal_rejection_rate=behaviour["proposal_rejection_rate"],
                proposal_selection_rate=behaviour["proposal_selection_rate"], evidence_proposals=behaviour["proposals"])
    flow.update(evidence_verified=len(evid.items), evidence_rejected=len(evid.rejected) - abstained - duplicates,
                evidence_abstained=abstained, evidence_duplicates=duplicates,
                rqs_with_evidence=len({e.rq_id for e in evid.items}),
                evidence_errors=behaviour["errors"], evidence_skipped=behaviour["skipped"])
    run.log("TD05-06 preuves", "done", verified=len(evid.items), rejected=len(evid.rejected) - abstained, abstained=abstained,
            errors=behaviour["errors"], skipped=behaviour["skipped"], facet_fallbacks=sum(e["step"] == "facets" for e in evid.errors))
    failed = behaviour["errors"] + behaviour["skipped"]
    emit("agent_done", agent="evidence", status="done" if evid.items else "halted",
         summary=f"{len(evid.items)} preuves vérifiées · {flow['rqs_with_evidence']}/{len(run.questions)} questions couvertes"
         + (f" · {failed} couple(s) non traité(s) après erreur" if failed else ""))
    _write_review(run, sc, {})
    return None if evid.items else "TD05-06 preuves"


def _evidence_after_feedback(run: RunState, sc: StageContext, evid, uncovered: list, new_ids: list[str]):
    """Après une recherche complémentaire : sélection réécrite ; articles retenus téléchargés, puis RAG pour
    les seules RQ sans preuve. Les points de reprise de la sélection et des documents sont toujours réécrits."""
    components = sc.components
    _write_screening(run, sc)
    new_docs = []
    if new_ids:
        by_id = run.papers_by_id
        manifest, pages = documents_stage([by_id[i] for i in new_ids], components.fetcher, fixture=components.fixture)
        old_pages = json.loads((sc.artifacts / "extracted_pages.json").read_text(encoding="utf-8"))
        _write_json(sc.artifacts / "document_manifest.json", merge_manifest(run.manifest, manifest))
        _write_json(sc.artifacts / "extracted_pages.json", {**old_pages, **pages})
        _load_documents(run, sc.artifacts)
        new_docs = [d for d in run.documents if d.paper_id in set(new_ids)]
    entry = run.feedback[-1]
    if new_docs:
        extra = evidence_stage(
            new_docs, uncovered, embeddings=components.embeddings, extractor=components.extractor,
            facet_provider=components.facet_provider, decider=components.decider, **_paper_fields(run),
            chunk_size=components.chunk_size, chunk_overlap=components.chunk_overlap,
            min_quote_words=components.min_quote_words, k=components.top_k,
            retrieval_queries=run.retrieval_queries, max_evidence_per_pair=components.evidence_per_pair,
            retrieval=components.retrieval, memory_limit=components.evidence_memory,
            review_policy=components.review_policy, failures=FailureLog(on_failure=sc.failure_event("evidence")),
            max_workers=components.evidence_workers, known_facets=evid.facets_by_rq,
        )
        entry["evidence"] = len(extra.items)
        evid = merge_evidence(evid, extra)
    entry["documents"] = len(new_docs)
    run.log("Rétroaction preuves", "done", documents=len(new_docs), evidence=entry["evidence"])
    # Recherche, sélection et documents ont changé : leurs points de reprise suivent.
    upstream = [e for e in run.stages if not e["stage"].startswith("TD05")]
    save_checkpoint(sc.artifacts, run, "screening", {"stats": run.screening.stats, "feedback": run.feedback}, log=upstream)
    save_checkpoint(sc.artifacts, run, "documents", {"feedback": run.feedback}, log=upstream)
    return evid


def run_synthesis(run: RunState, sc: StageContext) -> str | None:
    """Synthèse (TD07) puis contrôle qualité avec réparations routées (TD08)."""
    components, emit, evid, flow = sc.components, sc.emit, run.evidence, run.flow
    emit("agent_start", agent="synthesis", detail="Planification puis rédaction de la synthèse")
    covered_rqs = {e.rq_id for e in evid.items}
    rule_planner = make_rule_based_planner(evid.facets_by_rq)
    fallbacks: list[str] = []
    if components.use_llm_planner and covered_rqs:  # N RQ couvertes (plus seulement RQ1–RQ3)
        def note_fallback(strategy: str, exc: Exception) -> None:
            fallbacks.append(strategy)
            emit("agent_detail", agent="synthesis", detail=f"Plan « {strategy} » du modèle invalide : plan à règles utilisé")

        planner = resilient_planner(build_llm_planner(components.model), rule_planner, note_fallback)
    else:
        planner = rule_planner
    synthesis = synthesis_stage(evid.items, planner, limitation_replanner, sc.config.objective,
                                compare_all=components.compare_strategies)
    run.synthesis = synthesis
    run.log("TD07 plan-and-execute", synthesis.adaptive.status, strategy=synthesis.chosen_strategy,
            classic=synthesis.classic.status, revisions=synthesis.adaptive.revisions, planner_fallbacks=fallbacks)
    emit("agent_done", agent="synthesis", summary=f"Synthèse rédigée · {synthesis.adaptive.revisions} révision(s) du plan"
         + (f" · {len(fallbacks)} plan(s) à règles en repli" if fallbacks else ""))

    # Qualité : contrôle de la note avant livraison
    emit("agent_start", agent="quality", detail="Vérification de chaque affirmation contre ses preuves")
    quality = quality_stage(
        synthesis, evid.items, run.questions,
        {"search": json.loads(run.search.model_dump_json()),
         "screening": {"decisions": [r.model_dump() for r in run.screening.records]},
         "rag": run.evidence_payload},
        judge=components.quality_judge,
        relevance_checker=components.relevance_checker,
        # Réparation par nouvelle recherche seulement en live (un appel d'extraction par affirmation signalée).
        evidence_repairer=make_evidence_repairer(
            run.documents, run.questions, evid.items, embeddings=components.embeddings,
            extractor=components.extractor, facets_by_rq=evid.facets_by_rq, decider=components.decider,
            retrieval_queries=run.retrieval_queries, **_paper_fields(run), k=components.top_k,
            chunk_size=components.chunk_size, chunk_overlap=components.chunk_overlap,
            min_quote_words=components.min_quote_words,
            retrieval=components.retrieval, memory_limit=components.evidence_memory,
        ) if components.repair_evidence else None,
        review_policy=components.review_policy,
        failures=FailureLog(on_failure=sc.failure_event("quality")),
    )
    # Preuves sélectionnées par le RAG mais contestées par la 1re évaluation qualité → cas à valider.
    first = quality.history[0] if quality.history else None
    claim_evidence = {c["id"]: c["evidence_ids"][0] for c in quality.draft.get("claims", []) if c.get("evidence_ids")}
    _write_review(run, sc, {claim_evidence[f.claim_id]: f.reason for f in (first.findings if first else [])
                            if f.status != "supported" and f.claim_id in claim_evidence})
    run.quality = quality
    _write_json(sc.artifacts / "synthesis_note.json", {"draft_report": quality.draft, "repaired_report": quality.final_report})
    _write_json(sc.artifacts / "quality_check.json", {
        "status": quality.result.status, "transitions": quality.result.transitions,
        "history": [q.model_dump() for q in quality.history],
        "errors": quality.errors,
        "handoffs": [h.model_dump(exclude={"artifact"}) | {"artifact_keys": sorted(h.artifact)} for h in quality.result.handoffs],
    })
    final = quality.result.state.quality
    flow.update(quality_verdict=final.verdict, quality_score=round(final.score, 3), quality_errors=len(quality.errors))
    run.log("TD08 qualité", quality.result.status, verdict=final.verdict, score=round(final.score, 3),
            evaluations=len(quality.history), llm_judge=components.quality_judge is not None, errors=len(quality.errors))
    emit("agent_done", agent="quality", summary=f"Verdict {final.verdict} · score {final.score:.0%}")
    repaired = quality.kept_added_evidence  # preuves trouvées par la réparation quality→rag et conservées
    if quality.added_evidence:
        flow.update(evidence_repaired=len(repaired))
        _write_json(sc.artifacts / "slr_evidence_repairs.json", [e.model_dump() for e in quality.added_evidence])
    run.final_evidence = evid.items + repaired
    return None


STAGE_RUNNERS: dict[str, Callable[[RunState, StageContext], str | None]] = {
    "framing": run_framing, "search": run_search, "screening": run_screening,
    "documents": run_documents, "evidence": run_evidence, "synthesis": run_synthesis,
}
# Agents de l'interface (ui/events) affichés comme terminés quand leur étape est reprise d'un run précédent.
STAGE_AGENTS = {"framing": ("framing",), "search": ("search",), "screening": ("screening",),
                "documents": ("documents",), "evidence": ("evidence",), "synthesis": ("synthesis", "quality")}


# ---------------------------------------------------------------------------
# Reprise : rechargement de l'amont depuis les artefacts et le point de reprise
# ---------------------------------------------------------------------------


def restore_stages(run: RunState, checkpoint: dict, artifacts: Path, stages: tuple[str, ...], config: SLRConfig) -> None:
    """Recharge l'état des étapes `stages` (déjà terminées par le run source) sans les recalculer."""
    data = {s: checkpoint["stages"][s]["data"] for s in stages}
    if "framing" in data:
        framing = data["framing"]
        run.questions = [ResearchQuestion.model_validate(q) for q in framing["questions"]]
        run.question_status, run.repair_attempts = framing["question_status"], framing["repair_attempts"]
        run.concepts = framing["concepts"]
        run.plan = load_search_plan(artifacts / "search_plan.json")
        run.include_terms = screening_include_terms(config, run.concepts)  # options du run courant
    if "search" in data:
        run.search = load_search_artifact(artifacts / "search_results.json")
        run.search_errors = data["search"]["errors"]
    if "screening" in data:
        decisions = ScreeningArtifact.model_validate_json((artifacts / "screening_decisions.json").read_text(encoding="utf-8"))
        pending = json.loads((artifacts / "human_review_queue.json").read_text(encoding="utf-8"))
        details = json.loads((artifacts / "screening_details.json").read_text(encoding="utf-8"))
        run.screening = ScreeningOutcome(decisions.decisions, pending, data["screening"]["stats"], details)
        run.included_ids = [r.paper_id for r in decisions.decisions if r.final_decision == "include"]
    if "documents" in data:
        _load_documents(run, artifacts)
    for stage in reversed(stages):
        if "feedback" in data.get(stage, {}):
            run.feedback = list(data[stage]["feedback"])
            break
    last = checkpoint["stages"][stages[-1]]
    run.flow.update(last["flow"])
    run.stages.extend(last["log"])


def run_slr(config: SLRConfig, components: SLRComponents) -> SLRResult:
    artifacts = config.workdir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    run = RunState(topic=config.topic, mode=components.mode)

    def emit(kind: str, **data) -> None:
        if config.on_event is not None:
            try:
                config.on_event(kind, **data)
            except Exception:  # noqa: BLE001 - le suivi ne doit jamais faire échouer une analyse
                pass

    run.on_log = lambda entry: emit("stage_log", **entry)  # même journal dans slr_run.json et events.jsonl
    sc = StageContext(config, components, artifacts, emit)
    start = 0
    if config.resume_from is not None:
        source = Path(config.resume_dir or config.workdir)
        checkpoint = prepare_resume(source, config.workdir, config.resume_from, config.topic, components.mode)
        start = STAGE_ORDER.index(config.resume_from)
        restore_stages(run, checkpoint, artifacts, STAGE_ORDER[:start], config)
        run.resumed = {"stage": config.resume_from, "source": source.name}
        if start <= STAGE_ORDER.index("documents"):
            run.reusable_pages = reusable_pages(artifacts)
        for stage in STAGE_ORDER[:start]:
            for agent in STAGE_AGENTS[stage]:
                emit("agent_done", agent=agent, summary=f"Repris du run précédent ({source.name})")

    halted = None
    stage = STAGE_ORDER[start]
    try:
        for stage in STAGE_ORDER[start:]:
            if (halted := STAGE_RUNNERS[stage](run, sc)) is not None:
                break
    except QuotaExhausted as exc:
        # Quota journalier du LLM épuisé : arrêt propre. Les étapes terminées restent dans le point de reprise ;
        # on relance avec une autre clé à partir de `resume_from` (les réponses déjà obtenues sont en cache).
        resume_from = latest_resume_stage(config.workdir, config.topic, components.mode)
        run.quota = {"stage": stage, "resume_from": resume_from, "message": exc.message}
        halted = QUOTA_HALT
        run.log(QUOTA_HALT, "halted", stage=STAGE_LABELS[stage], resume_from=resume_from)
        emit("quota_exhausted", stage=stage, resume_from=resume_from, message=exc.message)
    return _finish(run, config, components, artifacts, emit, halted)


QUOTA_HALT = "Quota LLM épuisé"


def _finish(run: RunState, config: SLRConfig, components: SLRComponents, artifacts: Path, emit: Emit,
            halted_at: str | None) -> SLRResult:
    run.halted_at = halted_at
    _write_exports(run, config.workdir)
    synthesis = run.synthesis if halted_at is None else None
    evidence = run.final_evidence if halted_at is None else []
    report = build_slr_report(run, synthesis, evidence)
    report_path = config.workdir / "slr_report.md"
    report_path.write_text(report, encoding="utf-8")
    emit("run_done", halted_at=halted_at, flow=run.flow)  # bilan chiffré final dans le journal d'événements
    _write_json(artifacts / "slr_run.json", {
        "topic": config.topic, "mode": components.mode, "halted_at": halted_at, "flow": run.flow, "stages": run.stages,
        "quota": run.quota,
        "provenance": {
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "llm": getattr(components.model, "model", None) or getattr(components.model, "model_name", None) or type(components.model).__name__,
            "chunk_size": components.chunk_size, "chunk_overlap": components.chunk_overlap,
            "min_quote_words": components.min_quote_words, "top_k": components.top_k,
            "embeddings": getattr(components.embeddings, "model_name", type(components.embeddings).__name__),
            "retrieval": (components.retrieval or RetrievalConfig()).label, "evidence_memory": components.evidence_memory,
            "resumed": run.resumed,
            "llm_budget": components.llm_budget.summary() if components.llm_budget is not None else None,
        },
    })
    return SLRResult(
        status="halted" if halted_at else "completed",
        halted_at=halted_at, flow=run.flow, stages=run.stages, report_path=report_path, report=report,
        questions=run.questions, included_ids=run.included_ids, evidence=evidence, quota=run.quota,
    )
