"""Orchestrateur SLR : relie les acquis TD01 → TD07 sans les modifier.

Chaque étape consomme l'artefact validé de la précédente. Les fonctions de ce
module sont des *adaptateurs* : elles appellent le code fourni (generate/repair
TD02, ReAct TD03, screening TD04, RAG TD05, RAG agentique TD06, Plan-and-Execute
TD07) et comblent les « trous » de handoff que le sujet laissait au projet
personnel (SearchState → SearchArtifact, décisions → ScreeningArtifact,
PDF → manifeste, preuves vérifiées → EvidenceItem).

Rien n'est codé en dur : tout est injecté via ``SLRComponents``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
import re
from collections import Counter
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Callable

import httpx
from pydantic import BaseModel, Field, field_validator

from slrresearch.rag.agentic_rag import controlled_decider, evaluate_facets, run_adaptive_retrieval
from slrresearch.rag.agentic_rag_models import AdaptiveRAGState, EvidenceFacet, RetrievalAction
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.retrieval import RetrievalConfig, configured_retrieve, embedding_retrieve
from slrresearch.rag.sentence_extractor import split_sentences
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper
from slrresearch.screening.artifacts import SearchArtifact, SearchMetadata, load_search_artifact
from slrresearch.search.contracts import SearchState
from slrresearch.protocol.handoff import EXPECTED_TOOLS, ResearchQuestionArtifact, SearchPlanArtifact, load_search_plan
from slrresearch.protocol.query_planning import QueryPlan, QueryPlanningError, build_query_plan, to_legacy_queries
from slrresearch.screening.llm_screening_agent import ComparisonResult, LLMScreeningDecision, compare_decisions, screen_with_llm
from slrresearch.documents.pdf_loader import extract_pdf_pages
from slrresearch.documents.text_cleaning import match_key, prepare_pages_for_evidence
from slrresearch.synthesis.plan_and_execute import (
    STRATEGY_RQ_ORDER,
    build_llm_planner,
    compare_planning_strategies,
    run_classic,
    run_with_replanning,
)
from slrresearch.synthesis.planning_models import EvidenceItem, ExecutionResult, PlanCandidate, PlanStep
from slrresearch.search.policies import ScriptedPolicy, extract_json_object
from slrresearch.rag.rag_artifacts import (
    DocumentManifest,
    DocumentRecord,
    ScreeningArtifact,
    ScreeningRecord,
    SourceDocument,
    load_rag_handoff,
)
from slrresearch.rag.chunking import chunk_sentences, section_weights
from slrresearch.rag.diagnostics import behaviour_markdown, rag_behaviour
from slrresearch.rag.rag_pipeline import build_context, partial_ratio, verify_evidence
from slrresearch.search.react_agent import run_react_agent
from slrresearch.screening.screening_agent import ScreeningAgent, ScreeningDecision
from slrresearch.protocol.search_plan import (
    SEARCH_CONCEPTS,
    ResearchQuestion,
    build_few_shot_prompt,
    build_queries,
    run_controlled_workflow,
)
from slrresearch.synthesis.td07_runtime import build_report_markdown
from slrresearch.pipeline.slr_quality import quality_report_markdown, quality_stage, validated_execution
from slrresearch.pipeline.human_feedback import build_review_queue, feedback_metrics, review_markdown
from slrresearch.core.failures import FailureLog
from slrresearch.pipeline.checkpoint import (
    STAGE_LABELS,
    STAGE_ORDER,
    RunState,
    discard_reusable_pages,
    prepare_resume,
    reusable_pages,
    save_checkpoint,
)
from slrresearch.reporting.agreement import cohen_kappa
from slrresearch.reporting.prisma import build_prisma_svg
from slrresearch.reporting.references import write_reference_exports


class HumanReviewRequired(RuntimeError):
    """Le workflow contrôlé s'abstient : un humain doit intervenir."""


# ---------------------------------------------------------------------------
# TD01 + TD02 : sujet → questions de recherche validées → plan de recherche
# ---------------------------------------------------------------------------

# Le TD02 produit les clés scholar/ieee/acm ; le TD03 attend openalex/crossref/
# semantic_scholar (handoff.EXPECTED_TOOLS). Ce mapping explicite répare cet écart.
ENGINE_MAP = {"scholar": "openalex", "ieee": "crossref", "acm": "semantic_scholar"}


MAX_TERM_WORDS = 4


def _short_terms(terms: list[str]) -> list[str]:
    """Termes courts et uniques : une phrase longue ne matche rien dans les API."""
    seen, out = set(), []
    for term in terms:
        term = " ".join(str(term).split()[:MAX_TERM_WORDS]).strip(" \"'")
        if term and term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out


METRIC_WORDS = {"precision", "recall", "accuracy", "efficiency", "speed", "time", "cost", "factor", "factors",
                "strategy", "strategies", "performance", "effectiveness", "processing"}


def _drop_metrics(terms: list[str]) -> list[str]:
    """Les RQ parlent de précision / temps / efficacité : ce sont des résultats, pas des concepts de recherche."""
    kept = [t for t in terms if not (set(t.lower().split()) & METRIC_WORDS)]
    return kept or terms


class SearchConcepts(BaseModel):
    """Concepts de recherche spécifiques au sujet (termes anglais, courts)."""

    task: list[str] = Field(min_length=1, max_length=4)
    technology: list[str] = Field(min_length=1, max_length=4)

    @field_validator("task", "technology", mode="after")
    @classmethod
    def _shorten(cls, value):
        value = _drop_metrics(_short_terms(value))
        if not value:
            raise ValueError("Au moins un terme non vide")
        return value


def questions_stage(model, topic: str):
    """Few-shot (TD02) → validation regex+Pydantic → un seul repair → sinon humain."""
    text = str(model.invoke(build_few_shot_prompt(topic)).content).strip()
    outcome = run_controlled_workflow(model, text)
    if outcome.status == "human_required":
        raise HumanReviewRequired(f"Questions de recherche invalides : {outcome.error}")
    return outcome


_STOP = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with", "by", "using", "use"}
_GENERIC_TASKS = {"systematic review", "systematic reviews", "literature review", "review"}


def _on_topic_tasks(tasks: list[str], topic: str) -> list[str]:
    """Écarte les termes de tâche hors sujet (« data extraction » pour un sujet de screening) et le
    terme générique « systematic review », qui noyait la requête OpenAlex. Repli : liste d'origine."""
    topic_words = {w for w in re.findall(r"[a-z]+", topic.lower()) if w not in _STOP}
    stem = lambda w: w[:5]
    topic_stems = {stem(w) for w in topic_words}
    kept = [
        t for t in tasks
        if t.lower().strip() not in _GENERIC_TASKS
        and any(stem(w) in topic_stems for w in re.findall(r"[a-z]+", t.lower()) if w not in _STOP)
    ]
    return kept or tasks


def derive_concepts(model, topic: str, questions) -> dict[str, list[str]]:
    """Le TD02 fixe SEARCH_CONCEPTS pour un seul sujet ; on les dérive du sujet."""
    prompt = (
        "Pour une revue systématique, donne les termes de recherche ANGLAIS "
        "(2 à 3 synonymes par liste) décrivant la tâche étudiée et la technologie.\n"
        "Chaque terme fait 1 à 3 MOTS maximum (ex. 'abstract screening', 'LLM'), "
        "jamais une phrase, et n'est pas le sujet recopié tel quel.\n"
        "IMPORTANT : dérive les termes du SUJET uniquement. 'task' = l'activité étudiée "
        "(ex. 'title and abstract screening', 'study selection'), 'technology' = l'outil "
        "(ex. 'large language model', 'LLM', 'GPT'). N'y mets JAMAIS de mesure ou de résultat "
        "(précision, efficacité, temps, vitesse, stratégie) et ne répète pas 'LLM' dans 'task'.\n"
        f"Sujet : {topic}\n"
        + "\n".join(f"{q.identifier}. {q.question}" for q in questions)
    )
    try:
        result = model.with_structured_output(SearchConcepts).invoke(prompt)
        concepts = SearchConcepts.model_validate(result)
    except Exception as exc:  # ex. Groq 400 tool_use_failed : le modèle répond en texte au lieu d'appeler l'outil
        print(f"[concepts] sortie structurée refusée ({type(exc).__name__}) : repli sur du JSON simple", file=sys.stderr)
        raw = model.invoke(
            prompt + '\nRéponds UNIQUEMENT par un objet JSON : {"task": ["..."], "technology": ["..."]}'
        )
        concepts = SearchConcepts.model_validate(extract_json_object(str(raw.content)))
    return {"task": _on_topic_tasks(concepts.task, topic), "technology": concepts.technology}


def build_boolean_query(concepts: dict[str, list[str]]) -> str:
    """Même règle que TD02/TODO 5 : AND entre concepts, OR entre couples."""
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    return " OR ".join(f'("{t}" AND "{x}")' for t in tasks for x in techs)


def build_grouped_query(concepts: dict[str, list[str]]) -> str:
    """OpenAlex : (tâche1 OR tâche2) AND (techno1 OR techno2).

    Plus strict que le produit croisé du TD02 : chaque article doit contenir une tâche ET une
    technologie, ce qui évite les clauses génériques (« summary review ») qui remontent du bruit.
    """
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    group = lambda terms: "(" + " OR ".join(f'"{t}"' for t in terms) + ")"
    return f"{group(tasks)} AND {group(techs)}"


def build_plain_query(concepts: dict[str, list[str]], topic: str = "") -> str:
    """Crossref / Semantic Scholar ignorent AND/OR et font une recherche floue.

    Le sujet lui-même est la meilleure requête (« title screen LLM » ramenait des écrans de
    télévision et des « Title Page »). À défaut de sujet : 1er terme de chaque concept.
    """
    if topic.strip():
        return topic.strip()
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    return f"{tasks[0]} {techs[0]}"


def plan_screening_terms(query_plan: QueryPlan) -> dict[str, list[str]]:
    """Termes du filtre à règles tirés de la requête transversale. Les sigles de moins de 4 caractères sont
    écartés : le filtre cherche des sous-chaînes (« GAN » se trouve dans « organization »)."""
    return {"topic": [t for t in query_plan.topic_query.essential_terms if len(t) >= 4]}


def search_plan_stage(
    topic: str, questions, concepts: dict | None = None, query_plan: QueryPlan | None = None
) -> SearchPlanArtifact:
    if query_plan is not None:
        queries = to_legacy_queries(query_plan)  # champ historique dérivé du plan, un texte par moteur
    elif concepts is None or concepts == SEARCH_CONCEPTS:
        legacy = build_queries(questions)  # code du TD02, inchangé
        queries = {ENGINE_MAP[engine]: query for engine, query in legacy.items()}
    else:
        if not questions:
            raise ValueError("Au moins une RQ validée est nécessaire")
        concepts = {k: _short_terms(v) for k, v in concepts.items()}
        boolean, plain = build_grouped_query(concepts), build_plain_query(concepts, topic)
        queries = {engine: (boolean if engine == "openalex" else plain) for engine in EXPECTED_TOOLS}
    return SearchPlanArtifact(
        origin="slr_pipeline",
        produced_by="TD02",
        topic=topic,
        questions=[
            ResearchQuestionArtifact(identifier=q.identifier, question=q.question)
            for q in questions
        ],
        queries=queries,
        query_plan=query_plan,
    )


# ---------------------------------------------------------------------------
# TD03 : recherche (ReAct contrôlé) → artefact bibliographique
# ---------------------------------------------------------------------------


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


def dedupe_papers(papers: list) -> list:
    """Déduplication inter-sources (DOI puis titre normalisé) + retrait des annexes sans résumé.

    Le TD03 ne dédoublonne que par identifiant : le même article remonté par OpenAlex (W…) et
    Crossref (DOI) ou sous deux versions (preprint / éditeur) est compté deux fois.
    """
    def norm_title(t: str) -> str:
        t = re.sub(r"\((pre-?print|version \d+)\)", " ", (t or "").lower())
        return re.sub(r"[^a-z0-9]+", " ", t).strip()

    def norm_doi(d: str) -> str:
        return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").lower()).strip()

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


# ---------------------------------------------------------------------------
# TD04 : screening A (règles) + B (LLM) + C (comparaison) + arbitrage humain
# ---------------------------------------------------------------------------

# arbitre(paper, A, B|None, comparaison|None) -> ("include"|"exclude", justification) | None
Arbiter = Callable[..., "tuple[str, str] | None"]


def pending_arbiter(paper, deterministic, llm, comparison):
    """Par défaut : aucune décision inventée, le cas reste en attente d'un humain."""
    return None


class ScriptedArbiter:
    """Rejoue des décisions humaines déjà prises (id → (décision, justification))."""

    def __init__(self, decisions: dict[str, tuple[str, str]]):
        self.decisions = decisions

    def __call__(self, paper, deterministic, llm, comparison):
        return self.decisions.get(paper.id)


def console_arbiter(paper, deterministic, llm, comparison):  # pragma: no cover - interactif
    print(f"\n--- Arbitrage humain : {paper.id} ---\nTitre : {paper.title}\nRésumé : {paper.abstract or '(absent)'}")
    print(f"A (règles) : {deterministic.decision} {deterministic.reasons}")
    if llm is not None:
        print(f"B (LLM)    : {llm.decision} {llm.reasons}")
    aliases = {"i": "include", "include": "include", "e": "exclude", "exclude": "exclude", "s": "skip", "skip": "skip"}
    try:
        while True:  # une faute de frappe ne doit jamais valoir « skip » en silence
            choice = aliases.get(input("Décision [include(i)/exclude(e)/skip(s)] : ").strip().lower())
            if choice:
                break
            print("  Réponse non reconnue : tape i, e ou s.")
        if choice == "skip":
            return None
        while True:
            reason = input("Justification (obligatoire) : ").strip()
            if reason:
                return (choice, reason)
            print("  Une justification est obligatoire.")
    except EOFError:
        return None


@dataclass
class ScreeningOutcome:
    records: list[ScreeningRecord]
    pending: list[dict]
    stats: dict
    details: list[dict] = field(default_factory=list)  # détail A / B / C par article (interface, audit)


def _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers: int) -> dict:
    """Screening LLM de tous les articles, en parallèle. `{paper_id: décision}` ; échec → absent."""
    if llm_model is None or not papers:
        return {}

    def one(paper):
        try:
            return paper.id, screen_with_llm(llm_model, paper, topic, include_terms, exclude_terms)
        except Exception:  # noqa: BLE001 - l'échec est compté par l'appelant
            return paper.id, None

    if max_workers <= 1:
        pairs = [one(paper) for paper in papers]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            pairs = list(pool.map(one, papers))
    return {pid: decision for pid, decision in pairs if decision is not None}


def screening_stage(
    papers: list[ArtifactPaper],
    topic: str,
    include_terms: set[str],
    exclude_terms: set[str],
    *,
    llm_model=None,
    arbiter: Arbiter = pending_arbiter,
    human_threshold: float = 0.80,
    max_workers: int = 4,
) -> ScreeningOutcome:
    deterministic = {
        d.paper_id: d
        for d in ScreeningAgent().run(papers, include_terms, exclude_terms, human_threshold)["decisions"]
    }
    records: list[ScreeningRecord] = []
    pending: list[dict] = []
    details: list[dict] = []
    agree = disagree = llm_errors = 0
    labels_a: list[str] = []
    labels_b: list[str] = []
    # Les appels LLM (lents, indépendants) sont lancés en parallèle ; l'arbitrage humain,
    # lui, reste séquentiel et dans l'ordre des articles.
    llm_results = _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers)
    for paper in papers:
        a = deterministic[paper.id]
        b: LLMScreeningDecision | None = None
        comparison: ComparisonResult | None = None
        if llm_model is not None:
            b = llm_results.get(paper.id)
            if b is None:  # appel réseau/LLM en échec : cas humain, pas un arrêt
                llm_errors += 1
            else:
                comparison = compare_decisions(a, b)
                labels_a.append(a.decision)
                labels_b.append(b.decision)
                agree += comparison.agreement
                disagree += not comparison.agreement
        if comparison is not None:
            needs_human = comparison.needs_human_review
        else:  # pas de B, ou B en erreur : on ne décide jamais automatiquement sur A seul si B était attendu
            needs_human = a.needs_human_review or llm_model is not None
        detail = {
            "paper_id": paper.id,
            "a_decision": a.decision, "a_confidence": a.confidence, "a_reasons": list(a.reasons),
            "b_decision": b.decision if b else None, "b_confidence": b.confidence if b else None,
            "b_reasons": list(b.reasons) if b else [], "b_evidence": (b.evidence or "") if b else "",
            "b_error": llm_model is not None and b is None,
            "agreement": comparison.agreement if comparison else None,
            "escalation_reason": comparison.escalation_reason if comparison else "",
            "needs_human": needs_human, "final_decision": None, "decided_by": "pending",
        }
        details.append(detail)
        if not needs_human:
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=a.decision, decided_by="automatic", reason="; ".join(a.reasons)))
            detail.update(final_decision=a.decision, decided_by="automatic")
            continue
        verdict = arbiter(paper, a, b, comparison)
        if verdict is not None:
            detail.update(final_decision=verdict[0], decided_by="human")
        if verdict is None:
            pending.append(
                {
                    "paper_id": paper.id,
                    "title": paper.title,
                    "deterministic": a.decision,
                    "llm": b.decision if b else None,
                    "reason": comparison.escalation_reason if comparison else "; ".join(a.reasons),
                }
            )
        else:
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=verdict[0], decided_by="human", reason=verdict[1]))
    stats = {
        "screened": len(papers),
        "automatic": sum(r.decided_by == "automatic" for r in records),
        "human": sum(r.decided_by == "human" for r in records),
        "pending": len(pending),
        "included": sum(r.final_decision == "include" for r in records),
        "excluded": sum(r.final_decision == "exclude" for r in records),
        "ab_agreement": agree,
        "ab_disagreement": disagree,
        "ab_kappa": None if (k := cohen_kappa(labels_a, labels_b)) is None else round(k, 3),
        "ab_kappa_n": len(labels_a),
        "llm_errors": llm_errors,
        "llm_used": llm_model is not None,
    }
    return ScreeningOutcome(records, pending, stats, details)


# ---------------------------------------------------------------------------
# Préparation documentaire : papiers retenus → textes intégraux
# ---------------------------------------------------------------------------

Fetcher = Callable[[ArtifactPaper], "list[str] | None"]


PDF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SLRResearchAI/1.0; academic research)",
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
}
PDF_META = re.compile(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)', re.I)


def _try_pdf(client: httpx.Client, url: str) -> list[str] | None:
    """Télécharge `url` ; suit <meta citation_pdf_url> si c'est une page HTML ; None si pas un PDF."""
    response = client.get(url)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        match = PDF_META.search(response.text[:200_000])
        if not match:
            return None
        response = client.get(str(httpx.URL(url).join(match.group(1))))
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            return None
    return extract_pdf_pages(BytesIO(response.content))


def open_access_pdf_urls(client: httpx.Client, doi: str) -> list[str]:
    """Copies PDF en accès ouvert d'un DOI (preprint, arXiv, dépôt…) via OpenAlex.

    Beaucoup d'éditeurs (MDPI, Wiley, BMJ) répondent 403 aux scripts ; le même article a souvent
    une version ouverte ailleurs. Aucun contournement : on n'utilise que les emplacements OA déclarés.
    """
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi or "").strip()
    if not doi:
        return []
    response = client.get(f"https://api.openalex.org/works/doi:{doi}", params={"select": "locations,best_oa_location"})
    if response.status_code != 200:
        return []
    data = response.json()
    candidates = [data.get("best_oa_location") or {}, *(data.get("locations") or [])]
    urls = [loc.get("pdf_url") for loc in candidates if loc.get("is_oa", True) and loc.get("pdf_url")]
    return list(dict.fromkeys(urls))


def http_pdf_fetcher(paper: ArtifactPaper) -> list[str] | None:
    """PDF en accès ouvert → pages (pdf_loader du TD05).

    Ordre : URL du record, puis copies OA du DOI. Un User-Agent est envoyé ; une page HTML est
    suivie via <meta citation_pdf_url>. Lève la dernière erreur HTTP si tout a échoué.
    """
    if not paper.url and not paper.doi:
        return None
    last_error: Exception | None = None
    tried: set[str] = set()
    with httpx.Client(follow_redirects=True, timeout=30, headers=PDF_HEADERS) as client:
        def attempt(url: str):
            nonlocal last_error
            if url in tried:
                return None
            tried.add(url)
            try:
                return _try_pdf(client, url)
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                print(f"[documents] {paper.id}: {type(exc).__name__} sur {url}", file=sys.stderr)
                return None

        if paper.open_access and paper.url:
            pages = attempt(paper.url)
            if pages:
                return pages
        try:
            alternatives = open_access_pdf_urls(client, paper.doi)
        except (httpx.HTTPError, ValueError):
            alternatives = []
        for url in alternatives:
            pages = attempt(url)
            if pages:
                return pages
    if last_error is not None:
        raise last_error
    return None


def pages_fingerprint(pages: list[str]) -> str:
    """Empreinte du texte intégral : détecte un même PDF remonté sous deux identifiants
    (ex. preprint medRxiv et version éditeur, qui pointent vers le même fichier)."""
    return hashlib.sha1(match_key(" ".join(pages))[:20000].encode("utf-8")).hexdigest()


def documents_stage(included: list[ArtifactPaper], fetcher: Fetcher, *, fixture: bool = False):
    records: list[DocumentRecord] = []
    pages: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for paper in included:
        key = f"doc_{paper.id}"
        try:
            got = fetcher(paper)
            failed = False
        except (httpx.HTTPError, ValueError, OSError) as exc:
            print(f"[documents] {paper.id}: échec {type(exc).__name__}: {exc}", file=sys.stderr)
            got, failed = None, True
        if got and (twin := seen.get(pages_fingerprint(got))):
            print(f"[documents] {paper.id}: texte identique à {twin} : doublon écarté", file=sys.stderr)
            records.append(DocumentRecord(paper_id=paper.id, status="duplicate", source_url=paper.url, extracted_pages_key=None))
            continue
        if got:
            pages[key] = got
            seen[pages_fingerprint(got)] = paper.id
            status = "downloaded"
        else:
            status = "unavailable" if failed or paper.open_access else "manual_required"
        records.append(
            DocumentRecord(
                paper_id=paper.id,
                status=status,
                source_url=paper.url,
                extracted_pages_key=key if got else None,
            )
        )
    manifest = DocumentManifest(
        schema_version="1.0",
        origin="DOCUMENT_PREPARATION",
        source_artifact="screening_decisions.json",
        pedagogical_fixture=fixture,
        documents=records,
    )
    return manifest, pages


ABSTRACT_MIN_WORDS = 40


def abstract_fallback_documents(manifest, papers: dict[str, ArtifactPaper], min_words: int = ABSTRACT_MIN_WORDS) -> list[SourceDocument]:
    """Résumés des études retenues dont le texte intégral n'a pas pu être obtenu.

    Les éditeurs qui bloquent les scripts (MDPI, JMIR, Elsevier…) privaient la synthèse de 7 études
    sur 17. Leur résumé, déjà présent dans les résultats de recherche, contient souvent les chiffres
    principaux : on l'utilise comme une page unique, et chaque preuve qui en vient est marquée
    `source="abstract"` dans le rapport.
    """
    def words(title: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2}

    # Une même étude publiée deux fois (preprint téléchargé + article éditeur bloqué) ne doit pas
    # être comptée deux fois : on écarte le résumé si son titre recouvre celui d'un texte intégral.
    fulltext_titles = [words(papers[r.paper_id].title) for r in manifest.documents
                       if r.status == "downloaded" and r.paper_id in papers]
    documents = []
    for record in manifest.documents:
        paper = papers.get(record.paper_id)
        if record.status not in {"unavailable", "manual_required"} or not paper:
            continue
        if len((paper.abstract or "").split()) < min_words:
            continue
        title = words(paper.title)
        if any(len(title & other) / max(1, len(title | other)) >= 0.6 for other in fulltext_titles):
            print(f"[documents] {paper.id}: même étude qu'un texte intégral déjà obtenu : résumé non utilisé", file=sys.stderr)
            continue
        documents.append(SourceDocument(paper_id=paper.id, title=paper.title, pages=[paper.abstract]))
    return documents


# ---------------------------------------------------------------------------
# TD05 + TD06 : RAG agentique par (RQ, document) → preuves vérifiées
# ---------------------------------------------------------------------------

# Découpage pour l'extraction de preuves. Avec 400 caractères (défaut du TD05), la plupart des
# phrases d'article étaient coupées entre deux chunks et leur citation ne pouvait plus être vérifiée.
EVIDENCE_CHUNK_SIZE = 1200
EVIDENCE_CHUNK_OVERLAP = 200
EVIDENCE_TOP_K = 3
# Une citation de moins de N mots (« For each metric… ») n'est pas une preuve exploitable.
MIN_QUOTE_WORDS = 8

FacetProvider = Callable[[str, str], "list[EvidenceFacet]"]


class EvidenceFacetList(BaseModel):
    facets: list[EvidenceFacet] = Field(min_length=1, max_length=4)


def default_facet_provider(rq_id: str, question: str) -> list[EvidenceFacet]:
    """Deux facettes génériques d'extraction SLR, en anglais (corpus anglophone).

    Ce sont des critères de couverture *génériques* : ils ne disent rien de la
    pertinence scientifique. En mode live, le LLM propose des facettes propres à la RQ.
    """
    prefix = rq_id.lower()
    return [
        EvidenceFacet(
            id=f"{prefix}_results",
            label="Résultats rapportés",
            keywords=["recall", "precision", "sensitivity", "accuracy", "f1", "error", "improvement", "reduction"],
            query_hint="reported recall precision accuracy results",
        ),
        EvidenceFacet(
            id=f"{prefix}_practice",
            label="Méthodes, contrôle humain ou limites",
            keywords=["human", "oversight", "limitation", "validation", "prompt", "strategy", "cost", "bias"],
            query_hint="human oversight limitations prompting strategies cost",
        ),
    ]


def renumber_facets(rq_id: str, facets: list[EvidenceFacet]) -> list[EvidenceFacet]:
    """Identifiants de facettes générés par le CODE (`rq1_f1`, `rq1_f2`…), jamais par le LLM :
    sinon `rq2_r1` et `rq2_f1` coexistent et la couverture / le replanning comparent des noms différents."""
    return [facet.model_copy(update={"id": f"{rq_id.lower()}_f{i}"}) for i, facet in enumerate(facets, 1)]


def build_llm_facet_provider(model) -> FacetProvider:
    structured = model.with_structured_output(EvidenceFacetList)

    def provide(rq_id: str, question: str) -> list[EvidenceFacet]:
        prompt = (
            "Pour extraire des preuves d'articles scientifiques ANGLAIS, propose 2 à 4 "
            "facettes à couvrir pour répondre à la question. Chaque facette : id snake_case "
            f"préfixé par '{rq_id.lower()}_', label, mots-clés anglais, requête conseillée en anglais.\n"
            f"Question : {question}"
        )
        try:
            facets = EvidenceFacetList.model_validate(structured.invoke(prompt)).facets
        except ValueError:
            return default_facet_provider(rq_id, question)
        return renumber_facets(rq_id, facets)

    return provide


def hybrid_decider(llm_decider: Callable[[AdaptiveRAGState], RetrievalAction]):
    """Le programme lance la 1re recherche lexicale ; le LLM décide ensuite (TD06)."""

    def decide(state: AdaptiveRAGState) -> RetrievalAction:
        if state.iteration == 0:
            return controlled_decider(state)
        try:
            return llm_decider(state)
        except ValueError:
            return controlled_decider(state)

    return decide


@dataclass
class EvidenceOutcome:
    items: list[EvidenceItem]
    rejected: list[dict]
    traces: list[dict]
    facets_by_rq: dict[str, list[EvidenceFacet]]
    errors: list[dict] = field(default_factory=list)  # échecs isolés (facettes, couples) ; le stage continue


CONTEXT_BLOCK = re.compile(r"\[PAPER (?P<paper>[^\]]+)\] \[CHUNK (?P<chunk>[^\]]+)\] \[PAGE (?P<page>\d+)\]\n", re.S)


def grounded_extractor(extractor):
    """Corrige la PROVENANCE d'une preuve proposée par le LLM, jamais son contenu.

    Un petit modèle recopie mal `chunk_id` / `page` (« Chunk inconnu dans le contexte » rejetait
    15 preuves sur 15). On retrouve donc le chunk qui contient réellement la citation et on
    réécrit paper_id / chunk_id / page depuis le contexte. Si la citation n'apparaît dans AUCUN
    chunk du contexte, la proposition est laissée telle quelle et la vérification la rejette.
    """

    def ground(proposal, context: str):
        quote = match_key(proposal.supporting_quote)
        if not quote:
            return proposal
        marks = list(CONTEXT_BLOCK.finditer(context))
        for i, mark in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(context)
            if quote in match_key(context[mark.end():end]):
                return proposal.model_copy(
                    update={"paper_id": mark["paper"], "chunk_id": mark["chunk"], "page": int(mark["page"])}
                )
        return proposal

    def extract(question: str, context: str):
        result = extractor(question, context)
        if isinstance(result, (list, tuple)):
            return [ground(proposal, context) for proposal in result]
        return ground(result, context)

    return extract


def rq_retrieval_queries(questions, query_plan: QueryPlan | None = None, concepts: dict | None = None) -> dict[str, list[str]]:
    """Requêtes de retrieval en anglais pour chaque RQ, quelle que soit la langue de la RQ.

    Le corpus est anglais, alors qu'une RQ peut être rédigée en français. Le plan de requêtes contient
    déjà, pour chaque RQ, des concepts aux termes anglais : on en fait deux requêtes (concepts essentiels,
    puis les autres). Sans plan (repli historique), les termes anglais dérivés du sujet servent à toutes
    les RQ. La RQ elle-même reste la première requête de l'agent : rien n'est perdu si elle est en anglais.
    """
    queries: dict[str, list[str]] = {}
    if query_plan is not None:
        for rq_plan in query_plan.rq_plans:
            essential = [c for c in rq_plan.concepts if c.role.value == "essential"]
            others = [c for c in rq_plan.concepts if c.role.value != "essential"]
            queries[rq_plan.rq_id] = [
                " ".join(dict.fromkeys(term for c in group for term in [c.label, *c.terms, *c.specialized_terms]))
                for group in (essential, others) if group
            ]
    elif concepts:
        shared = " ".join(dict.fromkeys(term for terms in concepts.values() for term in terms))
        queries = {q.identifier: [shared] for q in questions} if shared else {}
    return queries


def evidence_tools(embeddings, extra_queries: list[str] | None = None, retrieval: RetrievalConfig | None = None,
                   rerank_query: str | None = None) -> dict:
    """Outils de retrieval du RAG agentique (mêmes noms que le TD06, `lexical` et `semantic`).

    - `lexical` (1re recherche) : BM25 (mots vides FR/EN retirés, accents neutralisés, racinisation
      légère) sur la requête de l'agent complétée par `extra_queries` (termes anglais du plan, requêtes
      des facettes), classements fusionnés par RRF. Avec `retrieval.hybrid`, les classements DENSES des
      mêmes requêtes entrent dans la même fusion (recherche hybride ; le nom TD06 est conservé) ;
    - `semantic` : embeddings injectés (denses si disponibles, sinon hachage) sur la requête ciblée ;
    - `retrieval.reranker` / `retrieval.mmr_lambda` : reranking cross-encoder (avec `rerank_query`, la RQ)
      puis diversité, appliqués aux deux outils.
    Score pondéré par la section du chunk ; ramené à [0, 1] pour que la fusion des cycles soit cohérente.
    """
    extra = list(extra_queries or [])
    config = retrieval or RetrievalConfig()
    dense = bool(getattr(embeddings, "dense", False))

    def lexical(chunks, query, k):
        return configured_retrieve(chunks, [query, *extra], k, embeddings=embeddings, config=config,
                                   weights=section_weights(chunks), rerank_query=rerank_query or query,
                                   use_dense=config.hybrid and dense)

    def semantic(chunks, query, k):
        if not dense and config.reranker is None and config.mmr_lambda is None:
            return embedding_retrieve(chunks, query, embeddings, k, section_weights(chunks))
        return configured_retrieve(chunks, [query], k, embeddings=embeddings, config=config,
                                   weights=section_weights(chunks), rerank_query=rerank_query or query,
                                   use_bm25=not dense, use_dense=dense)

    return {"lexical": lexical, "semantic": semantic}


def document_chunks(doc, chunk_size: int = EVIDENCE_CHUNK_SIZE, chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP) -> list:
    """Texte d'un document → chunks du RAG (aussi utilisé par le banc d'évaluation).

    En-têtes de page et bibliographie retirés AVANT le découpage : sinon le retrieval remontait
    des listes de références et le modèle citait le titre d'un autre article."""
    pages = prepare_pages_for_evidence(doc.pages)
    # Fenêtres de phrases entières (rag/chunking.py) : plus aucune phrase coupée entre deux chunks.
    return chunk_sentences(doc.paper_id, pages, max_chars=chunk_size, overlap_chars=chunk_overlap)


MAX_EVIDENCE_PER_PAIR = 2  # live : jusqu'à 2 phrases par couple (RQ, étude), choisies en UN appel LLM


def _as_proposals(result) -> list[ProposedEvidence]:
    """L'extracteur renvoie une proposition (TD05) ou une liste (plusieurs phrases choisies en un appel)."""
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _rejection(rq_id: str, paper_id: str, status: str, reason: str, chunk_id: str, quote: str = "") -> dict:
    return {"rq_id": rq_id, "paper_id": paper_id, "status": status, "reason": reason,
            "chunk_id": chunk_id, "quote": quote[:400]}


def extract_pair_evidence(
    rq_id: str, paper_id: str, question: str, selected_chunks: list[dict], extractor, *,
    min_quote_words: int = MIN_QUOTE_WORDS, max_evidence: int = 1, used_quotes: dict[str, str] | None = None,
    hidden_quotes: set[str] | None = None, review_policy=None,
) -> tuple[list, list[dict]]:
    """Extraction + vérification pour un couple (RQ, étude) → (preuves vérifiées, propositions écartées).

    - `hidden_quotes` (clés `match_key`) : phrases retirées du contexte montré au modèle (réparation
      demandée par le contrôle qualité : on cherche une AUTRE phrase). La vérification, elle, se fait
      toujours sur les chunks d'origine.
    - `used_quotes` : phrases déjà retenues pour une autre RQ. Si le couple a d'autres preuves vérifiées,
      la phrase réutilisée est écartée (statut `duplicate`) ; sinon UNE phrase partagée est gardée :
      une même phrase peut répondre à deux RQ.
    - Citation presque exacte (`human_review`) : la phrase EXACTE la plus proche de la source est retrouvée.
      `review_policy` (humain dans la boucle) peut la trancher sans redemander (décision humaine mémorisée,
      ou RAG fiable sur ce type de cas) ; sinon le cas part dans la file de validation humaine.
    """
    context = build_context(_without_sentences(selected_chunks, hidden_quotes) if hidden_quotes else selected_chunks)
    proposals = [p for p in _as_proposals(extractor(question, context)) if p.supporting_quote.strip()]
    first_chunk = selected_chunks[0]["chunk_id"]
    if not proposals:
        # Le modèle a jugé qu'aucune phrase ne répond : c'est une ABSTENTION légitime,
        # pas un échec de vérification. On la compte à part.
        return [], [_rejection(rq_id, paper_id, "no_evidence",
                               "Aucune phrase pertinente dans les passages retrouvés (abstention du modèle).", first_chunk)]
    verified_list, refused = [], []
    seen: set[str] = set()
    for proposal in proposals:
        verified = verify_evidence(proposal, selected_chunks)
        key = match_key(verified.supporting_quote)
        if key in seen:
            continue
        seen.add(key)
        if verified.status == "human_review":
            sentence, similarity = closest_sentence(verified.supporting_quote, selected_chunks, verified.chunk_id)
            decision, by = review_policy.near_quote(question, sentence, similarity) if review_policy and sentence else (None, "")
            if decision == "accept":
                chunk = next((c for c in selected_chunks if match_key(sentence) in match_key(c["text"])), None)
                verified_list.append(verified.model_copy(update={
                    "supporting_quote": sentence, "status": "verified",
                    "chunk_id": chunk["chunk_id"] if chunk else verified.chunk_id, "page": chunk["page"] if chunk else verified.page,
                    "verification_reason": f"Citation presque exacte acceptée ({by}) : phrase exacte de la source."}))
                continue
            entry = _rejection(rq_id, paper_id, "rejected" if decision == "reject" else "human_review",
                               f"Citation presque exacte rejetée ({by})." if decision == "reject" else verified.verification_reason,
                               verified.chunk_id, verified.supporting_quote)
            refused.append({**entry, "source_sentence": sentence, "similarity": round(similarity, 3), "page": verified.page})
        elif verified.status != "verified":
            refused.append(_rejection(rq_id, paper_id, verified.status, verified.verification_reason,
                                      verified.chunk_id, verified.supporting_quote))
        elif len(verified.supporting_quote.split()) < min_quote_words:
            refused.append(_rejection(rq_id, paper_id, "rejected",
                                      f"Citation trop courte (< {min_quote_words} mots) pour constituer une preuve.",
                                      verified.chunk_id, verified.supporting_quote))
        else:
            verified_list.append(verified)
    used = used_quotes or {}
    fresh = [v for v in verified_list if used.get(match_key(v.supporting_quote), rq_id) == rq_id]
    kept = fresh[:max_evidence] if fresh else verified_list[:1]  # une seule phrase partagée, au plus
    for v in verified_list:
        if v not in kept and v not in fresh:
            refused.append(_rejection(rq_id, paper_id, "duplicate",
                                      f"Phrase déjà retenue pour {used[match_key(v.supporting_quote)]} ; une autre preuve est disponible.",
                                      v.chunk_id, v.supporting_quote))
    return kept, refused


def closest_sentence(quote: str, chunks: list[dict], chunk_id: str = "") -> tuple[str, float]:
    """Phrase EXACTE de la source la plus proche d'une citation presque exacte, et sa similarité (0-1)."""
    pool = [c for c in chunks if c["chunk_id"] == chunk_id] or chunks
    target = match_key(quote)
    best, score = "", 0.0
    for chunk in pool:
        for sentence in split_sentences(chunk["text"]):
            ratio = partial_ratio(target, match_key(sentence))
            if ratio > score:
                best, score = sentence, ratio
    return best, score


def _without_sentences(chunks: list[dict], hidden: set[str]) -> list[dict]:
    """Copie des chunks sans les phrases dont la clé contient une citation masquée."""
    result = []
    for chunk in chunks:
        sentences = [s for s in split_sentences(chunk["text"]) if not any(h and h in match_key(s) for h in hidden)]
        if sentences:
            result.append({**chunk, "text": " ".join(sentences)})
    return result or chunks


def to_evidence_item(evidence_id: str, rq, doc, verified, facets, *, paper_urls=None, paper_years=None,
                     abstract_only=None) -> EvidenceItem:
    return EvidenceItem(
        id=evidence_id,
        rq_id=rq.identifier,
        paper_id=doc.paper_id,
        research_question=rq.question,
        paper_title=doc.title,
        # Un petit modèle peut répondre « 1 » : on garde alors la citation exacte.
        finding=verified.answer if len(verified.answer.split()) >= 4 else verified.supporting_quote,
        text=verified.supporting_quote,
        year=(paper_years or {}).get(doc.paper_id) or 0,
        source="abstract" if doc.paper_id in (abstract_only or set()) else "fulltext",
        source_url=(paper_urls or {}).get(doc.paper_id, ""),
        # Facettes couvertes par la CITATION, pas par l'ensemble des chunks récupérés :
        # sinon une phrase sur la charge de travail « couvrait » aussi la précision.
        facets=evaluate_facets([{"text": verified.supporting_quote}], facets)[0],
        page=verified.page,
    )


def evidence_stage(
    documents: list[SourceDocument],
    questions,
    *,
    embeddings,
    extractor,
    facet_provider: FacetProvider = default_facet_provider,
    decider=controlled_decider,
    paper_urls: dict[str, str] | None = None,
    paper_years: dict[str, int | None] | None = None,
    abstract_only: set[str] | None = None,
    k: int = EVIDENCE_TOP_K,
    max_iterations: int = 2,
    memory_limit: int = 4,
    chunk_size: int = EVIDENCE_CHUNK_SIZE,
    chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP,
    min_quote_words: int = MIN_QUOTE_WORDS,
    retrieval_queries: dict[str, list[str]] | None = None,
    max_evidence_per_pair: int = 1,
    retrieval: RetrievalConfig | None = None,
    review_policy=None,
    failures: FailureLog | None = None,
) -> EvidenceOutcome:
    """Preuves vérifiées pour chaque couple (RQ, étude).

    Chaque couple est une unité de travail isolée : un échec (LLM, réseau, quota) après les nouvelles
    tentatives marque le couple `error` sans perdre les autres. Après plusieurs échecs d'affilée, le
    disjoncteur de `failures` s'ouvre et les couples restants sont marqués `skipped` (non tentés).
    Un fournisseur de facettes en échec bascule sur les facettes génériques.
    """
    failures = failures if failures is not None else FailureLog()
    used_quotes: dict[str, str] = {}  # clé de citation -> RQ qui l'a retenue la première
    items: list[EvidenceItem] = []
    rejected: list[dict] = []
    traces: list[dict] = []
    facets_by_rq: dict[str, list[EvidenceFacet]] = {}
    total = len(list(questions)) * len(documents)
    done = 0
    for rq in questions:
        try:
            facets = facet_provider(rq.identifier, rq.question)
        except Exception as exc:  # noqa: BLE001 - repli local : facettes génériques
            failures.record("facets", exc, counts=False, rq_id=rq.identifier)
            facets = default_facet_provider(rq.identifier, rq.question)
        facets_by_rq[rq.identifier] = facets
        # Requêtes complémentaires : termes anglais du plan + requête conseillée de chaque facette.
        extra = [*(retrieval_queries or {}).get(rq.identifier, []), *(f.query_hint for f in facets)]
        tools = evidence_tools(embeddings, extra, retrieval, rerank_query=rq.question)
        for doc in documents:
            done += 1
            print(f"[preuves] {done}/{total} : {rq.identifier} × {doc.paper_id}", file=sys.stderr, flush=True)
            chunks = document_chunks(doc, chunk_size, chunk_overlap)
            if not chunks:
                continue
            # Trace du couple, lue par le rapport et l'interface (suivi du RAG : sélection, rejets, causes).
            trace = {
                "rq_id": rq.identifier,
                "paper_id": doc.paper_id,
                "source": "abstract" if doc.paper_id in (abstract_only or set()) else "fulltext",
                "chunks_total": len(chunks),
                "retrieval_calls": 0,
                "proposals": 0, "evidence_ids": [], "outcome": "no_passage",
            }
            traces.append(trace)
            if failures.tripped:
                trace.update(outcome="skipped", error="Non tenté : erreurs répétées sur les couples précédents.")
                continue
            try:
                state = run_adaptive_retrieval(
                    rq.question, facets, chunks, tools, decider, k=k,
                    max_iterations=max_iterations, memory_limit=memory_limit,
                )
                trace.update({
                    "status": state.status,
                    "retrieval_calls": state.retrieval_calls,
                    "searches": [{"tool": e.tool, "query": e.query[:200], "found": e.found} for e in state.trace],
                    "covered_facets": state.covered_facets,
                    "missing_facets": state.missing_facets,
                    "selected": [{"chunk_id": c["chunk_id"], "page": c["page"], "section": c.get("section", ""),
                                  "score": round(c.get("retrieval_score", 0.0), 3)} for c in state.selected_chunks],
                })
                if not state.selected_chunks:
                    failures.success()
                    continue
                kept, refused = extract_pair_evidence(
                    rq.identifier, doc.paper_id, rq.question, state.selected_chunks, extractor,
                    min_quote_words=min_quote_words, max_evidence=max_evidence_per_pair, used_quotes=used_quotes,
                    review_policy=review_policy,
                )
            except Exception as exc:  # noqa: BLE001 - échec isolé au couple : les autres continuent
                entry = failures.record("evidence", exc, rq_id=rq.identifier, paper_id=doc.paper_id)
                trace.update(outcome="error", error=entry["error"])
                continue
            failures.success()
            rejected += refused
            sections = {c["chunk_id"]: c.get("section", "") for c in state.selected_chunks}
            for verified in kept:
                used_quotes.setdefault(match_key(verified.supporting_quote), rq.identifier)
                items.append(
                    to_evidence_item(f"E{len(items) + 1}", rq, doc, verified, facets, paper_urls=paper_urls,
                                     paper_years=paper_years, abstract_only=abstract_only)
                )
                trace["evidence_ids"].append(items[-1].id)
                trace.setdefault("evidence_sections", []).append(sections.get(verified.chunk_id, ""))
            trace["proposals"] = len(kept) + sum(r["status"] != "no_evidence" for r in refused)
            trace["outcome"] = ("evidence" if kept else "abstained" if any(r["status"] == "no_evidence" for r in refused)
                                else "rejected")
            trace["causes"] = [{"status": r["status"], "reason": r["reason"]} for r in refused]
    return EvidenceOutcome(items, rejected, traces, facets_by_rq, failures.entries)


def make_evidence_repairer(
    documents: list[SourceDocument],
    questions,
    evidence: list[EvidenceItem],
    *,
    embeddings,
    extractor,
    facets_by_rq: dict[str, list[EvidenceFacet]],
    decider=controlled_decider,
    retrieval_queries: dict[str, list[str]] | None = None,
    paper_urls: dict[str, str] | None = None,
    paper_years: dict[str, int | None] | None = None,
    abstract_only: set[str] | None = None,
    k: int = EVIDENCE_TOP_K,
    max_iterations: int = 2,
    memory_limit: int = 4,
    chunk_size: int = EVIDENCE_CHUNK_SIZE,
    chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP,
    min_quote_words: int = MIN_QUOTE_WORDS,
    retrieval: RetrievalConfig | None = None,
) -> Callable[[dict], EvidenceItem | None]:
    """Réparation `quality→rag` : une NOUVELLE recherche pour une affirmation que Quality juge non soutenue.

    Même étude, même RQ, contexte élargi (k et mémoire doublés) ; les phrases déjà retenues pour ce couple
    sont masquées dans le contexte montré au modèle, qui doit donc en proposer une autre. La nouvelle
    citation passe par la même vérification mot pour mot. Un appel d'extraction par affirmation signalée.
    """
    documents_by_id = {doc.paper_id: doc for doc in documents}
    questions_by_id = {q.identifier: q for q in questions}
    evidence_by_id = {item.id: item for item in evidence}

    def repair(claim: dict) -> EvidenceItem | None:
        old = [evidence_by_id[eid] for eid in claim.get("evidence_ids", []) if eid in evidence_by_id]
        rq = questions_by_id.get(claim.get("rq_id", ""))
        if not old or rq is None or (doc := documents_by_id.get(old[0].paper_id)) is None:
            return None
        chunks = document_chunks(doc, chunk_size, chunk_overlap)
        if not chunks:
            return None
        facets = facets_by_rq.get(rq.identifier, [])
        extra = [*(retrieval_queries or {}).get(rq.identifier, []), *(f.query_hint for f in facets)]
        state = run_adaptive_retrieval(
            rq.question, facets, chunks, evidence_tools(embeddings, extra, retrieval, rerank_query=rq.question), decider,
            k=2 * k, max_iterations=max_iterations, memory_limit=2 * memory_limit,
        )
        if not state.selected_chunks:
            return None
        hidden = {match_key(item.text) for item in evidence
                  if item.paper_id == doc.paper_id and item.rq_id == rq.identifier}
        hidden |= {match_key(item.text) for item in old}
        kept, _ = extract_pair_evidence(
            rq.identifier, doc.paper_id, rq.question, state.selected_chunks, extractor,
            min_quote_words=min_quote_words, max_evidence=1, hidden_quotes=hidden,
        )
        kept = [v for v in kept if match_key(v.supporting_quote) not in hidden]
        if not kept:
            return None
        return to_evidence_item("E0", rq, doc, kept[0], facets, paper_urls=paper_urls,
                                paper_years=paper_years, abstract_only=abstract_only)

    return repair


# ---------------------------------------------------------------------------
# TD07 : Plan-and-Execute → note de synthèse
# ---------------------------------------------------------------------------


def rag_payload(outcome: EvidenceOutcome) -> dict:
    """Preuves, rejets et traces au format de `slr_evidence.json` (lu par le rapport et l'interface)."""
    return {"evidence": [e.model_dump() for e in outcome.items], "rejected": outcome.rejected, "traces": outcome.traces,
            "errors": outcome.errors}


def make_rule_based_planner(facets_by_rq: dict[str, list[EvidenceFacet]]):
    """Planner déterministe générique (remplace controlled_planner, lié à E1..E8)."""

    def planner(strategy: str, objective: str, evidence: list[EvidenceItem]) -> PlanCandidate:
        rqs = sorted({item.rq_id for item in evidence})
        preferred = [rq for rq in STRATEGY_RQ_ORDER[strategy] if rq in rqs]
        order = preferred + [rq for rq in rqs if rq not in preferred]
        steps: list[PlanStep] = []
        for index, rq in enumerate(order):
            items = [item for item in evidence if item.rq_id == rq]
            wanted = [f.id for f in facets_by_rq.get(rq, [])] or sorted({f for item in items for f in item.facets})
            if strategy == "tot":
                depends = [] if index < 2 else [steps[0].id, steps[1].id]
            else:
                depends = [steps[-1].id] if steps else []
            steps.append(
                PlanStep(
                    id=f"S{index + 1}",
                    rq_id=rq,
                    objective=f"Synthétiser les preuves vérifiées pour {rq}.",
                    evidence_ids=[item.id for item in items],
                    required_facets=wanted or ["any"],
                    depends_on=depends,
                )
            )
        return PlanCandidate(
            strategy=strategy,
            objective=objective,
            steps=steps,
            reasoning_summary=[f"Ordre {strategy} : {' → '.join(order)}"],
            explored_alternatives=["organisation par RQ", "par étude", "par risque"] if strategy == "tot" else [],
            llm_calls=0,
        )

    return planner


def resilient_planner(llm_planner, fallback_planner, on_fallback: Callable[[str, Exception], None] | None = None):
    """Un plan LLM inutilisable (même après réparation des dépendances) ne doit pas faire échouer toute l'analyse :
    la stratégie concernée bascule sur le planificateur à règles, et le repli est signalé."""

    def planner(strategy: str, objective: str, evidence: list[EvidenceItem]) -> PlanCandidate:
        try:
            return llm_planner(strategy, objective, evidence)
        except Exception as exc:  # noqa: BLE001 - plan invalide, sortie structurée refusée, quota…
            if on_fallback:
                on_fallback(strategy, exc)
            return fallback_planner(strategy, objective, evidence)

    return planner


def limitation_replanner(plan: PlanCandidate, failed_step: PlanStep, available_facets: set[str]) -> PlanCandidate:
    """Replanning générique : on n'invente aucune preuve, on explicite la limite."""
    revised = []
    for step in plan.steps:
        if step.id != failed_step.id:
            revised.append(step)
            continue
        supported = [facet for facet in step.required_facets if facet in available_facets]
        revised.append(
            step.model_copy(
                update={
                    "objective": f"Synthétiser ce que les preuves étayent pour {step.rq_id} et signaler explicitement les aspects non couverts.",
                    "required_facets": supported or step.required_facets[:1],
                    "mode": "limitation",
                }
            )
        )
    return plan.model_copy(update={"steps": revised})


@dataclass
class SynthesisOutcome:
    comparisons: list[dict]
    chosen_strategy: str
    classic: ExecutionResult
    adaptive: ExecutionResult


def synthesis_stage(evidence, planner, replanner, objective: str, max_revisions: int | None = None) -> SynthesisOutcome:
    required = {item.rq_id for item in evidence}
    comparisons = compare_planning_strategies(planner, objective, evidence, required)
    valid = [c for c in comparisons if c["metrics"].valid]
    if not valid:
        raise ValueError("Aucun plan valide : " + "; ".join(e for c in comparisons for e in c["metrics"].errors))
    best = max(valid, key=lambda c: (c["metrics"].rq_coverage, c["metrics"].consistency, c["metrics"].section_coverage))
    plan = best["plan"]
    # une étape peut être révisée une fois : budget = (échec + reprise) par étape + marge
    max_revisions = len(plan.steps) if max_revisions is None else max_revisions
    budget = 2 * len(plan.steps) + 2
    classic = run_classic(plan, evidence, required, max_retries=1, max_actions=budget)
    adaptive = run_with_replanning(plan, evidence, required, replanner, max_revisions=max_revisions, max_actions=budget)
    return SynthesisOutcome(comparisons, best["strategy"], classic, adaptive)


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


@dataclass
class SLRConfig:
    topic: str
    workdir: Path
    include_terms: set[str] = field(default_factory=lambda: {"slr", "screening", "systematic review"})
    exclude_terms: set[str] = field(default_factory=lambda: {"medicine", "clinical trial"})
    max_search_steps: int = 9
    objective: str = "Produire une note de synthèse couvrant chaque question de recherche."
    auto_terms: bool = False  # termes d'inclusion du filtre à règles dérivés du sujet (en plus de ceux fournis)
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
    run.questions, run.question_status, run.repair_attempts = outcome.questions, outcome.status, outcome.repair_attempts
    run.log("TD01-02 questions", outcome.status, repair_attempts=outcome.repair_attempts)
    concepts = components.concepts
    query_plan = None
    if concepts is None and components.derive_concepts:
        emit("agent_detail", agent="framing", detail="Construction des requêtes par question de recherche")
        try:
            query_plan = build_query_plan(components.query_model or components.model, run.topic, outcome.questions)
            concepts = plan_screening_terms(query_plan)
        except (QueryPlanningError, ValueError) as exc:  # repli : stratégie historique, le pipeline continue
            emit("agent_detail", agent="framing", detail=f"Plan de requêtes par RQ indisponible ({exc}) ; requêtes historiques")
            concepts = derive_concepts(components.model, run.topic, outcome.questions)  # appel LLM du seul repli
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
        llm_model=components.screening_model, arbiter=components.arbiter,
    )
    _write_json(
        sc.artifacts / "screening_decisions.json",
        ScreeningArtifact(schema_version="1.0", origin="TD04", source_artifact="search_results.json", decisions=screening.records),
    )
    _write_json(sc.artifacts / "human_review_queue.json", screening.pending)
    _write_json(sc.artifacts / "screening_details.json", screening.details)
    _set_screening(run, screening)
    run.log("TD04 screening", "done", **screening.stats)
    emit("agent_done", agent="screening", status="done" if run.included_ids else "halted",
         summary=f"{len(run.included_ids)} retenus · {screening.stats['excluded']} exclus · {screening.stats['pending']} à valider")
    save_checkpoint(sc.artifacts, run, "screening", {"stats": screening.stats})
    return None if run.included_ids else "TD04 screening"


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


def run_documents(run: RunState, sc: StageContext) -> str | None:
    emit = sc.emit
    emit("agent_start", agent="documents", detail=f"Récupération de {len(run.included_ids)} textes intégraux")
    by_id = run.papers_by_id
    reused: list[str] = []
    fetcher = reusing_fetcher(sc.components.fetcher, run.reusable_pages, reused) if run.reusable_pages else sc.components.fetcher
    manifest, pages = documents_stage([by_id[i] for i in run.included_ids], fetcher, fixture=sc.components.fixture)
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
    save_checkpoint(sc.artifacts, run, "documents")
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
    )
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


def run_synthesis(run: RunState, sc: StageContext) -> str | None:
    """Synthèse (TD07) puis contrôle qualité avec réparations routées (TD08)."""
    components, emit, evid, flow = sc.components, sc.emit, run.evidence, run.flow
    emit("agent_start", agent="synthesis", detail="Planification puis rédaction de la synthèse")
    covered_rqs = {e.rq_id for e in evid.items}
    rule_planner = make_rule_based_planner(evid.facets_by_rq)
    fallbacks: list[str] = []
    if components.use_llm_planner and {"RQ1", "RQ2", "RQ3"} <= covered_rqs:
        def note_fallback(strategy: str, exc: Exception) -> None:
            fallbacks.append(strategy)
            emit("agent_detail", agent="synthesis", detail=f"Plan « {strategy} » du modèle invalide : plan à règles utilisé")

        planner = resilient_planner(build_llm_planner(components.model), rule_planner, note_fallback)
    else:
        planner = rule_planner
    synthesis = synthesis_stage(evid.items, planner, limitation_replanner, sc.config.objective)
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
    for stage in STAGE_ORDER[start:]:
        if (halted := STAGE_RUNNERS[stage](run, sc)) is not None:
            break
    return _finish(run, config, components, artifacts, emit, halted)


def _finish(run: RunState, config: SLRConfig, components: SLRComponents, artifacts: Path, emit: Emit,
            halted_at: str | None) -> SLRResult:
    run.halted_at = halted_at
    _write_exports(run, config.workdir)
    synthesis = run.synthesis if halted_at is None else None
    evidence = run.final_evidence if halted_at is None else []
    report = build_slr_report(run, synthesis, evidence)
    report_path = config.workdir / "slr_report.md"
    report_path.write_text(report, encoding="utf-8")
    emit("run_done", halted_at=halted_at)
    _write_json(artifacts / "slr_run.json", {
        "topic": config.topic, "mode": components.mode, "halted_at": halted_at, "flow": run.flow, "stages": run.stages,
        "provenance": {
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "llm": getattr(components.model, "model", None) or getattr(components.model, "model_name", None) or type(components.model).__name__,
            "chunk_size": components.chunk_size, "chunk_overlap": components.chunk_overlap,
            "min_quote_words": components.min_quote_words, "top_k": components.top_k,
            "embeddings": getattr(components.embeddings, "model_name", type(components.embeddings).__name__),
            "retrieval": (components.retrieval or RetrievalConfig()).label, "evidence_memory": components.evidence_memory,
            "resumed": run.resumed,
        },
    })
    return SLRResult(
        status="halted" if halted_at else "completed",
        halted_at=halted_at, flow=run.flow, stages=run.stages, report_path=report_path, report=report,
        questions=run.questions, included_ids=run.included_ids, evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Rapport final
# ---------------------------------------------------------------------------


def _demote(markdown: str, levels: int = 1) -> str:
    return "\n".join(("#" * levels + line) if line.startswith("#") else line for line in markdown.splitlines())


def build_slr_report(run: RunState, synthesis, evidence: list[EvidenceItem]) -> str:
    flow = run.flow
    lines = [f"# Revue de littérature : {run.topic}", ""]
    if run.mode == "offline":
        lines += ["> Jeu de données de test rejoué sans LLM ni réseau : ce rapport vérifie le fonctionnement de la chaîne, pas des résultats réels.", ""]
    if run.halted_at:
        lines += [f"> ⚠️ **Pipeline interrompu à l'étape : {run.halted_at}.** Les sections suivantes sont absentes ou partielles.", ""]
    if run.resumed:
        stage = run.resumed["stage"]
        reused = ", ".join(STAGE_LABELS[s] for s in STAGE_ORDER[:STAGE_ORDER.index(stage)])
        lines += [f"> Analyse reprise à l'étape « {STAGE_LABELS[stage]} » du run `{run.resumed['source']}` : "
                  f"{reused} repris tels quels (même corpus), la suite a été recalculée.", ""]

    lines += ["## 1. Questions de recherche", ""]
    for q in run.questions:
        lines.append(f"- **{q.identifier}** — {q.question}")
    if run.question_status:
        lines += ["", f"Statut du contrôle de forme : `{run.question_status}`."]

    plan = run.plan
    if plan:
        lines += ["", "## 2. Stratégie de recherche", ""]
        if len(set(plan.queries.values())) == 1:
            lines.append(f"- {', '.join(f'`{e}`' for e in plan.queries)} (même requête) : `{next(iter(plan.queries.values()))}`")
        else:
            for engine, query in plan.queries.items():
                lines.append(f"- `{engine}` : `{query}`")
        if plan.query_plan:
            lines += ["", f"Requêtes dédiées aux questions de recherche (`{RQ_ENGINE}`) :", ""]
            lines += [f"- {q.query_id} : `{q.boolean_query}`" for q in select_rq_queries(plan.query_plan)]
        search = run.search
        if search:
            lines += ["", f"Sources interrogées : {', '.join(search.search.sources_attempted)} ; arrêt : `{search.search.stop_reason}`."]
            if search.note:
                lines.append(f"{search.note}")
        elif run.search_errors:
            lines += ["", "Aucun article collecté. Erreurs : " + "; ".join(run.search_errors)]

    if "identified" in flow:
        lines += ["", "## 3. Sélection des études", "", "| Étape | Nombre |", "|---|---:|"]
        rows = [
            ("Enregistrements identifiés (avant déduplication)", flow.get("identified")),
            ("Après déduplication", flow.get("after_dedup")),
            ("Criblés sur titre/résumé", flow.get("screened")),
            ("Exclus", flow.get("excluded")),
            ("En attente d'arbitrage humain (non inclus)", flow.get("pending_human")),
            ("Retenus pour texte intégral", flow.get("included")),
            ("Textes intégraux obtenus", flow.get("fulltext_retrieved")),
            ("Textes intégraux en doublon (même PDF sous deux identifiants)", flow.get("fulltext_duplicate") or None),
            ("Textes intégraux indisponibles", flow.get("fulltext_unavailable")),
            ("… dont exploités via leur seul résumé", flow.get("abstract_only")),
            ("Preuves vérifiées", flow.get("evidence_verified")),
            ("Preuves rejetées par la vérification", flow.get("evidence_rejected")),
            ("Couples (RQ, étude) sans phrase pertinente (abstention)", flow.get("evidence_abstained")),
            ("Phrases déjà retenues pour une autre RQ (écartées)", flow.get("evidence_duplicates") or None),
            ("Couples (RQ, étude) en erreur d'appel (LLM / réseau)", flow.get("evidence_errors") or None),
            ("Couples (RQ, étude) non tentés après erreurs répétées", flow.get("evidence_skipped") or None),
            ("Preuves de remplacement trouvées par le contrôle qualité (nouvelle recherche)", flow.get("evidence_repaired")),
        ]
        lines += [f"| {label} | {value} |" for label, value in rows if value is not None]
        if run.prisma:
            lines += ["", f"![Diagramme de flux PRISMA 2020]({run.prisma})"]
        screening = run.screening
        if screening:
            s = screening.stats
            lines += ["", f"Décisions automatiques : {s['automatic']} ; humaines : {s['human']} ; en attente : {s['pending']}."]
            if s["llm_used"]:
                lines.append(f"Filtre à règles et analyse LLM d'accord sur {s['ab_agreement']} article(s), en désaccord sur {s['ab_disagreement']} ; échecs d'appel LLM : {s['llm_errors']}.")
            else:
                lines.append("L'analyse LLM n'a pas été exécutée : seuls le filtre à règles et la validation humaine ont décidé.")
            if screening.pending:
                lines += ["", "Cas en attente (voir `artifacts/human_review_queue.json`) : " + ", ".join(p["paper_id"] for p in screening.pending) + "."]

    if evidence:
        lines += ["", "## 4. Extraction des preuves", "", "| Preuve | RQ | Étude | Année | Source | Facettes couvertes |", "|---|---|---|---:|---|---|"]
        for item in evidence:
            where = "résumé" if item.source == "abstract" else f"p. {item.page}"
            lines.append(f"| {item.id} | {item.rq_id} | {item.paper_title} (`{item.paper_id}`) | {item.year or '—'} | {where} | {', '.join(item.facets) or '—'} |")
        if any(item.source == "abstract" for item in evidence):
            lines += ["", "Les preuves marquées « résumé » viennent du seul résumé : texte intégral non accessible, résultats moins détaillés."]
        answered = {item.rq_id for item in evidence}
        uncovered = [q.identifier for q in run.questions if q.identifier not in answered]
        if uncovered:
            lines += ["", "Questions SANS aucune preuve vérifiée (non répondues) : " + ", ".join(uncovered) + "."]

    outcome = run.evidence
    if outcome is not None:  # aussi quand le run s'arrête faute de preuve : c'est là qu'on en a le plus besoin
        if not evidence:
            lines += ["", "## 4. Extraction des preuves", "", "Aucune preuve vérifiée."]
        search = run.search
        titles = {p.id: p.title for p in search.papers} if search else {}
        lines += behaviour_markdown(rag_payload(outcome), titles, repaired=flow.get("evidence_repaired", 0) or 0)
        if run.review:
            lines += review_markdown(*run.review)

    if synthesis:
        metrics = {(c["metrics"].rq_coverage, c["metrics"].consistency, c["metrics"].section_coverage) for c in synthesis.comparisons if c["metrics"].valid}
        why = "métriques identiques entre stratégies valides : la première est retenue" if len(metrics) == 1 else "meilleur triplet couverture des RQ / cohérence / complétude"
        lines += ["", "## 5. Synthèse", "", f"Stratégie de planification retenue : `{synthesis.chosen_strategy}` ({why}).", ""]
        lines += [
            f"- Exécution classique (plan fixe + 1 retry) : `{synthesis.classic.status}`",
            f"- Exécution avec replanning : `{synthesis.adaptive.status}` ({synthesis.adaptive.revisions} révision(s))",
        ]
        step_rq = {step.id: step.rq_id for step in synthesis.adaptive.plan.steps}
        gaps = [(step_rq.get(e.step_id, e.step_id), e.missing_facets) for e in synthesis.adaptive.trace if e.decision == "replan"]
        if gaps:
            lines += ["", "Aspects attendus mais non retrouvés dans les preuves (signalés comme limites, jamais inventés) :"]
            lines += [f"- {rq} : {', '.join(missing)}" for rq, missing in gaps]
        execution = synthesis.adaptive
        if run.quality:  # version validée par le contrôle qualité : affirmations retirées absentes
            execution = validated_execution(execution, run.quality.removed_evidence_ids, run.quality.kept_added_evidence)
        lines += ["", _demote(build_report_markdown(execution, evidence), 2)]

    if run.quality:
        lines += [""] + quality_report_markdown(run.quality)

    lines += [
        "", "## 7. Limites", "",
        "- Recherche limitée à trois bases (OpenAlex, Crossref, Semantic Scholar) et à une requête booléenne : elle n'est pas exhaustive.",
        "- La sélection combine un filtre à règles, une analyse LLM et une validation humaine ; il n'y a pas de double évaluation indépendante.",
        "- Aucune évaluation du risque de biais ; synthèse narrative extractive, sans méta-analyse.",
        "- Les preuves sont des passages vérifiés dans le texte intégral ou, à défaut, dans le résumé (signalé « résumé »).",
        "- Synthèse produite automatiquement : à relire et valider avant toute décision ou publication.",
        "", "## 8. Traçabilité", "",
        "Données de l'analyse dans `artifacts/` : plan de recherche, résultats de recherche, décisions de sélection, file de validation humaine, manifeste des documents, pages extraites, preuves, note de synthèse, contrôle qualité, résumé de l'exécution.",
    ]
    exports = run.exports
    if exports:
        diag = exports["diagnostic"]
        lines += [
            "",
            "Références exportées dans `exports/` (BibTeX, RIS, CSV ; `references_all.*` = tous les articles, `references_included.*` = retenus) : "
            f"{diag['total']} article(s), dont {diag['with_doi']} avec DOI, {diag['with_abstract']} avec résumé, {exports['included']} retenu(s).",
        ]
        if diag["duplicate_dois"]:
            lines.append("DOI en doublon restants : " + ", ".join(f"`{d}`" for d in diag["duplicate_dois"]) + ".")
    if run.prisma:
        lines += ["", f"Diagramme de flux PRISMA 2020 : `{run.prisma}`."]
    return "\n".join(lines) + "\n"