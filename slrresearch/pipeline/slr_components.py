"""Fabriques de composants pour l'orchestrateur : mode réel et mode hors-ligne.

Mode live    : LLM Groq, vraies API scientifiques, vrais PDF, embeddings locaux en mémoire.
Mode offline : composants déterministes qui rejouent un jeu de données enregistré (tests, CI).
               Aucun LLM n'est appelé : le rapport l'indique explicitement.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from slrresearch.rag.agentic_rag import controlled_decider
from slrresearch.core.config import Settings, build_model, tune_for_planning
from slrresearch.core.embeddings import HashingEmbeddings
from slrresearch.core.cache import DiskCache
from slrresearch.core.budget import CallBudget
from slrresearch.core.llm import JsonFallbackModel
from slrresearch.documents.pdf_loader import extract_pdf_pages  # noqa: F401  (réexporté pour les tests)
from slrresearch.search.policies import LLMDecisionPolicy
from slrresearch.rag.rag_artifacts import SearchArtifact as ReplayArtifact
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_llm_extractor
from slrresearch.rag.sentence_extractor import build_sentence_extractor
from slrresearch.search.real_tools import build_real_registry
from slrresearch.pipeline.slr_quality import build_claim_judge, build_llm_relevance_checker
from slrresearch.pipeline.human_feedback import ReviewPolicy, feedback_store
from slrresearch.pipeline.slr_pipeline import (
    MAX_EVIDENCE_PER_PAIR,
    ScriptedArbiter,
    SLRComponents,
    build_llm_facet_provider,
    console_arbiter,
    grounded_extractor,
    http_pdf_fetcher,
    pending_arbiter,
    sequential_policy,
)
from slrresearch.search.tools import SearchTool, ToolRegistry

OFFLINE_QUESTIONS = [
    "Comment les LLM améliorent-ils le rappel du screening ?",
    "Quel contrôle humain doit-il être conservé ?",
    "Quelles métriques évaluent-elles cette amélioration ?",
]


class OfflineChatModel:
    """Ne sait répondre qu'à la génération des RQ : tout autre usage est une erreur."""

    def __init__(self, questions: list[str] | None = None):
        self.questions = questions or OFFLINE_QUESTIONS

    def invoke(self, prompt: str):
        return SimpleNamespace(content="\n".join(f"RQ{i}. {q}" for i, q in enumerate(self.questions, 1)))

    def with_structured_output(self, schema):
        raise NotImplementedError("Le mode offline n'appelle aucun LLM structuré")


_BLOCK = re.compile(r"\[PAPER (.+?)\] \[CHUNK (.+?)\] \[PAGE (\d+)\]\n(.*?)(?=\n\n\[PAPER |\Z)", re.S)


def quote_extractor(question: str, context: str) -> ProposedEvidence:
    """Extracteur *extractif* : cite mot pour mot le début du meilleur passage."""
    match = _BLOCK.search(context)
    if not match:
        raise ValueError("Contexte sans passage exploitable")
    paper_id, chunk_id, page, text = match.groups()
    quote = text.strip()[:240].rsplit(" ", 1)[0] if len(text.strip()) > 240 else text.strip()
    return ProposedEvidence(
        answer=quote,
        supporting_quote=quote,
        paper_id=paper_id,
        chunk_id=chunk_id,
        page=int(page),
    )


def replay_registry(search_results_path: Path) -> ToolRegistry:
    """Rejoue un artefact de recherche existant derrière les trois outils autorisés."""
    papers = ReplayArtifact.model_validate_json(search_results_path.read_text(encoding="utf-8")).papers

    def backend(tool_name: str):
        def search(query: str, limit: int) -> list[dict]:
            mine = [p for p in papers if (p.source if p.source in {"openalex", "crossref", "semantic_scholar"} else "openalex") == tool_name]
            return [p.model_dump(exclude={"source"}) for p in mine[:limit]]

        return search

    return ToolRegistry([SearchTool(name, backend(name)) for name in ("openalex", "crossref", "semantic_scholar")])


def build_offline_components(artifact_dir: Path) -> SLRComponents:
    """Rejoue search_results / screening / extracted_pages enregistrés dans artifact_dir."""
    pages = json.loads((artifact_dir / "extracted_pages.json").read_text(encoding="utf-8"))
    manifest = json.loads((artifact_dir / "document_manifest.json").read_text(encoding="utf-8"))
    keys = {d["paper_id"]: d["extracted_pages_key"] for d in manifest["documents"] if d.get("extracted_pages_key")}
    recorded = json.loads((artifact_dir / "screening_decisions.json").read_text(encoding="utf-8"))
    human = {
        d["paper_id"]: (d["final_decision"], d["reason"])
        for d in recorded["decisions"]
        if d["decided_by"] == "human"
    }
    return SLRComponents(
        model=OfflineChatModel(),
        registry=replay_registry(artifact_dir / "search_results.json"),
        decide_factory=sequential_policy,
        embeddings=HashingEmbeddings(),
        extractor=quote_extractor,
        fetcher=lambda paper: pages.get(keys.get(paper.id, "")),
        arbiter=ScriptedArbiter(human),
        mode="offline",
        fixture=True,
        chunk_size=400,  # découpage d'origine : rejoue le jeu enregistré à l'identique
        chunk_overlap=80,
        min_quote_words=1,
        top_k=2,
    )


# Lot 2 (mesuré dans docs/RAG_METRIQUES.md) : hybride BM25 + dense, MMR, poids de section adouci,
# mémoire de 6 chunks, chunks de 2 000 caractères, reranking bge-reranker-v2-m3 sur les 5 meilleurs candidats
# (sondes 0,9 → 1,0 ; ~1,25 s de CPU par paire notée avec tous les cœurs, 05/12/2026 ; --no-rerank le coupe).
LIVE_SECTION_STRENGTH = 0.25
LIVE_EVIDENCE_MEMORY = 6
LIVE_MMR_LAMBDA = 0.7
# Chunks de 2 000 caractères (1 200 au lot 1) : meilleur résultat mesuré (RQ 1,0 / 1,0, sondes 0,9 / 0,9 en top 3),
# plateau au-delà, et la fenêtre de 512 tokens du reranker est respectée. ~330 tokens de plus par extraction.
LIVE_CHUNK_SIZE = 2000
# 5 candidats notés : même résultat que 8 ou 12, moins de paires (51 contre 69 en cache froid) ; 3 perd les sondes.
LIVE_RERANK_POOL = 5
# Couples (RQ, étude) d'une même RQ extraits en parallèle. 2 et non 4 : avec le quota de tokens/minute du
# palier gratuit Groq, 4 appels concurrents provoquaient surtout des 429 et des attentes de 10 à 30 s.
LIVE_EVIDENCE_WORKERS = 2
# Rétroaction vers la recherche : un seul tour (le premier déclencheur atteint), pour tenir une démo de 10 min.
LIVE_FEEDBACK_ROUNDS = 1
EMBEDDINGS_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "embeddings"


def build_live_retrieval(dense: bool = True, rerank: bool = True, cache_dir: Path | None = EMBEDDINGS_CACHE_DIR):
    """(embeddings, RetrievalConfig) du live. Sans modèle dense local : BM25 seul (hachage), sans MMR."""
    from slrresearch.core.embeddings import build_dense_embeddings
    from slrresearch.core.reranker import build_reranker
    from slrresearch.rag.retrieval import RetrievalConfig

    embeddings = build_dense_embeddings(cache_dir=cache_dir) if dense else HashingEmbeddings(dim=2048, bigrams=True)
    is_dense = bool(getattr(embeddings, "dense", False))
    reranker = build_reranker(cache_dir=cache_dir) if rerank else None
    config = RetrievalConfig(hybrid=is_dense, reranker=reranker, rerank_pool=LIVE_RERANK_POOL,
                             mmr_lambda=LIVE_MMR_LAMBDA if is_dense else None, section_strength=LIVE_SECTION_STRENGTH)
    return embeddings, config


def build_live_components(
    settings: Settings | None = None,
    *,
    interactive: bool = False,
    llm_screening: bool = True,
    llm_planner: bool = True,
    derive_concepts: bool = True,
    extractor_mode: str = "sentence",
    llm_judge: bool = True,
    cache_dir: Path | None = None,
    dense_retrieval: bool = True,
    rerank: bool = True,
    max_llm_calls: int | None = None,
    feedback: bool = True,
    compare_strategies: bool = False,
) -> SLRComponents:
    settings = settings or Settings()
    embeddings, retrieval = build_live_retrieval(dense_retrieval, rerank)
    cache = DiskCache(cache_dir) if cache_dir else None
    budget = CallBudget(max_llm_calls) if max_llm_calls else None  # partagé par tous les modèles du run
    model = JsonFallbackModel(build_model(settings), cache=cache, budget=budget)
    query_model = JsonFallbackModel(tune_for_planning(build_model(settings), settings.groq_model), cache=cache, budget=budget)
    # « sentence » : le LLM choisit un numéro de phrase (citation toujours exacte).
    # « quote » : ancien mode, le LLM recopie la phrase (échoue souvent avec un petit modèle).
    # Mode « sentence » : jusqu'à MAX_EVIDENCE_PER_PAIR phrases par couple (RQ, étude), en un seul appel.
    extractor = (build_sentence_extractor(model, max_picks=MAX_EVIDENCE_PER_PAIR) if extractor_mode == "sentence"
                 else build_llm_extractor(model))
    return SLRComponents(
        model=model,
        query_model=query_model,
        registry=build_real_registry(),
        decide_factory=sequential_policy,  # chaque moteur une fois : le LLM boucle sur OpenAlex (9×) sans jamais appeler Crossref/S2
        embeddings=embeddings,
        retrieval=retrieval,
        evidence_memory=LIVE_EVIDENCE_MEMORY,
        chunk_size=LIVE_CHUNK_SIZE,
        extractor=grounded_extractor(extractor),
        fetcher=http_pdf_fetcher,
        arbiter=console_arbiter if interactive else pending_arbiter,
        screening_model=model if llm_screening else None,
        facet_provider=build_llm_facet_provider(model),
        # 2e recherche construite par le programme à partir des facettes manquantes : le décideur LLM
        # (`hybrid_decider(build_llm_decider(model))`, TD06) coûtait un appel par couple (RQ, étude) pour
        # produire la même requête. Il reste disponible pour une expérience.
        decider=controlled_decider,
        use_llm_planner=llm_planner,
        quality_judge=build_claim_judge(model) if llm_judge else None,
        relevance_checker=build_llm_relevance_checker(model) if llm_judge else None,
        derive_concepts=derive_concepts,
        mode="live",
        fixture=False,
        evidence_per_pair=MAX_EVIDENCE_PER_PAIR if extractor_mode == "sentence" else 1,
        repair_evidence=True,
        evidence_workers=LIVE_EVIDENCE_WORKERS,
        feedback_rounds=LIVE_FEEDBACK_ROUNDS if feedback else 0,
        compare_strategies=compare_strategies,
        llm_budget=budget,
        # Humain dans la boucle du RAG : décisions mémorisées rejouées, cas douteux mis en file de validation.
        review_policy=ReviewPolicy.from_store(feedback_store()),
    )
