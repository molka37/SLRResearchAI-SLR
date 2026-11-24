"""Fabriques de composants pour l'orchestrateur : mode réel et mode hors-ligne.

Mode live    : LLM Groq/Ollama (.env), vraies API scientifiques, vrais PDF.
Mode offline : composants déterministes qui rejouent les artefacts du cours.
               Aucun LLM n'est appelé : le rapport l'indique explicitement.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

from slrresearch.rag.agentic_rag import build_llm_decider
from slrresearch.core.config import Settings, build_embeddings, build_model
from slrresearch.core.cache import DiskCache
from slrresearch.core.llm import JsonFallbackModel
from slrresearch.documents.pdf_loader import extract_pdf_pages  # noqa: F401  (réexporté pour les tests)
from slrresearch.search.policies import LLMDecisionPolicy
from slrresearch.rag.rag_artifacts import SearchArtifact as ReplayArtifact
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_llm_extractor, tokenize
from slrresearch.rag.sentence_extractor import build_sentence_extractor
from slrresearch.search.real_tools import build_real_registry
from slrresearch.quality.quality_agent import build_llm_judge
from slrresearch.pipeline.slr_quality import build_llm_relevance_checker
from slrresearch.pipeline.slr_pipeline import (
    ScriptedArbiter,
    SLRComponents,
    build_llm_facet_provider,
    console_arbiter,
    grounded_extractor,
    http_pdf_fetcher,
    hybrid_decider,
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


class HashingEmbeddings:
    """Embeddings déterministes (sac de mots haché) : remplace Ollama hors-ligne."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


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
    """Rejoue search_results / screening / extracted_pages fournis dans artifact_dir."""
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
        chunk_size=400,  # découpage d'origine du TD05 : rejoue les artefacts du cours à l'identique
        chunk_overlap=80,
        min_quote_words=1,
        top_k=2,
    )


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
) -> SLRComponents:
    settings = settings or Settings()
    model = JsonFallbackModel(build_model(settings), cache=DiskCache(cache_dir) if cache_dir else None)
    # « sentence » : le LLM choisit un numéro de phrase (citation toujours exacte).
    # « quote » : ancien mode, le LLM recopie la phrase (échoue souvent avec un petit modèle).
    extractor = build_sentence_extractor(model) if extractor_mode == "sentence" else build_llm_extractor(model)
    return SLRComponents(
        model=model,
        registry=build_real_registry(),
        decide_factory=sequential_policy,  # chaque moteur une fois : le LLM boucle sur OpenAlex (9×) sans jamais appeler Crossref/S2
        embeddings=build_embeddings(settings),
        extractor=grounded_extractor(extractor),
        fetcher=http_pdf_fetcher,
        arbiter=console_arbiter if interactive else pending_arbiter,
        screening_model=model if llm_screening else None,
        facet_provider=build_llm_facet_provider(model),
        decider=hybrid_decider(build_llm_decider(model)),
        use_llm_planner=llm_planner,
        quality_judge=build_llm_judge(model) if llm_judge else None,
        relevance_checker=build_llm_relevance_checker(model) if llm_judge else None,
        derive_concepts=derive_concepts,
        mode="live",
        fixture=False,
    )
