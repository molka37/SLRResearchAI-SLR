"""Banc d'évaluation du RAG : mesure l'effet de chaque changement, sans LLM ni réseau.

Jeu de référence : `data/rag_benchmark/benchmark.json`. Il contient des documents réels (textes intégraux
et résumés d'un run live), les RQ en français ET en anglais, et, pour chaque couple (RQ, étude), les
phrases qui y répondent, annotées à la main. La chaîne évaluée est celle de `evidence_stage` (découpage,
retrieval agentique, phrases candidates, vérification) ; seul le choix de la phrase par le LLM est remplacé
par un *oracle* qui prend la phrase annotée SI elle figure parmi les candidates qu'il voit. On mesure donc
ce qui limite le LLM en amont : la bonne phrase lui est-elle seulement présentée ?

Chaque mesure est ajoutée à `data/rag_benchmark/history.jsonl`, et `docs/RAG_METRIQUES.md` en est régénéré :
l'impact de chaque changement reste consultable.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from slrresearch.core.embeddings import build_local_embeddings
from slrresearch.documents.text_cleaning import match_key, prepare_pages_for_evidence
from slrresearch.pipeline.slr_pipeline import (
    EVIDENCE_CHUNK_OVERLAP,
    EVIDENCE_CHUNK_SIZE,
    EVIDENCE_TOP_K,
    MAX_EVIDENCE_PER_PAIR,
    default_facet_provider,
    document_chunks,
    evidence_stage,
    evidence_tools,
    grounded_extractor,
    make_evidence_repairer,
    rq_retrieval_queries,
)
from slrresearch.protocol.query_planning import build_query_plan
from slrresearch.protocol.query_planning.runner import DEFAULT_TOPIC, SavedResponseModel, load_decomposition
from slrresearch.rag.agentic_rag import controlled_decider
from slrresearch.rag.evidence_metrics import format_proportion, pair_confusion
from slrresearch.rag.rag_artifacts import SourceDocument
from slrresearch.rag.retrieval import RetrievalConfig
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_context, verify_evidence
from slrresearch.rag.sentence_extractor import BLOCK, candidate_sentences, split_sentences

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT / "data" / "rag_benchmark" / "benchmark.json"
HISTORY_PATH = ROOT / "data" / "rag_benchmark" / "history.jsonl"
REPORT_PATH = ROOT / "docs" / "RAG_METRIQUES.md"
LIVE_CHECKS_DIR = ROOT / "data" / "rag_benchmark" / "live_checks"  # rejeux réels (scripts/replay_rag.py)
# Décomposition réelle des mêmes RQ par gpt-oss-20b (fixture de régression du plan de requêtes) : rejouée
# sans appel LLM. Le plan est le même pour les RQ françaises et anglaises (ses termes sont toujours anglais).
QUERY_PLAN_DECOMPOSITION = ROOT / "tests" / "protocol" / "fixtures" / "pdm_live_gpt_oss_20b.json"
LANGUAGES = ("fr", "en")


@dataclass
class Benchmark:
    topic: str
    questions: list[dict]
    documents: list[SourceDocument]
    sources: dict[str, str]  # paper_id -> fulltext | abstract
    gold: dict[tuple[str, str], list[str]]  # (rq_id, paper_id) -> fragments annotés
    probes: list[dict] = field(default_factory=list)  # questions-sondes (lot 2), sans termes de plan
    probe_gold: dict[tuple[str, str], list[str]] = field(default_factory=dict)

    def questions_in(self, language: str) -> list:
        return [SimpleNamespace(identifier=q["rq_id"], question=q[language]) for q in self.questions]

    def probes_in(self, language: str) -> list:
        return [SimpleNamespace(identifier=q["rq_id"], question=q[language]) for q in self.probes]


def load_benchmark(path: Path = BENCHMARK_PATH) -> Benchmark:
    data = json.loads(path.read_text(encoding="utf-8"))
    documents = [SourceDocument(paper_id=d["paper_id"], title=d["title"], pages=d["pages"]) for d in data["docs"]]
    return Benchmark(
        topic=data["topic"],
        questions=data["questions"],
        documents=documents,
        sources={d["paper_id"]: d["source"] for d in data["docs"]},
        gold={(g["rq_id"], g["paper_id"]): g["fragments"] for g in data["gold"]},
        probes=data.get("probes", []),
        probe_gold={(g["rq_id"], g["paper_id"]): g["fragments"] for g in data.get("probe_gold", [])},
    )


def _hits(keys: list[str], texts: list[str]) -> set[str]:
    """Fragments annotés (clés `match_key`) présents dans au moins un des textes."""
    text_keys = [match_key(t) for t in texts]
    return {k for k in keys if any(k in t for t in text_keys)}


class OracleExtractor:
    """Remplace le LLM : choisit, parmi les phrases candidates du contexte, une phrase annotée.

    Il voit exactement ce que voit `build_sentence_extractor` (mêmes candidates, même ordre) et
    enregistre, pour chaque couple, le rang de la première phrase-réponse.
    """

    def __init__(self, gold: dict[tuple[str, str], list[str]], rq_by_question: dict[str, str], max_picks: int = 1):
        self.gold = {pair: [match_key(f) for f in fragments] for pair, fragments in gold.items()}
        self.rq_by_question = rq_by_question
        self.max_picks = max_picks
        self.records: list[dict] = []

    def __call__(self, question: str, context: str) -> "ProposedEvidence | list[ProposedEvidence]":
        first = next(BLOCK.finditer(context))
        rq_id, paper_id = self.rq_by_question[question], first["paper"]
        keys = self.gold.get((rq_id, paper_id), [])
        candidates = candidate_sentences(context)
        passages = context_passages(context)
        ranks = [i for i, c in enumerate(candidates, 1) if any(k in match_key(c.text) for k in keys)]
        self.records.append({
            "rq_id": rq_id, "paper_id": paper_id, "context_chars": len(context), "candidates": len(candidates),
            "rank": ranks[0] if ranks else None, "visible": _hits(keys, [c.text for c in candidates]),
            "passages": len(passages), "gold_passages": sum(bool(_hits(keys, [text])) for text in passages),
        })
        picks = [
            ProposedEvidence(answer=c.text, supporting_quote=c.text, paper_id=c.paper_id, chunk_id=c.chunk_id, page=c.page)
            for c in (candidates[rank - 1] for rank in ranks[: self.max_picks])
        ]
        if self.max_picks > 1:  # même contrat que l'extracteur par phrases en mode multiple
            return picks
        return picks[0] if picks else ProposedEvidence(answer="", supporting_quote="", paper_id=paper_id,
                                                        chunk_id=first["chunk"], page=int(first["page"]))


def context_passages(context: str) -> list[str]:
    """Textes des passages (blocs [PAPER] [CHUNK] [PAGE]) du contexte envoyé au LLM."""
    heads = list(BLOCK.finditer(context))
    return [context[h.end():(heads[i + 1].start() if i + 1 < len(heads) else len(context))]
            for i, h in enumerate(heads)]


def _drop_middle_word(sentence: str) -> str:
    words = sentence.split()
    return " ".join(words[: len(words) // 2] + words[len(words) // 2 + 1:])


def _document_diagnostics(bench: Benchmark, chunk_size: int, chunk_overlap: int) -> dict:
    """Pertes AVANT le retrieval : découpage (phrase coupée) puis filtres des phrases candidates.
    Aussi : une citation presque exacte (un mot omis) est-elle envoyée en relecture humaine ?"""
    complete = usable = total = review = near = foreign = foreign_rejected = 0
    all_candidates = {doc.paper_id: candidate_sentences(build_context(
        [c.model_dump() for c in document_chunks(doc, chunk_size, chunk_overlap)]), limit=10**6) for doc in bench.documents}
    for doc in bench.documents:
        chunks = [c.model_dump() for c in document_chunks(doc, chunk_size, chunk_overlap)]
        candidates = candidate_sentences(build_context(chunks), limit=10**6)
        keys = sorted({match_key(f) for (_, pid), fragments in bench.gold.items() if pid == doc.paper_id for f in fragments})
        total += len(keys)
        # Phrase COMPLÈTE qui contient le fragment annoté : elle doit tenir entière dans un chunk.
        sentences = [match_key(s) for page in prepare_pages_for_evidence(doc.pages) for s in split_sentences(page)]
        chunk_keys = [match_key(c["text"]) for c in chunks]
        complete += sum(any(sentence in text for text in chunk_keys for sentence in sentences if key in sentence)
                        for key in keys)
        usable += len(_hits(keys, [c.text for c in candidates]))
        by_id = {c["chunk_id"]: c for c in chunks}
        for candidate in candidates:
            if any(k in match_key(candidate.text) for k in keys):
                near += 1
                proposal = ProposedEvidence(answer="", supporting_quote=_drop_middle_word(candidate.text),
                                            paper_id=candidate.paper_id, chunk_id=candidate.chunk_id, page=candidate.page)
                review += verify_evidence(proposal, [by_id[candidate.chunk_id]]).status == "human_review"
        # Contre-épreuve : une phrase d'un AUTRE article présentée comme citation de ce chunk doit être rejetée.
        others = [c for pid, cs in all_candidates.items() if pid != doc.paper_id for c in cs]
        for chunk, other in zip(chunks, others[:: max(1, len(others) // max(1, len(chunks)))]):
            foreign += 1
            proposal = ProposedEvidence(answer="", supporting_quote=other.text, paper_id=doc.paper_id,
                                        chunk_id=chunk["chunk_id"], page=chunk["page"])
            foreign_rejected += verify_evidence(proposal, [chunk]).status == "rejected"
    return {
        "gold_fragments": total,
        "gold_complete_in_chunk": _rate(complete, total),
        "gold_usable": _rate(usable, total),
        "near_quote_human_review_rate": _rate(review, near),
        "foreign_quote_rejected_rate": _rate(foreign_rejected, foreign),
    }


def _rate(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


class TimedReranker:
    """Compte les paires (question, chunk) réellement notées par le cross-encoder et le temps passé."""

    def __init__(self, inner):
        self.inner = inner
        self.pairs = 0
        self.seconds = 0.0

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        started = time.perf_counter()
        before = getattr(getattr(self.inner, "cache", None), "misses", None)
        scores = self.inner(query, texts)
        after = getattr(getattr(self.inner, "cache", None), "misses", None)
        self.pairs += (after - before) if before is not None else len(texts)  # paires calculées (hors cache)
        self.seconds += time.perf_counter() - started
        return scores

    def snapshot(self) -> tuple[int, float]:
        return self.pairs, self.seconds


@dataclass
class Setup:
    """Configuration évaluée : embeddings et stratégie de retrieval (lot 1 par défaut, déterministe et rapide)."""

    embeddings: object = field(default_factory=build_local_embeddings)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    embeddings_label: str = "hachage"
    memory_limit: int = 4  # chunks gardés par l'agent entre ses deux recherches (lot 1 : 4)
    chunk_size: int = EVIDENCE_CHUNK_SIZE  # taille max d'un chunk (caractères)

    @property
    def label(self) -> str:
        memory = "" if self.memory_limit == 4 else f" · mémoire {self.memory_limit}"
        size = "" if self.chunk_size == EVIDENCE_CHUNK_SIZE else f" · chunks {self.chunk_size}"
        return f"{self.embeddings_label} · {self.retrieval.label}{memory}{size}"


def build_setup(embeddings: str = "hashing", hybrid: bool = False, rerank: bool = False, rerank_pool: int = 12,
                mmr_lambda: float | None = None, cache_dir: Path | None = ROOT / ".cache" / "embeddings",
                dense_queries: str = "question", section_strength: float = 1.0,
                dense_sentence_level: bool = True, memory_limit: int = 4, rerank_cold: bool = False,
                chunk_size: int | None = None) -> Setup:
    """Setup nommé pour le script d'évaluation (les modèles denses viennent du cache Hugging Face local)."""
    if embeddings == "dense":
        from slrresearch.core.embeddings import DEFAULT_DENSE_MODEL, build_dense_embeddings
        vectors, label = build_dense_embeddings(DEFAULT_DENSE_MODEL, cache_dir), DEFAULT_DENSE_MODEL.split("/")[-1]
        if not getattr(vectors, "dense", False):
            label = "hachage (modèle dense indisponible)"
    else:
        vectors, label = build_local_embeddings(), "hachage"
    reranker = None
    if rerank:
        from slrresearch.core.reranker import DEFAULT_RERANKER_MODEL, build_reranker
        # Cache froid : un dossier neuf, comme un run live dont les textes n'ont jamais été notés.
        import tempfile
        rerank_dir = Path(tempfile.mkdtemp(prefix="rerank-cold-")) if rerank_cold else cache_dir
        built = build_reranker(DEFAULT_RERANKER_MODEL, rerank_dir)
        reranker = TimedReranker(built) if built is not None else None
    retrieval = RetrievalConfig(hybrid=hybrid, dense_queries=dense_queries, reranker=reranker, rerank_pool=rerank_pool,
                                mmr_lambda=mmr_lambda, section_strength=section_strength,
                                dense_sentence_level=dense_sentence_level)
    return Setup(embeddings=vectors, retrieval=retrieval, embeddings_label=label, memory_limit=memory_limit,
                 chunk_size=chunk_size or EVIDENCE_CHUNK_SIZE)


def benchmark_query_plan(bench: Benchmark):
    return build_query_plan(SavedResponseModel(load_decomposition(QUERY_PLAN_DECOMPOSITION)), DEFAULT_TOPIC,
                            bench.questions_in("en"))


def stage_options(bench: Benchmark, language: str, setup: Setup | None = None) -> dict:
    """Paramètres de `evidence_stage` identiques au mode live (hors LLM : décideur et facettes déterministes)."""
    setup = setup or Setup()
    questions = bench.questions_in(language)
    return {
        "retrieval_queries": rq_retrieval_queries(questions, benchmark_query_plan(bench)),
        "embeddings": setup.embeddings,
        "retrieval": setup.retrieval,
        "memory_limit": setup.memory_limit,
        "facet_provider": default_facet_provider,
        "decider": controlled_decider,
        "abstract_only": {pid for pid, source in bench.sources.items() if source == "abstract"},
        "chunk_size": setup.chunk_size,
        "chunk_overlap": EVIDENCE_CHUNK_OVERLAP,
        "k": EVIDENCE_TOP_K,
        "max_evidence_per_pair": MAX_EVIDENCE_PER_PAIR,
    }


def _ranking_diagnostics(bench: Benchmark, questions, options: dict, gold: dict | None = None) -> dict:
    """Qualité du CLASSEMENT de la 1re recherche, indépendante du top-k : rang du premier chunk qui contient
    une réponse annotée parmi TOUS les chunks du document (succès au rang 1, dans le top 3 = ce qui entre
    dans le contexte, MRR)."""
    by_id = {q.identifier: q for q in questions}
    docs = {d.paper_id: d for d in bench.documents}
    ranks = []
    for (rq_id, paper_id), fragments in (bench.gold if gold is None else gold).items():
        rq, chunks = by_id[rq_id], document_chunks(docs[paper_id], options["chunk_size"], options["chunk_overlap"])
        facets = options["facet_provider"](rq_id, rq.question)
        extra = [*options["retrieval_queries"].get(rq_id, []), *(f.query_hint for f in facets)]
        tool = evidence_tools(options["embeddings"], extra, options["retrieval"], rerank_query=rq.question)["lexical"]
        order = [r["chunk_id"] for r in tool(chunks, rq.question, len(chunks))]
        keys = [match_key(f) for f in fragments]
        gold_ids = {c.chunk_id for c in chunks if any(k in match_key(c.text) for k in keys)}
        ranks.append(next((i for i, cid in enumerate(order, 1) if cid in gold_ids), None))
    return {
        "rank_hit_at_1": _rate(sum(r == 1 for r in ranks), len(ranks)),
        "rank_hit_at_3": _rate(sum(r is not None and r <= 3 for r in ranks), len(ranks)),
        "rank_mrr": _rate(sum(1 / r for r in ranks if r), len(ranks)),
    }


def _rerank_counter(options: dict):
    reranker = options["retrieval"].reranker
    return reranker if isinstance(reranker, TimedReranker) else None


def _rerank_metrics(counter, start: tuple[int, float] | None) -> dict:
    if counter is None or start is None:
        return {}
    pairs, seconds = counter.snapshot()
    return {"rerank_pairs": pairs - start[0], "rerank_seconds": round(seconds - start[1], 1)}


def evaluate_language(bench: Benchmark, language: str, setup: Setup | None = None) -> dict:
    started = time.perf_counter()
    questions = bench.questions_in(language)
    options = stage_options(bench, language, setup)
    counter = _rerank_counter(options)
    rerank_start = counter.snapshot() if counter else None
    oracle = OracleExtractor(bench.gold, {q.question: q.identifier for q in questions},
                             max_picks=options["max_evidence_per_pair"])
    outcome = evidence_stage(bench.documents, questions, extractor=grounded_extractor(oracle), **options)
    stage_rerank = _rerank_metrics(counter, rerank_start)  # coût de l'étape de preuves seule (≈ live)

    records = list(oracle.records)  # avant la réparation simulée, qui rappelle l'oracle
    gold_records = [r for r in records if (r["rq_id"], r["paper_id"]) in bench.gold]
    fulltext = [r for r in gold_records if bench.sources[r["paper_id"]] == "fulltext"]
    fragments = sum(len(bench.gold[(r["rq_id"], r["paper_id"])]) for r in gold_records)
    quotes: dict[str, set[str]] = {}
    for item in outcome.items:
        quotes.setdefault(match_key(item.text), set()).add(item.rq_id)
    repairs = _repair_diagnostics(bench, questions, outcome, oracle, options)
    ranking_metrics = _ranking_diagnostics(bench, questions, options)
    return {
        **repairs,
        **ranking_metrics,
        **stage_rerank,
        "seconds": round(time.perf_counter() - started, 1),
        "pairs_with_gold": len(bench.gold),
        "pair_hit_rate": _rate(sum(r["rank"] is not None for r in gold_records), len(bench.gold)),
        "pair_hit_rate_fulltext": _rate(sum(r["rank"] is not None for r in fulltext),
                                        sum(bench.sources[pid] == "fulltext" for _, pid in bench.gold)),
        "gold_in_context": _rate(sum(len(r["visible"]) for r in gold_records), fragments),
        # Précision du contexte@k : passages contenant une réponse annotée ÷ passages envoyés (couples annotés).
        # Faible par construction (1 ou 2 bonnes phrases sur ~6 passages) : c'est un indicateur du bruit.
        "context_precision": _rate(sum(r["gold_passages"] for r in gold_records),
                                   sum(r["passages"] for r in gold_records)),
        "avg_passages": _rate(sum(r["passages"] for r in records), len(records)),
        # Les résumés ne font qu'un passage : la précision du contexte se lit surtout sur les textes intégraux.
        "context_precision_fulltext": _rate(sum(r["gold_passages"] for r in fulltext), sum(r["passages"] for r in fulltext)),
        "avg_passages_fulltext": _rate(sum(r["passages"] for r in fulltext), len(fulltext)),
        "mrr": _rate(sum(1 / r["rank"] for r in gold_records if r["rank"]), len(bench.gold)),
        "oracle_evidence": len(outcome.items),
        "oracle_evidence_fulltext": sum(item.source == "fulltext" for item in outcome.items),
        "duplicate_quotes_across_rqs": sum(len(rqs) > 1 for rqs in quotes.values()),
        "avg_context_chars": _rate(sum(r["context_chars"] for r in records), len(records)),
        "avg_candidates": _rate(sum(r["candidates"] for r in records), len(records)),
        "budget_exhausted_rate": _rate(sum(t["status"] == "budget_exhausted" for t in outcome.traces), len(outcome.traces)),
        "avg_retrieval_calls": _rate(sum(t["retrieval_calls"] for t in outcome.traces), len(outcome.traces)),
    }


def _repair_diagnostics(bench: Benchmark, questions, outcome, oracle: OracleExtractor, options: dict) -> dict:
    """Réparation quality→rag simulée : chaque preuve est déclarée « non soutenue » ; la nouvelle recherche
    trouve-t-elle une AUTRE phrase-réponse ? Ne compte que les couples où une autre réponse annotée existe."""
    repair = make_evidence_repairer(
        bench.documents, questions, outcome.items, embeddings=options["embeddings"], retrieval=options["retrieval"],
        extractor=grounded_extractor(oracle), facets_by_rq=outcome.facets_by_rq, decider=options["decider"],
        retrieval_queries=options["retrieval_queries"], abstract_only=options["abstract_only"], k=options["k"],
        memory_limit=options["memory_limit"],
        chunk_size=options["chunk_size"], chunk_overlap=options["chunk_overlap"],
    )
    attempts = found = 0
    for item in outcome.items:
        keys = [match_key(f) for f in bench.gold.get((item.rq_id, item.paper_id), [])]
        used = {match_key(e.text) for e in outcome.items if (e.rq_id, e.paper_id) == (item.rq_id, item.paper_id)}
        if not [k for k in keys if not any(k in u for u in used)]:
            continue  # aucune autre réponse annotée : rien à trouver
        attempts += 1
        new = repair({"id": "A0", "rq_id": item.rq_id, "evidence_ids": [item.id]})
        found += bool(new and any(k in match_key(new.text) for k in keys) and match_key(new.text) not in used)
    return {"repair_attempts": attempts, "repair_success_rate": _rate(found, attempts)}


def question_facet(rq_id: str, question: str) -> list:
    """Facette des sondes = la question elle-même. Les facettes génériques du banc (vocabulaire du screening :
    « recall precision accuracy ») seraient hors sujet ici ; en live, le LLM propose des facettes propres à la RQ."""
    from slrresearch.rag.agentic_rag_models import EvidenceFacet
    from slrresearch.rag.retrieval import analyze

    # Mots les plus longs d'abord ; à longueur égale, ordre d'apparition dans la question (tri stable sur un
    # dict ordonné). Avec un `set`, l'ordre des ex-aequo suivait le hachage des chaînes (PYTHONHASHSEED) : la
    # troncature à 3 mots-clés changeait d'un passage à l'autre, et le MRR des sondes avec (0,124 ou 0,128).
    words = sorted(dict.fromkeys(analyze(question)), key=len, reverse=True) or ["question"]
    return [EvidenceFacet(id=f"{rq_id.lower()}_q", label="Question", keywords=words[:3], query_hint=question)]


def evaluate_probes(bench: Benchmark, language: str, setup: Setup | None = None) -> dict:
    """Questions-sondes posées telles quelles (aucun terme de plan) sur les seuls textes intégraux annotés."""
    started = time.perf_counter()
    questions = bench.probes_in(language)
    options = {**stage_options(bench, language, setup), "retrieval_queries": {}, "facet_provider": question_facet}
    counter = _rerank_counter(options)
    rerank_start = counter.snapshot() if counter else None
    papers = {pid for _, pid in bench.probe_gold}
    documents = [d for d in bench.documents if d.paper_id in papers]
    oracle = OracleExtractor(bench.probe_gold, {q.question: q.identifier for q in questions},
                             max_picks=options["max_evidence_per_pair"])
    evidence_stage(documents, questions, extractor=grounded_extractor(oracle), **options)
    stage_rerank = _rerank_metrics(counter, rerank_start)
    records = [r for r in oracle.records if (r["rq_id"], r["paper_id"]) in bench.probe_gold]
    fragments = sum(len(bench.probe_gold[(r["rq_id"], r["paper_id"])]) for r in records)
    total = len(bench.probe_gold)
    return {
        **_ranking_diagnostics(bench, questions, options, bench.probe_gold),
        "pairs_with_gold": total,
        "pair_hit_rate": _rate(sum(r["rank"] is not None for r in records), total),
        "gold_in_context": _rate(sum(len(r["visible"]) for r in records), fragments),
        "mrr": _rate(sum(1 / r["rank"] for r in records if r["rank"]), total),
        **stage_rerank,
        "seconds": round(time.perf_counter() - started, 1),
    }


def evaluate(bench: Benchmark | None = None, setup: Setup | None = None) -> dict:
    bench = bench or load_benchmark()
    setup = setup or Setup()
    options = stage_options(bench, "en", setup)
    return {
        "config": setup.label,
        "documents": _document_diagnostics(bench, options["chunk_size"], options["chunk_overlap"]),
        **{language: evaluate_language(bench, language, setup) for language in LANGUAGES},
        **({f"probes_{language}": evaluate_probes(bench, language, setup) for language in LANGUAGES} if bench.probes else {}),
    }


# ---------------------------------------------------------------------------
# Rejeux réels (LLM) : précision, rappel et abstentions des preuves retenues
# ---------------------------------------------------------------------------


def _draw_label(key: str) -> str:
    if key == "before":
        return "avant (preuves du run)"
    if key == "after":
        return "après"
    return key.replace("after_draw_", "après, tirage ")


def live_check_metrics(path: Path, bench: Benchmark | None = None) -> list[dict]:
    """Une ligne par série de preuves (`<nom>_items`) d'un rejeu `scripts/replay_rag.py`, comparée au banc.

    Couples évalués : RQ du banc × études du banc (18). Une preuve est « conforme » quand elle contient une
    phrase annotée (champ `gold` écrit par le rejeu)."""
    bench = bench or load_benchmark()
    data = json.loads(path.read_text(encoding="utf-8"))
    all_pairs = {(q["rq_id"], d.paper_id) for q in bench.questions for d in bench.documents}
    # Le rejeu du 27/11 (lot 1) précède l'enregistrement de la configuration par `replay_rag.py`.
    setting = (data.get("config") or {}).get("retrieval") or "lot 1, BM25"
    series = sorted(((key[: -len("_items")], items) for key, items in data.items() if key.endswith("_items")),
                    key=lambda kv: kv[0] != "before")  # « avant » d'abord
    return [
        {"file": path.name, "draw": _draw_label(name), "setting": "" if name == "before" else setting,
         "items_key": json.dumps(items, sort_keys=True, ensure_ascii=False),
         "metrics": pair_confusion(items, set(bench.gold), all_pairs)}
        for name, items in series
    ]


def all_live_checks(directory: Path = LIVE_CHECKS_DIR, bench: Benchmark | None = None) -> list[dict]:
    """Toutes les séries des rejeux, sans répéter une série « avant » identique (même run de départ)."""
    if not directory.exists():
        return []
    bench = bench or load_benchmark()
    rows, seen = [], set()
    for path in sorted(directory.glob("*.json")):
        for row in live_check_metrics(path, bench):
            if row["items_key"] in seen:
                continue
            seen.add(row["items_key"])
            rows.append(row)
    return rows


def render_live_checks(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    lines = [
        "## Preuves réelles : précision, rappel et abstentions (rejeux avec le LLM)",
        "",
        "Calculé à partir des rejeux réels de `scripts/replay_rag.py` (`data/rag_benchmark/live_checks/`) : "
        "le banc à oracle ne peut pas mesurer la précision des preuves, puisque l'oracle choisit toujours la "
        "phrase annotée. Couples évalués : 3 RQ × 6 études = 18, dont 9 avec une réponse annotée et 9 sans. "
        "**Effectifs très petits** : un couple annoté pèse 0,11 ; chaque taux est suivi de k/n et d'un intervalle "
        "de confiance à 95 % (Wilson). Les écarts entre lignes restent souvent dans ces intervalles.",
        "",
        "- **Précision stricte** : preuves contenant une phrase annotée ÷ preuves retenues.",
        "- **Précision relâchée (juge LLM)** : preuves non jugées hors sujet par le juge de pertinence. Proxy : une "
        "phrase non annotée peut être une bonne preuve, mais seule une validation humaine (`human_valid`) le "
        "confirmerait ; elle n'a pas encore été faite.",
        "- **Rappel par couple** : couples annotés recevant au moins une preuve (quelle qu'elle soit), puis au moins "
        "une preuve conforme (= rappel de la matrice).",
        "- **Abstentions correctes** (spécificité) : couples sans réponse annotée laissés sans preuve.",
        "- **VP / FP / FN / VN** par couple : VP = preuve conforme ; FP = preuve sur un couple sans réponse, ou "
        "preuves toutes non conformes ; FN = abstention alors qu'une réponse existe ; VN = abstention correcte. "
        "Précision par couple = VP ÷ (VP + FP) ; F1 avec le rappel strict.",
        "",
        "| Rejeu | Preuves | Précision stricte | Précision relâchée (juge LLM) | Rappel par couple (≥ 1 preuve) "
        "| Rappel par couple (preuve conforme) | Abstentions correctes | VP / FP / FN / VN | Précision par couple | F1 |",
        "|---|---:|---|---|---|---|---|---|---|---:|",
    ]
    for row in rows:
        m, c = row["metrics"], row["metrics"]["confusion"]
        name = f"`{row['file']}` — {row['draw']}" + (f" ({row['setting']})" if row["setting"] else "")
        f1 = "—" if m["pair_f1"] is None else f"{m['pair_f1']:.2f}".replace(".", ",")
        lines.append(" | ".join([
            f"| {name}", str(m["evidence"]), format_proportion(m["evidence_precision_strict"]),
            format_proportion(m.get("evidence_precision_relaxed_llm")), format_proportion(m["pair_recall_any"]),
            format_proportion(m["pair_recall_strict"]), format_proportion(m["abstention_accuracy"]),
            f"{c['tp']} / {c['fp']} / {c['fn']} / {c['tn']}", format_proportion(m["pair_precision"]), f1,
        ]) + " |")
    return lines + [""]


# ---------------------------------------------------------------------------
# Historique des mesures
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def record(label: str, metrics: dict, history: Path = HISTORY_PATH) -> dict:
    entry = {"label": label, "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "commit": _git_commit(), "metrics": metrics}
    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load_history(history: Path = HISTORY_PATH) -> list[dict]:
    if not history.exists():
        return []
    return [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line.strip()]


COLUMNS = [
    ("probes_fr", "rank_hit_at_1", "Sondes : rang 1 (FR)"),
    ("probes_en", "rank_hit_at_1", "Sondes : rang 1 (EN)"),
    ("probes_fr", "rank_hit_at_3", "Sondes : top 3 (FR)"),
    ("probes_en", "rank_hit_at_3", "Sondes : top 3 (EN)"),
    ("probes_fr", "rank_mrr", "Sondes : MRR chunks (FR)"),
    ("probes_en", "rank_mrr", "Sondes : MRR chunks (EN)"),
    ("probes_fr", "pair_hit_rate", "Sondes : trouvées (FR)"),
    ("probes_en", "pair_hit_rate", "Sondes : trouvées (EN)"),
    ("probes_fr", "seconds", "Sondes : temps FR (s)"),
    ("fr", "rank_hit_at_1", "Réponse au rang 1 (FR)"),
    ("en", "rank_hit_at_1", "Réponse au rang 1 (EN)"),
    ("fr", "rank_hit_at_3", "Réponse dans le top 3 (FR)"),
    ("en", "rank_hit_at_3", "Réponse dans le top 3 (EN)"),
    ("fr", "rank_mrr", "MRR des chunks (FR)"),
    ("en", "rank_mrr", "MRR des chunks (EN)"),
    ("en", "seconds", "Temps du banc EN (s)"),
    ("fr", "rerank_pairs", "Paires rerankées, preuves RQ (FR)"),
    ("fr", "rerank_seconds", "Temps reranker, preuves RQ (FR, s)"),
    ("probes_fr", "rerank_seconds", "Temps reranker, sondes (FR, s)"),
    ("en", "avg_context_chars", "Contexte moyen (EN, car.)"),
    ("documents", "gold_complete_in_chunk", "Réponses entières dans un chunk"),
    ("documents", "gold_usable", "Réponses proposables au LLM"),
    ("documents", "near_quote_human_review_rate", "Citation presque exacte → relecture"),
    ("documents", "foreign_quote_rejected_rate", "Citation d'un autre article → rejet"),
    ("fr", "pair_hit_rate", "Couples trouvés (FR)"),
    ("en", "pair_hit_rate", "Couples trouvés (EN)"),
    ("fr", "pair_hit_rate_fulltext", "Couples texte intégral (FR)"),
    ("en", "pair_hit_rate_fulltext", "Couples texte intégral (EN)"),
    ("fr", "mrr", "MRR (FR)"),
    ("en", "mrr", "MRR (EN)"),
    ("fr", "gold_in_context", "Réponses dans le contexte (FR)"),
    ("en", "gold_in_context", "Réponses dans le contexte (EN)"),
    ("fr", "context_precision", "Précision du contexte@k (FR)"),
    ("en", "context_precision", "Précision du contexte@k (EN)"),
    ("fr", "context_precision_fulltext", "Précision du contexte@k, textes intégraux (FR)"),
    ("en", "context_precision_fulltext", "Précision du contexte@k, textes intégraux (EN)"),
    ("en", "avg_passages", "Passages par contexte (EN)"),
    ("en", "avg_passages_fulltext", "Passages par contexte, textes intégraux (EN)"),
    ("en", "oracle_evidence", "Preuves oracle (EN)"),
    ("en", "duplicate_quotes_across_rqs", "Phrases réutilisées entre RQ (EN)"),
    ("en", "avg_context_chars", "Contexte moyen, car. (EN)"),
    ("en", "budget_exhausted_rate", "Budget épuisé (EN)"),
    ("fr", "repair_success_rate", "Réparation quality→rag réussie (FR)"),
    ("en", "repair_success_rate", "Réparation quality→rag réussie (EN)"),
]


def _cell(value) -> str:
    if value is None:
        return "—"
    return f"{value:.0f}" if isinstance(value, float) and value >= 10 else str(value)


def render_report(entries: list[dict], live_checks: list[dict] | None = None) -> str:
    lines = [
        "# Métriques du RAG : impact de chaque changement",
        "",
        "Fichier régénéré par `python scripts/evaluate_rag.py --label \"...\"` à partir de "
        "`data/rag_benchmark/history.jsonl` (ne pas éditer à la main).",
        "",
        "Banc : `data/rag_benchmark/benchmark.json` (2 textes intégraux + 4 résumés réels, RQ en français et en "
        "anglais, phrases-réponses annotées). Le LLM est remplacé par un oracle qui choisit la phrase annotée "
        "*si elle lui est présentée* : les chiffres mesurent ce qui limite le LLM en amont (découpage, retrieval, "
        "filtres, vérification). Aucun appel LLM ni réseau.",
        "",
        "- **Couples trouvés** : couples (RQ, étude) ayant une réponse annotée, pour lesquels au moins une "
        "réponse figure parmi les phrases proposées au LLM.",
        "- **MRR** : moyenne de 1/rang de la première réponse parmi ces phrases (0 si absente).",
        "- **Réponses dans le contexte** : part des phrases annotées présentées au LLM (= rappel@k des phrases).",
        "- **Précision du contexte@k** : passages du contexte contenant une réponse annotée ÷ passages envoyés au "
        "LLM (couples annotés seulement). C'est un indicateur du bruit envoyé au LLM, pas une note : un résumé "
        "ne fait qu'un passage (précision 1 dès qu'il répond), la valeur utile est celle des textes intégraux.",
        "- **Réponses entières dans un chunk / proposables** : pertes dues au découpage, puis aux filtres de phrases.",
        "- **Réponse au rang 1 / dans le top 3, MRR des chunks** (lot 2) : classement de la 1re recherche sur TOUS "
        "les chunks du document, sans limite de top-k (le top 3 est ce qui entre dans le contexte).",
        "- **Temps du banc** : secondes de calcul pour la langue (CPU, cache des vecteurs compris).",
        "- **Sondes** (lot 2) : 10 questions sur les 2 textes intégraux (36 et 67 chunks), posées telles quelles en "
        "FR ou en EN, sans les termes anglais du plan : elles mesurent la recherche « par le sens ».",
        "",
    ]
    for start in range(0, len(COLUMNS), 8):
        block = COLUMNS[start:start + 8]
        lines += ["| Mesure | " + " | ".join(label for _, _, label in block) + " |",
                  "|---|" + "---:|" * len(block)]
        for entry in entries:
            metrics = entry["metrics"]
            cells = [_cell(metrics.get(group, {}).get(key)) for group, key, _ in block]
            config = metrics.get("config")
            name = f"{entry['label']} (`{entry['commit'] or '—'}`" + (f", {config})" if config else ")")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += render_live_checks(all_live_checks() if live_checks is None else live_checks)
    return "\n".join(lines)


def write_report(entries: list[dict], path: Path = REPORT_PATH, live_checks: list[dict] | None = None) -> Path:
    path.write_text(render_report(entries, live_checks), encoding="utf-8")
    return path


_SAFE = re.compile(r"\s+")


def summary(metrics: dict) -> str:
    """Résumé d'une ligne pour la console."""
    parts = [f"{label}={_cell(metrics.get(group, {}).get(key))}" for group, key, label in COLUMNS]
    return _SAFE.sub(" ", " · ".join(parts))
