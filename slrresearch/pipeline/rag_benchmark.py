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
from dataclasses import dataclass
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
    grounded_extractor,
    make_evidence_repairer,
    rq_retrieval_queries,
)
from slrresearch.protocol.query_planning import build_query_plan
from slrresearch.protocol.query_planning.runner import DEFAULT_TOPIC, SavedResponseModel, load_decomposition
from slrresearch.rag.agentic_rag import controlled_decider
from slrresearch.rag.rag_artifacts import SourceDocument
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_context, verify_evidence
from slrresearch.rag.sentence_extractor import BLOCK, candidate_sentences, split_sentences

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT / "data" / "rag_benchmark" / "benchmark.json"
HISTORY_PATH = ROOT / "data" / "rag_benchmark" / "history.jsonl"
REPORT_PATH = ROOT / "docs" / "RAG_METRIQUES.md"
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

    def questions_in(self, language: str) -> list:
        return [SimpleNamespace(identifier=q["rq_id"], question=q[language]) for q in self.questions]


def load_benchmark(path: Path = BENCHMARK_PATH) -> Benchmark:
    data = json.loads(path.read_text(encoding="utf-8"))
    documents = [SourceDocument(paper_id=d["paper_id"], title=d["title"], pages=d["pages"]) for d in data["docs"]]
    return Benchmark(
        topic=data["topic"],
        questions=data["questions"],
        documents=documents,
        sources={d["paper_id"]: d["source"] for d in data["docs"]},
        gold={(g["rq_id"], g["paper_id"]): g["fragments"] for g in data["gold"]},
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
        ranks = [i for i, c in enumerate(candidates, 1) if any(k in match_key(c.text) for k in keys)]
        self.records.append({
            "rq_id": rq_id, "paper_id": paper_id, "context_chars": len(context), "candidates": len(candidates),
            "rank": ranks[0] if ranks else None, "visible": _hits(keys, [c.text for c in candidates]),
        })
        picks = [
            ProposedEvidence(answer=c.text, supporting_quote=c.text, paper_id=c.paper_id, chunk_id=c.chunk_id, page=c.page)
            for c in (candidates[rank - 1] for rank in ranks[: self.max_picks])
        ]
        if self.max_picks > 1:  # même contrat que l'extracteur par phrases en mode multiple
            return picks
        return picks[0] if picks else ProposedEvidence(answer="", supporting_quote="", paper_id=paper_id,
                                                        chunk_id=first["chunk"], page=int(first["page"]))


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


def benchmark_query_plan(bench: Benchmark):
    return build_query_plan(SavedResponseModel(load_decomposition(QUERY_PLAN_DECOMPOSITION)), DEFAULT_TOPIC,
                            bench.questions_in("en"))


def stage_options(bench: Benchmark, language: str) -> dict:
    """Paramètres de `evidence_stage` identiques au mode live (hors LLM : décideur et facettes déterministes)."""
    questions = bench.questions_in(language)
    return {
        "retrieval_queries": rq_retrieval_queries(questions, benchmark_query_plan(bench)),
        "embeddings": build_local_embeddings(),
        "facet_provider": default_facet_provider,
        "decider": controlled_decider,
        "abstract_only": {pid for pid, source in bench.sources.items() if source == "abstract"},
        "chunk_size": EVIDENCE_CHUNK_SIZE,
        "chunk_overlap": EVIDENCE_CHUNK_OVERLAP,
        "k": EVIDENCE_TOP_K,
        "max_evidence_per_pair": MAX_EVIDENCE_PER_PAIR,
    }


def evaluate_language(bench: Benchmark, language: str) -> dict:
    questions = bench.questions_in(language)
    options = stage_options(bench, language)
    oracle = OracleExtractor(bench.gold, {q.question: q.identifier for q in questions},
                             max_picks=options["max_evidence_per_pair"])
    outcome = evidence_stage(bench.documents, questions, extractor=grounded_extractor(oracle), **options)

    records = list(oracle.records)  # avant la réparation simulée, qui rappelle l'oracle
    gold_records = [r for r in records if (r["rq_id"], r["paper_id"]) in bench.gold]
    fulltext = [r for r in gold_records if bench.sources[r["paper_id"]] == "fulltext"]
    fragments = sum(len(bench.gold[(r["rq_id"], r["paper_id"])]) for r in gold_records)
    quotes: dict[str, set[str]] = {}
    for item in outcome.items:
        quotes.setdefault(match_key(item.text), set()).add(item.rq_id)
    repairs = _repair_diagnostics(bench, questions, outcome, oracle, options)
    return {
        **repairs,
        "pairs_with_gold": len(bench.gold),
        "pair_hit_rate": _rate(sum(r["rank"] is not None for r in gold_records), len(bench.gold)),
        "pair_hit_rate_fulltext": _rate(sum(r["rank"] is not None for r in fulltext),
                                        sum(bench.sources[pid] == "fulltext" for _, pid in bench.gold)),
        "gold_in_context": _rate(sum(len(r["visible"]) for r in gold_records), fragments),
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
        bench.documents, questions, outcome.items, embeddings=options["embeddings"],
        extractor=grounded_extractor(oracle), facets_by_rq=outcome.facets_by_rq, decider=options["decider"],
        retrieval_queries=options["retrieval_queries"], abstract_only=options["abstract_only"], k=options["k"],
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


def evaluate(bench: Benchmark | None = None) -> dict:
    bench = bench or load_benchmark()
    options = stage_options(bench, "en")
    return {
        "documents": _document_diagnostics(bench, options["chunk_size"], options["chunk_overlap"]),
        **{language: evaluate_language(bench, language) for language in LANGUAGES},
    }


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


def render_report(entries: list[dict]) -> str:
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
        "- **Réponses dans le contexte** : part des phrases annotées présentées au LLM.",
        "- **Réponses entières dans un chunk / proposables** : pertes dues au découpage, puis aux filtres de phrases.",
        "",
    ]
    for start in range(0, len(COLUMNS), 8):
        block = COLUMNS[start:start + 8]
        lines += ["| Mesure | " + " | ".join(label for _, _, label in block) + " |",
                  "|---|" + "---:|" * len(block)]
        for entry in entries:
            metrics = entry["metrics"]
            cells = [_cell(metrics.get(group, {}).get(key)) for group, key, _ in block]
            lines.append(f"| {entry['label']} (`{entry['commit'] or '—'}`) | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def write_report(entries: list[dict], path: Path = REPORT_PATH) -> Path:
    path.write_text(render_report(entries), encoding="utf-8")
    return path


_SAFE = re.compile(r"\s+")


def summary(metrics: dict) -> str:
    """Résumé d'une ligne pour la console."""
    parts = [f"{label}={_cell(metrics.get(group, {}).get(key))}" for group, key, label in COLUMNS]
    return _SAFE.sub(" ", " · ".join(parts))
