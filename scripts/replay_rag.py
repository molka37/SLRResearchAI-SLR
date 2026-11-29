"""Test RÉEL de la seule étape RAG (preuves) sur les artefacts d'un run live : appels Groq.

Rejoue `evidence_stage` avec les composants live (facettes LLM, extracteur par phrases) sur les documents,
résumés de repli et RQ du run, puis compare à ses anciennes preuves : nombre, textes intégraux, accord avec
les réponses annotées du banc (`data/rag_benchmark/benchmark.json`) et avis du juge de pertinence (1 appel).

    python scripts/replay_rag.py runs/20261125-134636-live data/rag_benchmark/live_checks/<date>.json

Coût : ~1 appel par RQ (facettes) + 1 par couple (RQ, étude) + 1 (juge), parfois un repli JSON ; le cache
`.cache/llm/` rend une relance identique gratuite. Le plan de requêtes est la décomposition enregistrée du
banc (mêmes RQ) : ce script ne vaut que pour le run du banc ou un run du même sujet.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
repo = Path(__file__).resolve().parents[1]
run_dir, out = map(Path, sys.argv[1:3])
sys.path.insert(0, str(repo))

from slrresearch.documents.text_cleaning import match_key
from slrresearch.pipeline.rag_benchmark import benchmark_query_plan, load_benchmark
from slrresearch.pipeline.slr_components import build_live_components
from slrresearch.pipeline.slr_pipeline import abstract_fallback_documents, evidence_stage, rq_retrieval_queries
from slrresearch.pipeline.slr_quality import build_llm_relevance_checker
from slrresearch.rag.evidence_metrics import pair_confusion
from slrresearch.rag.rag_artifacts import DocumentManifest, load_rag_handoff
from slrresearch.screening.artifacts import SearchArtifact

art = run_dir / "artifacts"
documents, _ = load_rag_handoff(art)
search = SearchArtifact.model_validate_json((art / "search_results.json").read_text(encoding="utf-8"))
papers = {p.id: p for p in search.papers}
manifest = DocumentManifest.model_validate_json((art / "document_manifest.json").read_text(encoding="utf-8"))
abstracts = abstract_fallback_documents(manifest, papers)
documents = documents + abstracts
plan = json.loads((art / "search_plan.json").read_text(encoding="utf-8"))
questions = [SimpleNamespace(identifier=q["identifier"], question=q["question"]) for q in plan["questions"]]

components = build_live_components(cache_dir=repo / ".cache" / "llm")
bench = load_benchmark()
query_plan = benchmark_query_plan(bench)  # décomposition réelle enregistrée des mêmes RQ : 0 appel
outcome = evidence_stage(
    documents, questions, embeddings=components.embeddings, extractor=components.extractor,
    facet_provider=components.facet_provider, decider=components.decider,
    paper_urls={p.id: p.url for p in search.papers}, paper_years={p.id: p.year for p in search.papers},
    abstract_only={d.paper_id for d in abstracts}, k=components.top_k,
    retrieval_queries=rq_retrieval_queries(questions, query_plan), max_evidence_per_pair=components.evidence_per_pair,
    retrieval=components.retrieval, memory_limit=components.evidence_memory,
    chunk_size=components.chunk_size, chunk_overlap=components.chunk_overlap,
)

gold = {pair: [match_key(f) for f in fs] for pair, fs in bench.gold.items()}


def is_gold(item):
    return any(k in match_key(item["text"]) for k in gold.get((item["rq_id"], item["paper_id"]), []))


new_items = [e.model_dump() for e in outcome.items]
old_items = json.loads((art / "slr_evidence.json").read_text(encoding="utf-8"))["evidence"]

checker = build_llm_relevance_checker(components.model)
claims = [{"id": e["id"], "rq_id": e["rq_id"], "question": e["research_question"], "text": e["finding"],
           "evidence_quote": e["text"]} for e in new_items]
off_topic = checker(claims) if claims else {}
old_claims = [{"id": f"O{i}", "rq_id": e["rq_id"], "question": e["research_question"], "text": e["finding"],
               "evidence_quote": e["text"]} for i, e in enumerate(old_items, 1)]
old_off = checker(old_claims) if old_claims else {}


def summary(items, off):
    pairs = {(e["rq_id"], e["paper_id"]) for e in items}
    return {
        "evidence": len(items),
        "fulltext_evidence": sum(e["source"] == "fulltext" for e in items),
        "pairs_with_evidence": len(pairs),
        "gold_pairs_answered": len(pairs & set(gold)),
        "evidence_matching_gold": sum(is_gold(e) for e in items),
        "judged_off_topic": len(off),
        "rqs_covered": len({e["rq_id"] for e in items}),
    }


report = {
    "config": {"embeddings": getattr(components.embeddings, "model_name", "hachage"),
               "retrieval": components.retrieval.label if components.retrieval else "bm25",
               "evidence_memory": components.evidence_memory, "chunk_size": components.chunk_size},
    "before": summary(old_items, old_off), "after": summary(new_items, off_topic),
    "after_rejected": [{k: r[k] for k in ("rq_id", "paper_id", "status", "reason")} for r in outcome.rejected],
    "after_items": [{"id": e["id"], "rq": e["rq_id"], "paper": e["paper_id"], "source": e["source"], "page": e["page"],
                     "gold": is_gold(e), "off_topic": off_topic.get(e["id"]), "quote": e["text"], "finding": e["finding"]}
                    for e in new_items],
    "before_items": [{"rq": e["rq_id"], "paper": e["paper_id"], "gold": is_gold(e), "off_topic": old_off.get(f"O{i}"),
                      "quote": e["text"][:160]} for i, e in enumerate(old_items, 1)],
}
# Précision, rappel par couple, abstentions et matrice de confusion (repris dans docs/RAG_METRIQUES.md).
all_pairs = {(q.identifier, d.paper_id) for q in questions for d in documents}
report["metrics"] = {name: pair_confusion(report[f"{name}_items"], set(gold), all_pairs) for name in ("before", "after")}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"config": report["config"], "before": report["before"], "after": report["after"],
                  "metrics": report["metrics"]}, ensure_ascii=False, indent=1))
