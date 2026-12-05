"""Profilage de l'étape preuves (RAG) d'un run live, SANS appel Groq : où part le temps ?

Rejoue `evidence_stage` avec les composants live (embeddings denses, reranker, MMR, extracteur par phrases)
sur les documents et les RQ du run. Les réponses LLM viennent UNIQUEMENT du cache disque `.cache/llm/` :
un appel absent du cache est refusé (le couple est marqué en erreur) au lieu de partir chez Groq. Tant que
le retrieval choisit les mêmes passages que pendant le run, les prompts sont identiques et tout est servi
par le cache : le temps mesuré est donc celui du RAG lui-même (retrieval, modèles locaux, vérification).

    python scripts/profile_rag.py runs/<run> [--cold] [--workers N] [--out profil.json]

`--cold` : caches d'embeddings et de reranking vides (dossier temporaire), comme pour un corpus neuf.
`--prewarm` : préchauffage du cache dense fait AVANT (en live, pendant les téléchargements) : son temps est
mesuré à part (`prewarm_s`), `evidence_stage_s` est alors ce qui reste à attendre après l'étape documents.
Sortie : temps total, temps cumulé par composant, et une empreinte des preuves (identiques d'une version
du code à l'autre = mêmes performances).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))

from slrresearch.core.budget import BudgetExceeded  # noqa: E402


class CacheOnly:
    """« Budget » qui refuse tout appel réel : seules les réponses du cache disque sont servies."""

    used = refused = 0

    def spend(self) -> None:
        self.refused += 1
        raise BudgetExceeded("profilage : réponse absente du cache LLM, appel Groq refusé")

    def summary(self) -> dict:
        return {"max_calls": 0, "used": 0, "refused": self.refused}


class Timers:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self._lock = threading.Lock()

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                with self._lock:
                    self.seconds[name] += time.perf_counter() - start
                    self.calls[name] += 1
        return timed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--cold", action="store_true", help="caches d'embeddings et de reranking vides")
    parser.add_argument("--prewarm", action="store_true",
                        help="encode d'abord les textes intégraux, comme pendant les téléchargements de l'étape documents")
    parser.add_argument("--workers", type=int, default=None, help="défaut : valeur du live")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from slrresearch.core.cache import DiskCache
    from slrresearch.core.config import Settings, build_model
    from slrresearch.core.llm import JsonFallbackModel
    from slrresearch.pipeline import slr_components as sc
    from slrresearch.pipeline.human_feedback import ReviewPolicy, feedback_store
    from slrresearch.pipeline.slr_pipeline import abstract_fallback_documents, evidence_stage, rq_retrieval_queries
    from slrresearch.pipeline.stages.evidence import build_llm_facet_provider, grounded_extractor
    from slrresearch.protocol.query_planning import QueryPlan
    from slrresearch.rag.rag_artifacts import DocumentManifest, load_rag_handoff
    from slrresearch.rag.sentence_extractor import build_sentence_extractor
    from slrresearch.screening.artifacts import SearchArtifact

    art = args.run_dir / "artifacts"
    documents, _ = load_rag_handoff(art)
    search = SearchArtifact.model_validate_json((art / "search_results.json").read_text(encoding="utf-8"))
    papers = {p.id: p for p in search.papers}
    manifest = DocumentManifest.model_validate_json((art / "document_manifest.json").read_text(encoding="utf-8"))
    abstracts = abstract_fallback_documents(manifest, papers)
    documents = documents + abstracts
    plan = json.loads((art / "search_plan.json").read_text(encoding="utf-8"))
    questions = [SimpleNamespace(identifier=q["identifier"], question=q["question"]) for q in plan["questions"]]
    query_plan = QueryPlan.model_validate(plan["query_plan"]) if plan.get("query_plan") else None

    timers = Timers()
    start = time.perf_counter()
    cache_dir = Path(tempfile.mkdtemp(prefix="rag-profile-")) if args.cold else sc.EMBEDDINGS_CACHE_DIR
    embeddings, retrieval = sc.build_live_retrieval(cache_dir=cache_dir)
    if hasattr(embeddings, "_encode"):
        embeddings._encode = timers.wrap("embeddings (encodage + cache)", embeddings._encode)
    if retrieval.reranker is not None:
        from dataclasses import replace
        retrieval = replace(retrieval, reranker=timers.wrap("reranker (cross-encoder + cache)", retrieval.reranker))
    model = JsonFallbackModel(build_model(Settings()), cache=DiskCache(repo / ".cache" / "llm"), budget=CacheOnly())
    extractor = timers.wrap("extracteur LLM (cache)", grounded_extractor(build_sentence_extractor(
        model, max_picks=sc.MAX_EVIDENCE_PER_PAIR)))
    facet_provider = timers.wrap("facettes LLM (cache)", build_llm_facet_provider(model))
    setup = time.perf_counter() - start

    import slrresearch.pipeline.stages.evidence as ev
    prewarm = 0.0
    if args.prewarm:
        start = time.perf_counter()
        for doc in documents:
            if doc.paper_id not in {d.paper_id for d in abstracts}:
                ev.prewarm_dense_cache(embeddings, retrieval, doc.paper_id, doc.pages, sc.LIVE_CHUNK_SIZE)
        prewarm = time.perf_counter() - start
    original_retrieval = ev.run_adaptive_retrieval
    ev.run_adaptive_retrieval = timers.wrap("retrieval total (agent)", original_retrieval)
    start = time.perf_counter()
    outcome = evidence_stage(
        documents, questions, embeddings=embeddings, extractor=extractor, facet_provider=facet_provider,
        decider=sc.controlled_decider, paper_urls={p.id: p.url for p in search.papers},
        paper_years={p.id: p.year for p in search.papers}, abstract_only={d.paper_id for d in abstracts},
        k=ev.EVIDENCE_TOP_K, review_policy=ReviewPolicy.from_store(feedback_store()),
        retrieval_queries=rq_retrieval_queries(questions, query_plan), max_evidence_per_pair=sc.MAX_EVIDENCE_PER_PAIR,
        retrieval=retrieval, memory_limit=sc.LIVE_EVIDENCE_MEMORY, chunk_size=sc.LIVE_CHUNK_SIZE,
        max_workers=args.workers or sc.LIVE_EVIDENCE_WORKERS,
    )
    total = time.perf_counter() - start
    ev.run_adaptive_retrieval = original_retrieval

    items = [{"id": e.id, "rq": e.rq_id, "paper": e.paper_id, "quote": e.text} for e in outcome.items]
    selected = [(t["rq_id"], t["paper_id"], [c["chunk_id"] for c in t.get("selected", [])]) for t in outcome.traces]
    old = json.loads((art / "slr_evidence.json").read_text(encoding="utf-8"))["evidence"]
    report = {
        "run": args.run_dir.name, "cold": args.cold, "workers": args.workers or sc.LIVE_EVIDENCE_WORKERS,
        "pairs": len(outcome.traces), "setup_s": round(setup, 2), "prewarm_s": round(prewarm, 2), "evidence_stage_s": round(total, 2),
        "components_s": {k: round(v, 2) for k, v in sorted(timers.seconds.items(), key=lambda kv: -kv[1])},
        "calls": dict(timers.calls),
        "llm_cache_misses_refused": model.budget.refused if hasattr(model, "budget") else None,
        "errors": len(outcome.errors),
        "evidence": len(items),
        "same_as_run": [(i["rq"], i["paper"], i["quote"]) for i in items] == [(e["rq_id"], e["paper_id"], e["text"]) for e in old],
        "evidence_fingerprint": hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()[:16],
        "selection_fingerprint": hashlib.sha256(json.dumps(selected).encode()).hexdigest()[:16],
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**report, "items": items, "selected": selected}, ensure_ascii=False, indent=1),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
