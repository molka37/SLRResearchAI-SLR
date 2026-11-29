"""Preuves en parallèle : même résultat que le traitement séquentiel (identifiants, traces, rejets)."""

import threading
import time
from types import SimpleNamespace

from slrresearch.pipeline.slr_components import HashingEmbeddings, quote_extractor
from slrresearch.pipeline.slr_pipeline import evidence_stage
from slrresearch.rag.rag_artifacts import SourceDocument

QUESTIONS = [SimpleNamespace(identifier="RQ1", question="How do LLMs improve screening recall?"),
             SimpleNamespace(identifier="RQ2", question="Which human oversight is kept for validation?")]
DOCS = [SourceDocument(paper_id=f"D{i}", title=f"Étude D{i}",
                       pages=[f"Recall was 0.9{i} for few-shot prompting in study {i}. "
                              f"Human oversight remains important for validation in study {i}."]) for i in range(1, 7)]


def slow_extractor(question, context):
    time.sleep(0.01 * (hash(context) % 3))  # termine dans le désordre
    return quote_extractor(question, context)


def test_parallele_identique_au_sequentiel():
    sequential = evidence_stage(DOCS, QUESTIONS, embeddings=HashingEmbeddings(), extractor=slow_extractor)
    parallel = evidence_stage(DOCS, QUESTIONS, embeddings=HashingEmbeddings(), extractor=slow_extractor, max_workers=4)
    assert [e.model_dump() for e in parallel.items] == [e.model_dump() for e in sequential.items]
    assert parallel.traces == sequential.traces and parallel.rejected == sequential.rejected
    assert [e.id for e in parallel.items] == [f"E{i}" for i in range(1, len(parallel.items) + 1)]


def test_extractions_reellement_concurrentes():
    active, peak, lock = [0], [0], threading.Lock()

    def tracking(question, context):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return quote_extractor(question, context)

    evidence_stage(DOCS, QUESTIONS[:1], embeddings=HashingEmbeddings(), extractor=tracking, max_workers=4)
    assert peak[0] > 1
