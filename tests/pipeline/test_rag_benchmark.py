"""Banc d'évaluation du RAG : jeu de référence cohérent et seuils de non-régression (sans LLM ni réseau)."""

import pytest

from slrresearch.documents.text_cleaning import match_key
from slrresearch.pipeline import rag_benchmark as rb


@pytest.fixture(scope="module")
def bench():
    return rb.load_benchmark()


@pytest.fixture(scope="module")
def metrics(bench):
    return rb.evaluate(bench)


def test_chaque_reponse_annotee_figure_dans_son_document(bench):
    texts = {d.paper_id: match_key(" ".join(d.pages)) for d in bench.documents}
    for (rq_id, paper_id), fragments in bench.gold.items():
        assert rq_id in {q["rq_id"] for q in bench.questions}
        for fragment in fragments:
            assert match_key(fragment) in texts[paper_id], (rq_id, paper_id, fragment)


def test_questions_disponibles_en_francais_et_en_anglais(bench):
    assert all(q["fr"] and q["en"] and q["fr"] != q["en"] for q in bench.questions)


def test_seuils_de_non_regression(metrics):
    # Valeurs mesurées après le lot 1 (voir docs/RAG_METRIQUES.md) : une baisse signale une régression.
    assert metrics["documents"]["gold_usable"] == 1.0
    assert metrics["documents"]["near_quote_human_review_rate"] == 1.0
    assert metrics["documents"]["foreign_quote_rejected_rate"] == 1.0
    for language in ("fr", "en"):
        assert metrics[language]["pair_hit_rate"] >= 0.88, language
        assert metrics[language]["pair_hit_rate_fulltext"] == 1.0, language
        assert metrics[language]["repair_success_rate"] >= 0.5, language


def test_historique_et_rapport(tmp_path, metrics):
    history = tmp_path / "history.jsonl"
    rb.record("essai", metrics, history)
    rb.record("essai 2", metrics, history)
    entries = rb.load_history(history)
    report = rb.render_report(entries)
    assert [e["label"] for e in entries] == ["essai", "essai 2"]
    assert "| essai " in report and "Couples trouvés (FR)" in report


def test_repli_sans_modele_du_lot_2(bench):
    """Configuration live sans modèle dense (hachage) : poids de section adouci et mémoire de 6 chunks.
    Elle ne doit perdre aucun couple RQ et garder le gain mesuré sur les sondes anglaises (0,5 → 0,9)."""
    metrics = rb.evaluate(bench, rb.build_setup(section_strength=0.25, memory_limit=6))
    for language in ("fr", "en"):
        assert metrics[language]["pair_hit_rate"] == 1.0, language
    assert metrics["probes_en"]["rank_hit_at_3"] >= 0.9
    assert metrics["probes_fr"]["rank_hit_at_3"] >= 0.6
