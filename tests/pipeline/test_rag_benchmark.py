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


# --- Déterminisme : le banc ne doit pas dépendre du hachage des chaînes (PYTHONHASHSEED) -----------

def test_facettes_des_sondes_identiques_quelle_que_soit_la_graine_de_hachage():
    """Avec un `set`, l'ordre des mots de même longueur suivait PYTHONHASHSEED : les 3 mots-clés retenus,
    donc la 2e recherche de l'agent et le MRR des sondes (0,124 / 0,128), changeaient d'un passage à l'autre."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = ("import json; from slrresearch.pipeline.rag_benchmark import load_benchmark, question_facet; "
            "b = load_benchmark(); "
            "print(json.dumps([question_facet(q.identifier, q.question)[0].keywords "
            "for lang in ('fr', 'en') for q in b.probes_in(lang)]))")
    root = Path(__file__).parents[2]

    def keywords(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
        return subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True,
                              text=True, check=True).stdout

    assert keywords("7") == keywords("8") == keywords("10")  # 8 et 10 divergeaient de 7 avant la correction


def test_precision_du_contexte(metrics):
    for language in ("fr", "en"):
        value = metrics[language]["context_precision"]
        assert value is not None and 0 < value <= 1, language
        assert metrics[language]["avg_passages"] >= 1


def test_rejeux_reels_precision_rappel_abstentions(bench):
    """Rejeu Groq du lot 2 (enregistré) : 5 preuves conformes sur 7, 4 couples annotés sur 9, 9 abstentions
    correctes sur 9 ; avant : 2/4 et 2 couples seulement avec une preuve conforme."""
    rows = rb.live_check_metrics(rb.LIVE_CHECKS_DIR / "2026-11-29-lot2.json", bench)
    by_draw = {r["draw"]: r["metrics"] for r in rows}
    after, before = by_draw["après"], by_draw["avant (preuves du run)"]
    assert after["pairs"] == 18 and after["gold_pairs"] == 9
    assert (after["evidence_precision_strict"]["k"], after["evidence_precision_strict"]["n"]) == (5, 7)
    assert after["pair_recall_strict"]["k"] == 4 and after["abstention_accuracy"]["k"] == 9
    assert after["confusion"] == {"tp": 4, "fp": 0, "fn": 5, "tn": 9}
    assert before["confusion"] == {"tp": 2, "fp": 2, "fn": 5, "tn": 9}
    assert before["pair_recall_any"]["k"] == after["pair_recall_any"]["k"] == 4
    report = "\n".join(rb.render_live_checks(rb.all_live_checks(bench=bench)))
    assert "0,71 (5/7 ; IC95 0,36–0,92)" in report
    assert report.count("avant (preuves du run)") == 1  # même run de départ : une seule ligne « avant »
