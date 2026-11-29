"""Précision, rappel, abstentions et matrice de confusion des preuves ; intervalle de Wilson."""

import pytest

from slrresearch.core.stats import format_proportion, proportion, wilson_interval
from slrresearch.rag.evidence_metrics import pair_confusion

GOLD = {("RQ1", "A"), ("RQ1", "B"), ("RQ2", "A")}
ALL = {(rq, p) for rq in ("RQ1", "RQ2") for p in ("A", "B")}  # 3 couples annotés, 1 sans réponse


def item(rq, paper, gold, **extra):
    return {"rq": rq, "paper": paper, "gold": gold, **extra}


def test_wilson_reste_dans_zero_un_et_encadre_la_proportion():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(5, 7)
    assert low < 5 / 7 < high
    assert wilson_interval(9, 9)[1] == 1.0 and wilson_interval(9, 9)[0] == pytest.approx(0.701, abs=1e-3)
    assert wilson_interval(0, 4)[0] == 0.0


def test_format_proportion_donne_effectif_et_intervalle():
    assert format_proportion(proportion(5, 7)) == "0,71 (5/7 ; IC95 0,36–0,92)"
    assert format_proportion(proportion(0, 0)) == "—"


def test_matrice_par_couple():
    items = [
        item("RQ1", "A", True), item("RQ1", "A", False),  # VP (au moins une preuve conforme)
        item("RQ1", "B", False),                           # FP : couple annoté, preuve non conforme
        item("RQ2", "B", False, off_topic="hors sujet"),   # FP : couple sans réponse annotée
    ]                                                      # RQ2 × A : FN (abstention)
    m = pair_confusion(items, GOLD, ALL)
    assert m["confusion"] == {"tp": 1, "fp": 2, "fn": 1, "tn": 0}
    assert m["evidence_precision_strict"]["value"] == 0.25
    assert m["pair_recall_any"]["k"] == 2 and m["pair_recall_strict"]["k"] == 1
    # Rappel = VP ÷ couples annotés (le couple à preuve non conforme reste manqué).
    assert m["pair_recall_strict"]["value"] == pytest.approx(0.333, abs=1e-3)
    assert m["abstention_accuracy"] == {"k": 0, "n": 1, "value": 0.0, "ci95": wilson_interval(0, 1)}
    assert m["pair_precision"]["value"] == pytest.approx(0.333, abs=1e-3)
    assert m["pair_f1"] == pytest.approx(0.333, abs=1e-3)
    assert m["evidence_precision_relaxed_llm"]["k"] == 3
    assert "evidence_precision_relaxed_human" not in m


def test_abstention_parfaite_et_validation_humaine():
    items = [item("RQ1", "A", True), item("RQ2", "A", False, human_valid=True)]
    m = pair_confusion(items, GOLD, ALL)
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert m["abstention_accuracy"]["value"] == 1.0
    # Précision relâchée humaine : une phrase non annotée validée par l'humain compte comme bonne.
    assert m["evidence_precision_relaxed_human"] == proportion(1, 1)
    assert m["evidence_precision_strict"]["value"] == 0.5


def test_aucune_preuve():
    m = pair_confusion([], GOLD, ALL)
    assert m["confusion"] == {"tp": 0, "fp": 0, "fn": 3, "tn": 1}
    assert m["evidence_precision_strict"]["value"] is None and m["pair_f1"] is None
