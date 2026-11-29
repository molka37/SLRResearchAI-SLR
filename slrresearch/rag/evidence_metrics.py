"""Précision, rappel et matrice de confusion des preuves, par couple (RQ, étude).

Ces mesures portent sur les preuves RÉELLEMENT retenues (rejeu live avec le LLM), comparées aux phrases
annotées du banc. Le banc à oracle ne peut pas les donner : l'oracle choisit toujours la phrase annotée.

Une cellule de la matrice par couple :
- VP : le couple a une réponse annotée et reçoit au moins une preuve conforme à l'annotation ;
- FP : preuve sur un couple sans réponse annotée, ou preuve(s) toutes non conformes sur un couple annoté ;
- FN : abstention alors qu'une réponse annotée existe ;
- VN : abstention correcte sur un couple sans réponse annotée.

Les effectifs sont petits (9 couples annotés : un couple pèse 0,11) : chaque taux est donné avec k, n et
un intervalle de confiance à 95 % de Wilson.
"""

from __future__ import annotations

from slrresearch.core.stats import format_proportion, proportion  # noqa: F401 - réexport (rapports du RAG)


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def pair_confusion(items: list[dict], gold_pairs: set[tuple[str, str]],
                   all_pairs: set[tuple[str, str]]) -> dict:
    """Métriques des preuves retenues.

    `items` : preuves retenues, chacune avec `rq`, `paper`, `gold` (conforme à l'annotation) et, si mesurés,
    `off_topic` (avis du juge LLM : None = pertinente) et `human_valid` (validation humaine : True/False).
    `gold_pairs` : couples ayant une réponse annotée ; `all_pairs` : tous les couples évalués (RQ × études).
    """
    all_pairs = set(all_pairs) | set(gold_pairs) | {(i["rq"], i["paper"]) for i in items}
    by_pair: dict[tuple[str, str], list[dict]] = {}
    for item in items:
        by_pair.setdefault((item["rq"], item["paper"]), []).append(item)

    tp = fp = fn = tn = 0
    for pair in all_pairs:
        found = by_pair.get(pair, [])
        if pair in gold_pairs:
            if any(i["gold"] for i in found):
                tp += 1
            elif found:
                fp += 1  # preuve(s) présentée(s), aucune conforme
            else:
                fn += 1
        elif found:
            fp += 1
        else:
            tn += 1

    # Rappel = VP ÷ couples annotés : un couple annoté qui reçoit une preuve non conforme (compté FP) reste
    # une réponse manquée ; VP / (VP + FN) l'ignorerait et serait trop optimiste.
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, len(gold_pairs))
    f1 = round(2 * precision * recall / (precision + recall), 3) if precision and recall else (
        0.0 if precision is not None and recall is not None else None)
    non_gold = all_pairs - gold_pairs
    metrics = {
        "evidence": len(items),
        "pairs": len(all_pairs),
        "gold_pairs": len(gold_pairs),
        # Précision des preuves (par preuve) : conformes à l'annotation ÷ preuves retenues.
        "evidence_precision_strict": proportion(sum(bool(i["gold"]) for i in items), len(items)),
        # Rappel par couple : couples annotés recevant au moins une preuve (quelle qu'elle soit) …
        "pair_recall_any": proportion(sum(bool(by_pair.get(p)) for p in gold_pairs), len(gold_pairs)),
        # … et au moins une preuve CONFORME (= VP ÷ couples annotés : rappel de la matrice).
        "pair_recall_strict": proportion(sum(any(i["gold"] for i in by_pair.get(p, [])) for p in gold_pairs),
                                         len(gold_pairs)),
        # Exactitude des abstentions (spécificité) : couples sans réponse annotée laissés sans preuve.
        "abstention_accuracy": proportion(sum(not by_pair.get(p) for p in non_gold), len(non_gold)),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "pair_precision": proportion(tp, tp + fp),
        "pair_f1": f1,
        "pair_accuracy": proportion(tp + tn, len(all_pairs)),
    }
    if any("off_topic" in i for i in items):
        # Précision relâchée, juge LLM : preuves non jugées hors sujet (proxy, pas une validation humaine).
        metrics["evidence_precision_relaxed_llm"] = proportion(sum(not i.get("off_topic") for i in items), len(items))
    judged = [i for i in items if i.get("human_valid") is not None]
    if judged:
        # Précision relâchée, humaine : une phrase non annotée peut être une bonne preuve.
        metrics["evidence_precision_relaxed_human"] = proportion(
            sum(bool(i["gold"] or i["human_valid"]) for i in judged), len(judged))
    return metrics

