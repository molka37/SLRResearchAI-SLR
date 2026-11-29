"""Accord inter-évaluateurs : kappa de Cohen entre le screening A (règles) et B (LLM)."""

from __future__ import annotations

from collections import Counter

from slrresearch.core.stats import proportion


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    """Kappa de Cohen entre deux séries de décisions alignées.

    kappa = (po - pe) / (1 - pe), où po est l'accord observé et pe l'accord attendu par hasard.
    Retourne None quand il n'est pas défini : séries vides, longueurs différentes, ou pe == 1
    (les deux évaluateurs n'utilisent qu'une seule catégorie identique : aucune information).
    """
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    pe = sum(count_a[c] * count_b[c] for c in set(count_a) | set(count_b)) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1 - pe)


def interpret_kappa(kappa: float | None) -> str:
    """Échelle de Landis & Koch (1977), usage courant en revue systématique."""
    if kappa is None:
        return "non défini"
    if kappa < 0:
        return "inférieur au hasard"
    for limit, label in ((0.20, "faible"), (0.40, "passable"), (0.60, "modéré"), (0.80, "substantiel")):
        if kappa <= limit:
            return label
    return "quasi parfait"


def screening_vs_human(details: list[dict], positive: str = "include") -> dict:
    """Précision et rappel du screening LLM (décision B) face à la décision humaine finale.

    Seuls les cas tranchés par un humain (`decided_by == "human"`) servent de référence. Ces cas sont des
    désaccords ou des incertitudes : l'échantillon est biaisé vers les cas difficiles, ce n'est pas un
    échantillon aléatoire du corpus. Une décision LLM « uncertain » compte comme non incluse.
    """
    cases = [d for d in details if d.get("decided_by") == "human" and d.get("b_decision") and d.get("final_decision")]
    tp = sum(d["b_decision"] == positive and d["final_decision"] == positive for d in cases)
    fp = sum(d["b_decision"] == positive and d["final_decision"] != positive for d in cases)
    fn = sum(d["b_decision"] != positive and d["final_decision"] == positive for d in cases)
    tn = len(cases) - tp - fp - fn
    precision, recall = proportion(tp, tp + fp), proportion(tp, tp + fn)
    p, r = precision["value"], recall["value"]
    return {
        "human_decided_cases": len(cases),
        "llm_uncertain": sum(d["b_decision"] == "uncertain" for d in cases),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": round(2 * p * r / (p + r), 3) if p and r else (0.0 if p is not None and r is not None else None),
        "kappa": (round(k, 4) if (k := cohen_kappa([d["b_decision"] for d in cases],
                                                    [d["final_decision"] for d in cases])) is not None else None),
    }
