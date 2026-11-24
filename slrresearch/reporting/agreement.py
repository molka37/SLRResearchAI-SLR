"""Accord inter-évaluateurs : kappa de Cohen entre le screening A (règles) et B (LLM)."""

from __future__ import annotations

from collections import Counter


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
