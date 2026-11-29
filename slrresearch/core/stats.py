"""Proportions avec effectif et intervalle de confiance, pour des mesures sur de petits échantillons."""

from __future__ import annotations

from math import sqrt


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Intervalle de Wilson d'une proportion k/n (reste valable pour k = 0 ou k = n, contrairement à Wald)."""
    if n <= 0:
        return None
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def proportion(k: int, n: int) -> dict:
    """Taux avec son effectif et son intervalle de confiance à 95 % : {"k", "n", "value", "ci95"}."""
    return {"k": k, "n": n, "value": round(k / n, 3) if n else None, "ci95": wilson_interval(k, n)}


def format_proportion(value: dict | None) -> str:
    """« 0,71 (5/7 ; IC95 0,36–0,92) » ; « — » si non mesuré."""
    if not value or value.get("value") is None:
        return "—"
    low, high = value["ci95"]

    def fr(x: float) -> str:
        return f"{x:.2f}".replace(".", ",")

    return f"{fr(value['value'])} ({value['k']}/{value['n']} ; IC95 {fr(low)}–{fr(high)})"
