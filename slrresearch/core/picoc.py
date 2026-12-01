"""Contrat PICOC du protocole (Population, Intervention, Comparaison, Résultat, Contexte).

Le PICOC (Petticrew & Roberts 2006, repris par Kitchenham & Charters 2007 pour les SLR) structure le
périmètre d'une revue. Il est partagé par le cadrage (qui le construit) et la sélection (qui s'en sert
comme critères d'éligibilité) : il vit donc dans `core/`, sans dépendance vers une étape métier.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Ordre canonique et libellés affichés (rapport, interface, prompt de sélection).
PICOC_ELEMENTS: tuple[str, ...] = ("population", "intervention", "comparison", "outcome", "context")
PICOC_LABELS = {
    "population": "Population (P)",
    "intervention": "Intervention (I)",
    "comparison": "Comparaison (C)",
    "outcome": "Résultat (O)",
    "context": "Contexte (C)",
}
# Sans population ni intervention, une étude ne peut pas être jugée dans le périmètre ; comparaison,
# résultat et contexte sont souvent implicites (Kitchenham & Charters les jugent facultatifs).
REQUIRED_ELEMENTS: tuple[str, ...] = ("population", "intervention")


class PicocTerm(BaseModel):
    """Un concept rattaché à un élément PICOC, avec les RQ qui le mobilisent."""

    label: str
    terms: list[str] = Field(default_factory=list, description="Formulations anglaises, forme canonique d'abord")
    essential: bool = False
    rq_ids: list[str] = Field(default_factory=list)


class Picoc(BaseModel):
    population: list[PicocTerm] = Field(default_factory=list)
    intervention: list[PicocTerm] = Field(default_factory=list)
    comparison: list[PicocTerm] = Field(default_factory=list)
    outcome: list[PicocTerm] = Field(default_factory=list)
    context: list[PicocTerm] = Field(default_factory=list)
    rq_coverage: dict[str, list[str]] = Field(
        default_factory=dict, description="Éléments PICOC couverts par chaque RQ"
    )
    source: str = Field(default="query_plan", description="Origine : query_plan (dérivé des concepts) ou manual")

    def element(self, name: str) -> list[PicocTerm]:
        return getattr(self, name)

    def missing(self) -> list[str]:
        """Éléments sans aucun concept dans le protocole."""
        return [name for name in PICOC_ELEMENTS if not self.element(name)]

    def rq_missing_required(self) -> dict[str, list[str]]:
        """RQ auxquelles manque un élément indispensable (population ou intervention)."""
        return {
            rq: missing for rq, covered in self.rq_coverage.items()
            if (missing := [e for e in REQUIRED_ELEMENTS if e not in covered])
        }

    def is_empty(self) -> bool:
        return all(not self.element(name) for name in PICOC_ELEMENTS)

    def screening_criteria(self, max_terms: int = 3) -> str:
        """Bloc de critères d'éligibilité lisible par le LLM de sélection (éléments renseignés seulement)."""
        lines = []
        for name in PICOC_ELEMENTS:
            items = self.element(name)
            if not items:
                continue
            parts = []
            for item in items:
                synonyms = ", ".join(item.terms[:max_terms]) or item.label
                parts.append(f"{item.label} ({synonyms})" if synonyms.lower() != item.label.lower() else item.label)
            lines.append(f"- {PICOC_LABELS[name]} : " + " ; ".join(parts))
        return "\n".join(lines)
