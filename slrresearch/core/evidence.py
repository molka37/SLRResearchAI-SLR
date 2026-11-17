"""Contrat partagé d'une preuve vérifiée (produite au TD06, lue aux TD07 et TD08).

Il vit dans `core/` pour que `synthesis/` et `quality/` le partagent sans dépendre l'un de l'autre.
"""

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    id: str
    rq_id: str
    paper_id: str
    research_question: str = ""
    paper_title: str = ""
    year: int = 0
    study_design: str = ""
    sample: str = ""
    models: list[str] = Field(default_factory=list)
    finding: str = ""
    text: str
    limitation: str = ""
    source_url: str = ""
    facets: list[str]
    page: int = Field(ge=1)
    # « fulltext » : phrase du PDF ; « abstract » : phrase du résumé (texte intégral indisponible).
    source: str = "fulltext"
