"""Humain dans la boucle du RAG : cas douteux, décisions humaines et leur mémoire (contrat partagé).

On ne demande PAS à l'humain de tout relire : seulement les cas où deux contrôles automatiques se
contredisent, signe que le RAG se trompe probablement :

- `near_quote` : la phrase proposée n'est pas exacte mais presque (vérification ni « exacte » ni « absente ») ;
- `quality_flag` : le RAG a sélectionné une preuve que le contrôle qualité juge hors sujet ou mal reformulée.

Chaque cas porte la **décision provisoire du RAG** (accepter / rejeter). La décision humaine est gardée dans une
mémoire commune à toutes les analyses : un cas déjà tranché n'est jamais redemandé, et la comparaison
« RAG contre humain » donne l'auto-évaluation du RAG (où il se trompe, et sur quel type de cas).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CaseKind = Literal["near_quote", "quality_flag"]
Decision = Literal["accept", "reject"]
KIND_LABELS = {
    "near_quote": "Citation presque exacte",
    "quality_flag": "Preuve contestée par le contrôle qualité",
}


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"[\W_]+", "", text)


def case_key(question: str, quote: str) -> str:
    """Identifiant stable d'un cas : la question et la phrase, sans tenir compte de la mise en forme."""
    return hashlib.sha256(f"{_normalise(question)}\x1f{_normalise(quote)}".encode("utf-8")).hexdigest()[:24]


class ReviewCase(BaseModel):
    """Un cas soumis à l'humain parce que le RAG se trompe probablement."""

    key: str
    kind: CaseKind
    rq_id: str
    question: str
    paper_id: str
    paper_title: str = ""
    page: int = 1
    quote: str  # phrase sur laquelle porte la décision (phrase exacte de la source si elle existe)
    proposed: str = ""  # ce que le LLM a proposé, si différent (citation presque exacte)
    reason: str  # pourquoi le cas est douteux
    rag_decision: Decision  # décision provisoire du RAG
    rag_confidence: float = Field(ge=0.0, le=1.0)  # confiance du RAG dans sa décision provisoire
    evidence_id: str = ""
    similarity: float | None = None  # citations presque exactes


class HumanDecision(BaseModel):
    key: str
    kind: CaseKind
    decision: Decision
    justification: str = Field(min_length=1)
    rag_decision: Decision
    rag_confidence: float = 0.0
    question: str = ""
    quote: str = ""
    similarity: float | None = None  # citations presque exactes : sert à recalibrer le seuil
    run: str = ""
    decided_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def rag_was_right(self) -> bool:
        return self.decision == self.rag_decision


class FeedbackStore:
    """Mémoire des décisions humaines (JSONL, une décision par ligne ; la plus récente fait foi)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def all(self) -> list[HumanDecision]:
        if not self.path.exists():
            return []
        decisions = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    decisions.append(HumanDecision.model_validate_json(line))
                except ValueError:
                    continue  # ligne abîmée : ignorée, jamais bloquante
        return decisions

    def latest(self) -> dict[str, HumanDecision]:
        return {d.key: d for d in self.all()}

    def add(self, decisions: list[HumanDecision]) -> None:
        if not decisions:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for decision in decisions:
                    handle.write(json.dumps(decision.model_dump(), ensure_ascii=False) + "\n")
