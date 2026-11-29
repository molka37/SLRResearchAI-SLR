"""Humain dans la boucle du RAG, seulement quand le RAG se trompe probablement, et auto-évaluation du RAG.

Principe (voir `core/feedback.py`) :
1. **Quand demander ?** Seulement quand deux contrôles automatiques se contredisent : citation presque exacte
   (`near_quote`), ou preuve sélectionnée par le RAG mais contestée par le contrôle qualité (`quality_flag`).
   Chaque cas porte la décision provisoire du RAG et sa confiance.
2. **Jamais deux fois.** Une décision humaine est mémorisée (`FeedbackStore`) et rejouée automatiquement.
3. **Auto-évaluation.** Chaque décision humaine est comparée à la décision provisoire du RAG : taux d'erreur
   du RAG par type de cas, kappa de Cohen, et recalibrage du seuil des citations presque exactes.
4. **De moins en moins d'humain.** Quand, pour un type de cas, le RAG a eu raison au moins 90 % du temps sur
   au moins 8 décisions, les cas de ce type où il est sûr de lui (confiance ≥ 0,5) sont décidés sans
   l'humain. L'humain ne voit plus que les cas où le RAG se trompe encore, ou doute.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from slrresearch.core.feedback import KIND_LABELS, FeedbackStore, HumanDecision, ReviewCase, case_key
from slrresearch.reporting.agreement import cohen_kappa

ROOT = Path(__file__).resolve().parents[2]
# Décisions personnelles de l'utilisateur : à la racine des analyses (runs/, ignoré par git).
DEFAULT_FEEDBACK_PATH = ROOT / "runs" / "rag_feedback.jsonl"

NEAR_ACCEPT_GUESS = 0.95  # décision provisoire du RAG : accepter une citation presque exacte à partir de ce score
NEAR_REVIEW_FLOOR = 0.85  # en dessous, la vérification rejette sans demander (rag_pipeline.NEAR_QUOTE_RATIO)
MIN_DECISIONS = 8  # décisions humaines nécessaires avant de faire confiance au RAG sur un type de cas
RELIABLE_ACCURACY = 0.90  # le RAG décide seul si son taux d'accord avec l'humain atteint ce niveau…
CONFIDENT = 0.5  # … et s'il est assez sûr de lui sur le cas
MAX_REVIEW_CASES = 10  # cas soumis à l'humain par analyse, au plus (les plus incertains d'abord)


def feedback_store(path: str | Path | None = None) -> FeedbackStore:
    return FeedbackStore(path or os.getenv("SLR_FEEDBACK_PATH") or DEFAULT_FEEDBACK_PATH)


def near_quote_guess(similarity: float, threshold: float = NEAR_ACCEPT_GUESS) -> tuple[str, float]:
    """Décision provisoire du RAG pour une citation presque exacte, et sa confiance dans [0, 1]
    (0 au seuil, 1 aux extrémités de la zone grise)."""
    decision = "accept" if similarity >= threshold else "reject"
    span = (1.0 - threshold) if decision == "accept" else (threshold - NEAR_REVIEW_FLOOR)
    return decision, round(min(1.0, abs(similarity - threshold) / (span or 1.0)), 3)


# ---------------------------------------------------------------------------
# Auto-évaluation
# ---------------------------------------------------------------------------


def _accuracy(decisions: list[HumanDecision]) -> float | None:
    return round(sum(d.rag_was_right for d in decisions) / len(decisions), 3) if decisions else None


def suggest_near_threshold(decisions: list[HumanDecision], current: float = NEAR_ACCEPT_GUESS) -> dict | None:
    """Seuil d'acceptation des citations presque exactes qui s'accorde le mieux avec l'humain (≥ MIN_DECISIONS)."""
    near = [d for d in decisions if d.kind == "near_quote" and d.similarity is not None]
    if len(near) < MIN_DECISIONS:
        return None

    def agreement(threshold: float) -> float:
        return sum((d.similarity >= threshold) == (d.decision == "accept") for d in near) / len(near)

    grid = [round(NEAR_REVIEW_FLOOR + 0.01 * i, 2) for i in range(16)]
    best = max(grid, key=lambda t: (agreement(t), -abs(t - current)))
    return {"current": current, "current_agreement": round(agreement(current), 3),
            "suggested": best, "suggested_agreement": round(agreement(best), 3), "decisions": len(near)}


def feedback_metrics(decisions: list[HumanDecision]) -> dict:
    """Accord entre les décisions provisoires du RAG et celles de l'humain, global et par type de cas."""
    by_kind = {}
    for kind in KIND_LABELS:
        group = [d for d in decisions if d.kind == kind]
        accuracy = _accuracy(group)
        by_kind[kind] = {
            "decisions": len(group),
            "rag_accuracy": accuracy,
            "rag_error_rate": None if accuracy is None else round(1 - accuracy, 3),
            "rag_trusted": len(group) >= MIN_DECISIONS and accuracy is not None and accuracy >= RELIABLE_ACCURACY,
            "rag_corrected": len(group) >= MIN_DECISIONS and accuracy is not None and accuracy <= 1 - RELIABLE_ACCURACY,
        }
    kappa = cohen_kappa([d.rag_decision for d in decisions], [d.decision for d in decisions]) if decisions else None
    accuracy = _accuracy(decisions)
    return {
        "decisions": len(decisions),
        "rag_accuracy": accuracy,
        # Part des cas soumis où le RAG se trompait bel et bien : plus elle est haute, mieux on a ciblé l'humain.
        "rag_error_rate": None if accuracy is None else round(1 - accuracy, 3),
        "kappa": None if kappa is None else round(kappa, 3),
        "by_kind": by_kind,
        "near_threshold": suggest_near_threshold(decisions),
    }


# ---------------------------------------------------------------------------
# Politique : décider seul, rejouer une décision humaine, ou demander
# ---------------------------------------------------------------------------


@dataclass
class ReviewPolicy:
    """Décide, pour un cas douteux, qui tranche : la mémoire humaine, le RAG seul (s'il est fiable), ou l'humain."""

    memory: dict[str, HumanDecision] = field(default_factory=dict)
    history: list[HumanDecision] = field(default_factory=list)
    near_threshold: float = NEAR_ACCEPT_GUESS
    applied: list[dict] = field(default_factory=list)  # décisions appliquées sans demander (rapport, interface)

    @classmethod
    def from_store(cls, store: FeedbackStore) -> "ReviewPolicy":
        history = store.all()
        return cls(memory={d.key: d for d in history}, history=history)

    def reliability(self, kind: str) -> float | None:
        """Taux d'accord du RAG avec l'humain sur ce type de cas, s'il repose sur assez de décisions."""
        group = [d for d in self.history if d.kind == kind]
        return _accuracy(group) if len(group) >= MIN_DECISIONS else None

    def _record(self, key: str, kind: str, decision: str, by: str, question: str, quote: str) -> None:
        self.applied.append({"key": key, "kind": kind, "decision": decision, "decided_by": by,
                             "question": question, "quote": quote[:300]})

    def resolve(self, kind: str, question: str, quote: str, rag_decision: str, confidence: float) -> tuple[str | None, str]:
        """(décision, auteur) : la mémoire humaine d'abord, puis le RAG s'il est fiable et sûr ; sinon (None, "")."""
        key = case_key(question, quote)
        if (remembered := self.memory.get(key)) is not None:
            self._record(key, kind, remembered.decision, "humain (mémorisée)", question, quote)
            return remembered.decision, "humain (décision mémorisée)"
        accuracy = self.reliability(kind)
        if accuracy is not None and confidence >= CONFIDENT:
            if accuracy >= RELIABLE_ACCURACY:  # le RAG a presque toujours raison sur ce type de cas
                self._record(key, kind, rag_decision, "RAG (fiabilité mesurée)", question, quote)
                return rag_decision, "RAG seul (fiable sur ce type de cas)"
            if accuracy <= 1 - RELIABLE_ACCURACY:  # il a presque toujours tort : l'humain dit l'inverse
                opposite = "reject" if rag_decision == "accept" else "accept"
                self._record(key, kind, opposite, "RAG corrigé (erreur systématique mesurée)", question, quote)
                return opposite, "RAG corrigé (se trompe systématiquement sur ce type de cas)"
        return None, ""

    def near_quote(self, question: str, sentence: str, similarity: float) -> tuple[str | None, str]:
        decision, confidence = near_quote_guess(similarity, self.near_threshold)
        return self.resolve("near_quote", question, sentence, decision, confidence)

    def quality_flag(self, question: str, quote: str) -> tuple[str | None, str]:
        # Le RAG a sélectionné la preuve (« accept ») ; le contrôle qualité la conteste : confiance moyenne.
        return self.resolve("quality_flag", question, quote, "accept", 0.5)


# ---------------------------------------------------------------------------
# File des cas à valider
# ---------------------------------------------------------------------------


def build_review_queue(rejected: list[dict], evidence: list, flagged: dict[str, str], questions,
                       titles: dict[str, str] | None = None, policy: ReviewPolicy | None = None,
                       max_cases: int = MAX_REVIEW_CASES) -> list[ReviewCase]:
    """Cas encore non tranchés (ni par la mémoire humaine ni par le RAG fiable), les plus incertains d'abord.

    - `rejected` : propositions écartées par le RAG ; seules celles en relecture (`human_review`) qui portent
      la phrase exacte la plus proche (`source_sentence`) donnent un cas `near_quote` ;
    - `flagged` : {id de preuve: motif} des preuves sélectionnées que le contrôle qualité conteste.
    """
    policy = policy or ReviewPolicy()
    titles = titles or {}
    question_by_rq = {q.identifier: q.question for q in questions}
    cases: dict[str, ReviewCase] = {}
    for r in rejected:
        if r.get("status") != "human_review" or not r.get("source_sentence"):
            continue
        question = question_by_rq.get(r["rq_id"], "")
        key = case_key(question, r["source_sentence"])
        if key in policy.memory:
            continue
        decision, confidence = near_quote_guess(r.get("similarity", 0.0), policy.near_threshold)
        cases.setdefault(key, ReviewCase(
            key=key, kind="near_quote", rq_id=r["rq_id"], question=question, paper_id=r["paper_id"],
            paper_title=titles.get(r["paper_id"], ""), page=r.get("page", 1), quote=r["source_sentence"],
            proposed=r.get("quote", ""), reason=f"Citation proposée presque identique à la source (similarité "
            f"{r.get('similarity', 0):.2f}) : la phrase exacte de la source est-elle une preuve valable ?",
            rag_decision=decision, rag_confidence=confidence, similarity=r.get("similarity"),
        ))
    by_id = {e.id: e for e in evidence}
    for evidence_id, reason in flagged.items():
        item = by_id.get(evidence_id)
        if item is None:
            continue
        question = question_by_rq.get(item.rq_id, item.research_question)
        key = case_key(question, item.text)
        if key in policy.memory:
            continue
        cases.setdefault(key, ReviewCase(
            key=key, kind="quality_flag", rq_id=item.rq_id, question=question, paper_id=item.paper_id,
            paper_title=item.paper_title or titles.get(item.paper_id, ""), page=item.page, quote=item.text,
            reason=f"Sélectionnée par le RAG, contestée par le contrôle qualité : {reason}",
            rag_decision="accept", rag_confidence=0.5, evidence_id=evidence_id,
        ))
    return sorted(cases.values(), key=lambda c: (c.rag_confidence, c.kind))[:max_cases]


def review_markdown(queue: list[ReviewCase], policy: ReviewPolicy | None, metrics: dict | None) -> list[str]:
    """Section du rapport : cas soumis à l'humain, décisions rejouées et auto-évaluation du RAG."""
    applied = policy.applied if policy else []
    if not queue and not applied and not (metrics and metrics["decisions"]):
        return []
    lines = ["", "### Validation humaine des preuves (cas où le RAG se trompe probablement)", ""]
    if queue:
        lines += [f"{len(queue)} cas soumis à l'humain (voir `artifacts/evidence_review_queue.json`) :", "",
                  "| Type | RQ | Étude | Décision provisoire du RAG | Phrase |", "|---|---|---|---|---|"]
        lines += [f"| {KIND_LABELS[c.kind]} | {c.rq_id} | {c.paper_title or c.paper_id} | "
                  f"{'accepter' if c.rag_decision == 'accept' else 'rejeter'} ({c.rag_confidence:.0%}) | "
                  f"{c.quote[:160].replace('|', '/')} |" for c in queue]
    else:
        lines.append("Aucun cas à soumettre à l'humain pour cette analyse.")
    if applied:
        lines += ["", f"{len(applied)} cas tranché(s) sans redemander : "
                  + ", ".join(f"{KIND_LABELS[a['kind']].lower()} → {'accepté' if a['decision'] == 'accept' else 'rejeté'} "
                              f"par {a['decided_by']}" for a in applied) + "."]
    if metrics and metrics["decisions"]:
        lines += ["", f"Auto-évaluation du RAG sur {metrics['decisions']} décision(s) humaine(s) : accord "
                  f"{metrics['rag_accuracy']:.0%} (le RAG se trompait dans {metrics['rag_error_rate']:.0%} des cas soumis)"
                  + (f", kappa {metrics['kappa']:.2f}." if metrics["kappa"] is not None else ".")]
        threshold = metrics.get("near_threshold")
        if threshold and threshold["suggested"] != threshold["current"]:
            lines.append(f"Seuil suggéré pour accepter une citation presque exacte : {threshold['suggested']} "
                         f"(accord {threshold['suggested_agreement']:.0%} contre {threshold['current_agreement']:.0%} "
                         f"au seuil actuel {threshold['current']}).")
    return lines


def decision_from_case(case: ReviewCase | dict, decision: str, justification: str, run: str = "") -> HumanDecision:
    """Décision humaine sur un cas de la file, prête à être mémorisée."""
    case = ReviewCase.model_validate(case)
    return HumanDecision(key=case.key, kind=case.kind, decision=decision, justification=justification,
                         rag_decision=case.rag_decision, rag_confidence=case.rag_confidence, question=case.question,
                         quote=case.quote, similarity=case.similarity, run=run)
