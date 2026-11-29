"""Sélection (TD04) : filtre à règles (A) + LLM (B) + comparaison (C) + arbitrage humain."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from slrresearch.rag.rag_artifacts import ScreeningRecord
from slrresearch.reporting.agreement import cohen_kappa
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper
from slrresearch.screening.llm_screening_agent import (
    ComparisonResult,
    LLMScreeningDecision,
    compare_decisions,
    screen_with_llm,
)
from slrresearch.screening.screening_agent import ScreeningAgent


# arbitre(paper, A, B|None, comparaison|None) -> ("include"|"exclude", justification) | None
Arbiter = Callable[..., "tuple[str, str] | None"]


def pending_arbiter(paper, deterministic, llm, comparison):
    """Par défaut : aucune décision inventée, le cas reste en attente d'un humain."""
    return None


class ScriptedArbiter:
    """Rejoue des décisions humaines déjà prises (id → (décision, justification))."""

    def __init__(self, decisions: dict[str, tuple[str, str]]):
        self.decisions = decisions

    def __call__(self, paper, deterministic, llm, comparison):
        return self.decisions.get(paper.id)


def console_arbiter(paper, deterministic, llm, comparison):  # pragma: no cover - interactif
    print(f"\n--- Arbitrage humain : {paper.id} ---\nTitre : {paper.title}\nRésumé : {paper.abstract or '(absent)'}")
    print(f"A (règles) : {deterministic.decision} {deterministic.reasons}")
    if llm is not None:
        print(f"B (LLM)    : {llm.decision} {llm.reasons}")
    aliases = {"i": "include", "include": "include", "e": "exclude", "exclude": "exclude", "s": "skip", "skip": "skip"}
    try:
        while True:  # une faute de frappe ne doit jamais valoir « skip » en silence
            choice = aliases.get(input("Décision [include(i)/exclude(e)/skip(s)] : ").strip().lower())
            if choice:
                break
            print("  Réponse non reconnue : tape i, e ou s.")
        if choice == "skip":
            return None
        while True:
            reason = input("Justification (obligatoire) : ").strip()
            if reason:
                return (choice, reason)
            print("  Une justification est obligatoire.")
    except EOFError:
        return None


@dataclass
class ScreeningOutcome:
    records: list[ScreeningRecord]
    pending: list[dict]
    stats: dict
    details: list[dict] = field(default_factory=list)  # détail A / B / C par article (interface, audit)


def _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers: int) -> dict:
    """Screening LLM de tous les articles, en parallèle. `{paper_id: décision}` ; échec → absent."""
    if llm_model is None or not papers:
        return {}

    def one(paper):
        try:
            return paper.id, screen_with_llm(llm_model, paper, topic, include_terms, exclude_terms)
        except Exception:  # noqa: BLE001 - l'échec est compté par l'appelant
            return paper.id, None

    if max_workers <= 1:
        pairs = [one(paper) for paper in papers]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            pairs = list(pool.map(one, papers))
    return {pid: decision for pid, decision in pairs if decision is not None}


def screening_stage(
    papers: list[ArtifactPaper],
    topic: str,
    include_terms: set[str],
    exclude_terms: set[str],
    *,
    llm_model=None,
    arbiter: Arbiter = pending_arbiter,
    human_threshold: float = 0.80,
    max_workers: int = 4,
) -> ScreeningOutcome:
    deterministic = {
        d.paper_id: d
        for d in ScreeningAgent().run(papers, include_terms, exclude_terms, human_threshold)["decisions"]
    }
    records: list[ScreeningRecord] = []
    pending: list[dict] = []
    details: list[dict] = []
    agree = disagree = llm_errors = 0
    labels_a: list[str] = []
    labels_b: list[str] = []
    # Les appels LLM (lents, indépendants) sont lancés en parallèle ; l'arbitrage humain,
    # lui, reste séquentiel et dans l'ordre des articles.
    llm_results = _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers)
    for paper in papers:
        a = deterministic[paper.id]
        b: LLMScreeningDecision | None = None
        comparison: ComparisonResult | None = None
        if llm_model is not None:
            b = llm_results.get(paper.id)
            if b is None:  # appel réseau/LLM en échec : cas humain, pas un arrêt
                llm_errors += 1
            else:
                comparison = compare_decisions(a, b)
                labels_a.append(a.decision)
                labels_b.append(b.decision)
                agree += comparison.agreement
                disagree += not comparison.agreement
        if comparison is not None:
            needs_human = comparison.needs_human_review
        else:  # pas de B, ou B en erreur : on ne décide jamais automatiquement sur A seul si B était attendu
            needs_human = a.needs_human_review or llm_model is not None
        detail = {
            "paper_id": paper.id,
            "a_decision": a.decision, "a_confidence": a.confidence, "a_reasons": list(a.reasons),
            "b_decision": b.decision if b else None, "b_confidence": b.confidence if b else None,
            "b_reasons": list(b.reasons) if b else [], "b_evidence": (b.evidence or "") if b else "",
            "b_error": llm_model is not None and b is None,
            "agreement": comparison.agreement if comparison else None,
            "escalation_reason": comparison.escalation_reason if comparison else "",
            "needs_human": needs_human, "final_decision": None, "decided_by": "pending",
        }
        details.append(detail)
        if not needs_human:
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=a.decision, decided_by="automatic", reason="; ".join(a.reasons)))
            detail.update(final_decision=a.decision, decided_by="automatic")
            continue
        verdict = arbiter(paper, a, b, comparison)
        if verdict is not None:
            detail.update(final_decision=verdict[0], decided_by="human")
        if verdict is None:
            pending.append(
                {
                    "paper_id": paper.id,
                    "title": paper.title,
                    "deterministic": a.decision,
                    "llm": b.decision if b else None,
                    "reason": comparison.escalation_reason if comparison else "; ".join(a.reasons),
                }
            )
        else:
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=verdict[0], decided_by="human", reason=verdict[1]))
    stats = {
        "screened": len(papers),
        "automatic": sum(r.decided_by == "automatic" for r in records),
        "human": sum(r.decided_by == "human" for r in records),
        "pending": len(pending),
        "included": sum(r.final_decision == "include" for r in records),
        "excluded": sum(r.final_decision == "exclude" for r in records),
        "ab_agreement": agree,
        "ab_disagreement": disagree,
        "ab_kappa": None if (k := cohen_kappa(labels_a, labels_b)) is None else round(k, 3),
        "ab_kappa_n": len(labels_a),
        "llm_errors": llm_errors,
        "llm_used": llm_model is not None,
    }
    return ScreeningOutcome(records, pending, stats, details)
