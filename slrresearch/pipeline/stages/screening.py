"""Sélection (TD04) : filtre à règles (A) + LLM (B) + comparaison (C) + arbitrage humain."""

from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable

from slrresearch.core.picoc import Picoc, PicocTerm
from slrresearch.rag.rag_artifacts import ScreeningRecord
from slrresearch.reporting.agreement import cohen_kappa
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper
from slrresearch.screening.llm_screening_agent import (
    ComparisonResult,
    LLMScreeningDecision,
    compare_decisions,
    screen_with_llm,
)
from slrresearch.screening.screening_agent import (
    ScreeningAgent,
    ScreeningDecision,
    ScreeningIndicators,
    apply_screening_policy,
)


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


# ---------------------------------------------------------------------------
# Filtre à règles (A) piloté par le PICOC : population ET intervention
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    """Minuscules, sans accents ni ponctuation : « Maintenance prédictive » → « maintenance predictive »."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^\w]+", " ", ascii_text.lower()).split())


def _matches(text: str, terms) -> list[str]:
    """Termes présents en mots entiers (« GAN » ne se trouve plus dans « organization »)."""
    return sorted({t for t in terms if (f := _fold(t)) and re.search(rf"\b{re.escape(f)}\b", text)})


def _picoc_terms(items: list[PicocTerm]) -> set[str]:
    return {t for item in items for t in [item.label, *item.terms]}


def picoc_rule_decisions(papers, picoc: Picoc, include_terms: set[str], exclude_terms: set[str],
                         human_threshold: float = 0.80) -> dict[str, ScreeningDecision]:
    """Filtre A avec le PICOC : inclusion seulement si un terme de population ET un terme d'intervention
    apparaissent (un seul terme isolé, ex. « GPT », ne suffit plus). Les termes d'inclusion explicites de
    l'utilisateur gardent leur effet d'origine (un seul suffit) ; la politique de décision reste celle du TD05
    (exclusion > inclusion > abstention)."""
    population, intervention = _picoc_terms(picoc.population), _picoc_terms(picoc.intervention)
    decisions = {}
    for paper in papers:
        text = _fold(f"{paper.title} {paper.abstract}")
        found_p, found_i = _matches(text, population), _matches(text, intervention)
        inclusion = set(_matches(text, include_terms))
        if found_p and found_i:
            inclusion |= {*found_p, *found_i}
        exclusion = _matches(text, exclude_terms)
        indicators = ScreeningIndicators(
            inclusion_matches=sorted(inclusion), exclusion_matches=exclusion,
            information_sufficient=bool(paper.title.strip() and paper.abstract.strip()),
            conflict=bool(inclusion and exclusion),
        )
        decision = apply_screening_policy(paper.id, indicators, human_threshold)
        if not inclusion and (found_p or found_i):  # PICOC partiel : dit ce qui manque
            present, missing = ("population", "intervention") if found_p else ("intervention", "population")
            note = f"PICOC partiel : {present} trouvée ({', '.join(found_p or found_i)}), {missing} absente"
            decision = replace(decision, reasons=[*decision.reasons, note])
        decisions[paper.id] = decision
    return decisions


def llm_decides_alone(a: ScreeningDecision, b: LLMScreeningDecision | None, threshold: float | None) -> bool:
    """A s'abstient faute de signal (résumé présent, aucun conflit) : l'abstention n'est pas un désaccord.
    L'analyse LLM tranche seule si elle est catégorique, sûre (≥ seuil), ne demande pas d'humain, et que sa
    citation a été retrouvée dans le titre ou le résumé (sinon `screen_with_llm` l'a déjà rétrogradée en
    uncertain)."""
    return (
        threshold is not None and b is not None
        and a.decision == "uncertain" and a.indicators.information_sufficient
        and not a.indicators.conflict and not a.indicators.exclusion_matches
        and b.decision in {"include", "exclude"} and b.confidence >= threshold and not b.needs_human_review
    )


LLM_ALONE_REASON = "Règles sans signal : décision de l'analyse LLM seule (confiance suffisante, citation vérifiée)"


@dataclass
class ScreeningOutcome:
    records: list[ScreeningRecord]
    pending: list[dict]
    stats: dict
    details: list[dict] = field(default_factory=list)  # détail A / B / C par article (interface, audit)


def _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers: int,
                         picoc: Picoc | None = None) -> dict:
    """Screening LLM de tous les articles, en parallèle. `{paper_id: décision}` ; échec → absent."""
    if llm_model is None or not papers:
        return {}

    def one(paper):
        try:
            return paper.id, screen_with_llm(llm_model, paper, topic, include_terms, exclude_terms, picoc)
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
    picoc: Picoc | None = None,
    picoc_rule: bool = False,
    rule_include_terms: set[str] | None = None,
    llm_alone_threshold: float | None = None,
) -> ScreeningOutcome:
    """`picoc_rule` : filtre A en PICOC (population ET intervention) au lieu d'un seul terme ; il n'utilise alors
    que `rule_include_terms` comme termes suffisants seuls (défaut : `include_terms`), qui restent, eux, les
    mots-clés indicatifs du prompt LLM ;
    `llm_alone_threshold` : seuil au-delà duquel l'analyse LLM tranche seule quand A s'abstient (None = TD05,
    toute abstention part à l'humain)."""
    if picoc_rule and picoc is not None and not picoc.is_empty():
        rule_terms = include_terms if rule_include_terms is None else rule_include_terms
        deterministic = picoc_rule_decisions(papers, picoc, rule_terms, exclude_terms, human_threshold)
    else:
        deterministic = {
            d.paper_id: d
            for d in ScreeningAgent().run(papers, include_terms, exclude_terms, human_threshold)["decisions"]
        }
    records: list[ScreeningRecord] = []
    pending: list[dict] = []
    details: list[dict] = []
    agree = disagree = llm_errors = llm_alone = 0
    labels_a: list[str] = []
    labels_b: list[str] = []
    # Les appels LLM (lents, indépendants) sont lancés en parallèle ; l'arbitrage humain,
    # lui, reste séquentiel et dans l'ordre des articles.
    llm_results = _screen_all_with_llm(llm_model, papers, topic, include_terms, exclude_terms, max_workers, picoc)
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
        alone = llm_decides_alone(a, b, llm_alone_threshold)
        if alone:
            needs_human = False
        elif comparison is not None:
            needs_human = comparison.needs_human_review
        else:  # pas de B, ou B en erreur : on ne décide jamais automatiquement sur A seul si B était attendu
            needs_human = a.needs_human_review or llm_model is not None
        detail = {
            "paper_id": paper.id,
            "a_decision": a.decision, "a_confidence": a.confidence, "a_reasons": list(a.reasons),
            "b_decision": b.decision if b else None, "b_confidence": b.confidence if b else None,
            "b_reasons": list(b.reasons) if b else [], "b_evidence": (b.evidence or "") if b else "",
            "b_needs_human": b.needs_human_review if b else None,
            "b_error": llm_model is not None and b is None,
            "agreement": comparison.agreement if comparison else None,
            "escalation_reason": LLM_ALONE_REASON if alone else (comparison.escalation_reason if comparison else ""),
            "auto_rule": None,
            "needs_human": needs_human, "final_decision": None, "decided_by": "pending",
        }
        details.append(detail)
        if alone:  # le contrat ScreeningRecord ne connaît que automatic/human : la règle est tracée à part
            llm_alone += 1
            reason = f"{LLM_ALONE_REASON} : " + "; ".join(b.reasons)
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=b.decision, decided_by="automatic", reason=reason))
            detail.update(final_decision=b.decision, decided_by="automatic", auto_rule="llm_alone")
            continue
        if not needs_human:
            records.append(ScreeningRecord(paper_id=paper.id, final_decision=a.decision, decided_by="automatic", reason="; ".join(a.reasons)))
            detail.update(final_decision=a.decision, decided_by="automatic", auto_rule="agreement" if b else "rules")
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
        "llm_alone": llm_alone,
    }
    return ScreeningOutcome(records, pending, stats, details)
