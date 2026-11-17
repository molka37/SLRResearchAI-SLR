"""TD08 branché sur la chaîne : synthèse TD07 → artefact d'écriture → QualityAgent + superviseur.

Le code du TD08 (`slrresearch/quality/`) n'est pas modifié. Ce module fait seulement les
adaptateurs de handoff, comme pour les TD précédents :

* `build_writing_artifact` : la synthèse TD07 devient le `draft_report` attendu par le TD08
  (`sections` par RQ + `claims` atomiques reliées à leurs preuves) ;
* `repair_writer` : le WritingAgent de réparation. Il n'invente rien : il retire une
  affirmation non soutenue et ajoute, pour une RQ sans preuve, une section qui le dit ;
* `quality_stage` : lance `full_supervisor_run` avec des workers qui renvoient les artefacts
  réellement produits par la chaîne (recherche, screening, preuves).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from slrresearch.core.evidence import EvidenceItem
from slrresearch.quality.orchestrator import full_supervisor_run
from slrresearch.quality.quality_agent import evaluate_rules
from slrresearch.quality.quality_models import OrchestrationResult, QualityReport
from slrresearch.quality.td08_runtime import build_state

# Chemin de réparation le plus long (quality→rag→writing→quality) après les 4 handoffs
# initiaux et l'évaluation : 8 actions et un budget de 7. On garde une marge d'un tour.
QUALITY_MAX_HANDOFFS = 11
QUALITY_BUDGET = 10
_CLAIM_ID = re.compile(r"Réviser (\S+) :")

Judge = Callable[[dict, QualityReport], QualityReport]


def build_writing_artifact(synthesis, evidence: list[EvidenceItem], questions) -> dict:
    """Synthèse TD07 → `draft_report` du TD08 : une section par RQ rédigée, une affirmation par preuve."""
    evidence_by_id = {item.id: item for item in evidence}
    step_by_id = {step.id: step for step in synthesis.adaptive.plan.steps}
    question_by_rq = {q.identifier: q.question for q in questions}
    sections, claims = [], []
    for section in synthesis.adaptive.sections:
        step = step_by_id[section.step_id]
        sections.append({"rq_id": step.rq_id, "question": question_by_rq.get(step.rq_id, ""),
                         "content": section.content, "mode": step.mode})
        for evidence_id in step.evidence_ids:
            item = evidence_by_id[evidence_id]
            claims.append({
                "id": f"A{len(claims) + 1}",
                "rq_id": step.rq_id,
                "text": (item.finding or item.text).strip(),
                "evidence_ids": [item.id],
                # Lu par le juge LLM (champ ignoré par le modèle `Claim`) : il compare
                # l'affirmation en français à la phrase exacte de l'article.
                "evidence_quote": item.text,
            })
    return {"title": "Note de synthèse SLR", "sections": sections, "claims": claims, "revision_notes": []}


def repair_writer(report: dict, quality: QualityReport | None, questions) -> dict:
    """WritingAgent de réparation : corrige ce que Quality signale, sans rien inventer."""
    if quality is None:
        return report
    flagged = {f.claim_id for f in quality.findings if f.status != "supported"}
    flagged |= {m.group(1) for line in quality.feedback if (m := _CLAIM_ID.search(line))}
    notes = list(report.get("revision_notes", []))
    claims = [c for c in report.get("claims", []) if c["id"] not in flagged]
    notes += [f"Affirmation {cid} retirée : preuve insuffisante selon QualityAgent." for cid in sorted(flagged)]
    sections = list(report.get("sections", []))
    present = {s["rq_id"] for s in sections}
    for q in questions:
        if q.identifier not in present:
            sections.append({
                "rq_id": q.identifier, "question": q.question, "mode": "limitation",
                "content": "Aucune preuve vérifiée dans le corpus retenu : cette question reste sans réponse.",
            })
            notes.append(f"Section {q.identifier} ajoutée pour signaler l'absence de preuve.")
    return {**report, "sections": sections, "claims": claims, "revision_notes": notes}


@dataclass
class QualityOutcome:
    draft: dict
    result: OrchestrationResult
    history: list[QualityReport]

    @property
    def final_report(self) -> dict:
        return self.result.state.report


def quality_stage(
    synthesis,
    evidence: list[EvidenceItem],
    questions,
    artifacts: dict[str, dict],
    *,
    judge: Judge | None = None,
    objective: str = "Produire une note de synthèse SLR dont chaque affirmation est soutenue.",
) -> QualityOutcome:
    """TD08 : Search → Screening → RAG → Writing → Quality, puis réparation routée par Quality."""
    required_rqs = {q.identifier for q in questions}
    draft = build_writing_artifact(synthesis, evidence, questions)
    history: list[QualityReport] = []

    def evaluate(report: dict) -> QualityReport:
        quality = evaluate_rules(report, evidence, required_rqs)
        if judge is not None:
            try:
                quality = judge(report, quality)
            except ValueError:  # réponse du juge invalide : le contrôle déterministe fait foi
                pass
        history.append(quality.model_copy(update={"revision": len(history)}))
        return quality

    def writing(state) -> dict:
        # 1er appel : le brouillon issu du TD07 ; ensuite : réparation guidée par Quality.
        return draft if "writing" not in state.artifacts else repair_writer(state.report, state.quality, questions)

    workers = {
        "search": lambda _state: artifacts["search"],
        "screening": lambda _state: artifacts["screening"],
        # Le RAG n'est pas relancé (coût) : il retransmet les preuves vérifiées ; c'est le Writer
        # qui retire ensuite l'affirmation que ces preuves ne soutiennent pas.
        "rag": lambda _state: artifacts["rag"],
        "writing": writing,
        "quality": lambda state: state.report,
    }
    state = build_state({}, evidence, objective, budget=QUALITY_BUDGET)
    result = full_supervisor_run(state, workers, evaluate, max_handoffs=QUALITY_MAX_HANDOFFS)
    return QualityOutcome(draft=draft, result=result, history=history)


def quality_report_markdown(outcome: QualityOutcome) -> list[str]:
    """Section du rapport final consacrée au TD08."""
    result = outcome.result
    final = result.state.quality
    lines = [
        "## 6. Contrôle qualité multi-agent (TD08)", "",
        f"Statut de l'orchestration : `{result.status}` ; verdict final : `{final.verdict}` (score {final.score:.2f}).", "",
        "Parcours des agents : `" + " ; ".join(result.transitions) + "`.", "",
        "| Évaluation | Verdict | Score | Couverture RQ | Citations valides | Fidélité | Appels LLM | Cible de réparation |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, q in enumerate(outcome.history):
        lines.append(f"| {i + 1} | {q.verdict} | {q.score:.2f} | {q.rq_coverage:.2f} | {q.citation_validity:.2f} "
                     f"| {q.faithfulness:.2f} | {q.llm_calls} | {q.repair_target if q.verdict != 'ACCEPT' else '—'} |")
    unsupported = [f for f in outcome.history[0].findings if f.status != "supported"] if outcome.history else []
    if unsupported:
        lines += ["", "Affirmations signalées à la première évaluation :"]
        lines += [f"- `{f.claim_id}` : {f.reason}" for f in unsupported]
    notes = outcome.final_report.get("revision_notes", [])
    if notes:
        lines += ["", "Révisions appliquées par le WritingAgent :"] + [f"- {n}" for n in notes]
    if final.verdict != "ACCEPT":
        lines += ["", "⚠️ Le rapport n'a pas été accepté par QualityAgent : relecture humaine requise. "
                      "Retours : " + " ; ".join(final.feedback)]
    return lines
