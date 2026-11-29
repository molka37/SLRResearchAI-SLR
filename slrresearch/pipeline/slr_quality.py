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
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from slrresearch.core.evidence import EvidenceItem
from slrresearch.core.failures import FailureLog
from slrresearch.quality.orchestrator import full_supervisor_run
from slrresearch.quality.quality_agent import evaluate_rules
from slrresearch.quality.quality_models import ClaimFinding, OrchestrationResult, QualityJudgeDecision, QualityReport
from slrresearch.quality.td08_runtime import build_state

# Chemin de réparation le plus long (quality→rag→writing→quality) après les 4 handoffs
# initiaux et l'évaluation : 8 actions et un budget de 7. On garde une marge d'un tour.
QUALITY_MAX_HANDOFFS = 11
QUALITY_BUDGET = 10

Judge = Callable[[dict, QualityReport], QualityReport]
# affirmation signalée (id, rq_id, evidence_ids, text…) → nouvelle preuve vérifiée (id provisoire) ou None
EvidenceRepairer = Callable[[dict], "EvidenceItem | None"]
# claims (id, question, affirmation, citation) → {claim_id: raison} des affirmations hors sujet
RelevanceChecker = Callable[[list[dict]], dict[str, str]]


# ---------------------------------------------------------------------------
# Contrôles complémentaires du TD08
# ---------------------------------------------------------------------------
# `evaluate_rules` (code du TD) compare l'affirmation au champ `finding` de la preuve. Or dans la
# chaîne, l'affirmation EST ce `finding` : le contrôle lexical est donc toujours satisfait (score
# 1.00 sur le run live). On ajoute deux contrôles qui comparent à la citation EXACTE de l'article.

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> tuple[set[str], set[str]]:
    values = {n.replace(",", ".") for n in _NUMBER.findall(text)}
    return values, set(re.findall(r"\d+", text))


def missing_numbers(claim: str, quote: str) -> list[str]:
    """Chiffres de l'affirmation absents de la citation (« 99,6 » ↔ « 99.6 », « 22 666 » ↔ « 22,666 »)."""
    quote_values, quote_ints = _numbers(quote)
    missing = []
    for raw in _NUMBER.findall(claim):
        value = raw.replace(",", ".")
        if value not in quote_values and not set(re.findall(r"\d+", value)) <= quote_ints:
            missing.append(raw)
    return missing


class OffTopicClaim(BaseModel):
    claim_id: str
    reason: str = Field(min_length=3)


class RelevanceVerdict(BaseModel):
    off_topic: list[OffTopicClaim] = Field(default_factory=list)


RELEVANCE_PROMPT = """Tu contrôles une note de revue systématique.
Pour chaque affirmation ci-dessous, tu as la question de recherche (RQ) et la phrase exacte
de l'article qui sert de preuve.

Signale dans off_topic UNIQUEMENT les affirmations dont la preuve NE RÉPOND PAS à la RQ :
- elle parle d'autre chose (ex. erreurs des humains alors que la RQ porte sur les biais des LLM) ;
- c'est une phrase de contexte générale, sans résultat ni constat de l'étude ;
- elle rapporte le travail d'autres auteurs, pas celui de l'article.
Une preuve partielle mais pertinente n'est PAS hors sujet. Reason : une phrase courte en français.

{claims}
"""


def build_llm_relevance_checker(model) -> RelevanceChecker:
    """Un seul appel LLM pour toutes les affirmations encore présentes."""
    structured = model.with_structured_output(RelevanceVerdict)

    def check(claims: list[dict]) -> dict[str, str]:
        if not claims:
            return {}
        listing = "\n\n".join(
            f"[{c['id']}] RQ : {c['question']}\nAffirmation : {c['text']}\nPreuve : {c['evidence_quote']}" for c in claims
        )
        result = structured.invoke(RELEVANCE_PROMPT.format(claims=listing))
        verdict = result if isinstance(result, RelevanceVerdict) else RelevanceVerdict.model_validate(result)
        known = {c["id"] for c in claims}
        return {item.claim_id: item.reason for item in verdict.off_topic if item.claim_id in known}

    return check


def apply_extra_findings(quality: QualityReport, problems: dict[str, str], n_claims: int, threshold: float = 0.80) -> QualityReport:
    """Intègre des affirmations non soutenues au rapport du TD08, avec les MÊMES règles que
    `evaluate_rules` (score moyen, ACCEPT seulement sans feedback, preuve → `rag`)."""
    if not problems:
        return quality
    findings = [
        ClaimFinding(claim_id=f.claim_id, status="unsupported", reason=problems[f.claim_id])
        if f.claim_id in problems and f.status == "supported" else f
        for f in quality.findings
    ]
    faithfulness = sum(f.status == "supported" for f in findings) / max(1, n_claims)
    score = (quality.rq_coverage + quality.citation_validity + faithfulness) / 3
    feedback = list(quality.feedback) + [
        f"Réviser {cid} : {reason}" for cid, reason in problems.items() if f"Réviser {cid} :" not in " ".join(quality.feedback)
    ]
    verdict = "ACCEPT" if score >= threshold and not feedback else "REVISE"
    repair = "rag" if any(f.status != "supported" for f in findings) else "writing"
    return quality.model_copy(update={"findings": findings, "faithfulness": faithfulness, "score": score,
                                      "feedback": feedback, "verdict": verdict, "repair_target": repair})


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


def flagged_claim_ids(quality: QualityReport) -> set[str]:
    """Affirmations à réparer : constats structurés non « supported ».

    Le texte du feedback (« Réviser A2 : … ») est destiné au lecteur ; il n'est jamais relu pour router une
    réparation. Un juge LLM qui conteste une affirmation doit le dire dans un champ structuré
    (`build_claim_judge`), converti en constat.
    """
    return {f.claim_id for f in quality.findings if f.status != "supported"}


class ClaimJudgeDecision(QualityJudgeDecision):
    """Décision du juge TD08, avec les affirmations contestées en champ structuré."""

    unsupported: list[OffTopicClaim] = Field(default_factory=list)


CLAIM_JUDGE_PROMPT = (
    "Tu es un juge qualité. Évalue ce rapport et le contrôle déterministe, puis réponds selon le schéma.\n"
    "Dans `unsupported`, liste UNIQUEMENT les affirmations (claim_id du rapport) que leur citation "
    "(`evidence_quote`) ne soutient pas, avec une raison courte en français. Ne liste pas les autres.\n"
    "Rapport : {report}\nContrôle : {rules}"
)


def build_claim_judge(model) -> Judge:
    """Juge LLM du TD08 dont les contestations deviennent des constats (routés vers `rag`).

    Mêmes règles de fusion que `quality_agent.build_llm_judge` : le juge ne peut pas annuler une alerte
    déterministe ; verdict le plus sévère, score le plus bas.
    """
    structured = model.with_structured_output(ClaimJudgeDecision)

    def judge(report: dict, rule_report: QualityReport) -> QualityReport:
        result = structured.invoke(CLAIM_JUDGE_PROMPT.format(report=report, rules=rule_report.model_dump()))
        decision = result if isinstance(result, ClaimJudgeDecision) else ClaimJudgeDecision.model_validate(result)
        known = {c["id"] for c in report.get("claims", [])}
        contested = {c.claim_id: f"Juge LLM : {c.reason}" for c in decision.unsupported if c.claim_id in known}
        merged = apply_extra_findings(rule_report, contested, len(report.get("claims", [])))
        feedback = list(dict.fromkeys(merged.feedback + decision.feedback))
        verdicts = {merged.verdict, decision.verdict}
        verdict = "ESCALATE" if "ESCALATE" in verdicts else "REVISE" if "REVISE" in verdicts else "ACCEPT"
        return merged.model_copy(update={"verdict": verdict, "score": min(merged.score, decision.score),
                                         "feedback": feedback, "llm_calls": rule_report.llm_calls + 1})

    return judge


def repair_writer(report: dict, quality: QualityReport | None, questions,
                  replacements: dict[str, EvidenceItem] | None = None) -> dict:
    """WritingAgent de réparation : corrige ce que Quality signale, sans rien inventer.

    Une affirmation signalée est REMPLACÉE si le RAG a trouvé une autre preuve vérifiée pour elle
    (`replacements`, nouvelle recherche dans la même étude), sinon retirée.
    """
    if quality is None:
        return report
    flagged = flagged_claim_ids(quality)
    replacements = replacements or {}
    notes = list(report.get("revision_notes", []))
    claims = []
    for claim in report.get("claims", []):
        if claim["id"] not in flagged:
            claims.append(claim)
        elif (item := replacements.get(claim["id"])) is not None:
            # Identifiant dérivé, jamais réutilisé : l'avis de pertinence mis en cache ne s'applique pas.
            new_id = f"{claim['id']}-r"
            claims.append({"id": new_id, "rq_id": claim["rq_id"], "text": (item.finding or item.text).strip(),
                           "evidence_ids": [item.id], "evidence_quote": item.text})
            notes.append(f"Affirmation {claim['id']} remplacée par {new_id} : nouvelle preuve {item.id} trouvée par une nouvelle recherche.")
        else:
            notes.append(f"Affirmation {claim['id']} retirée : preuve insuffisante selon QualityAgent.")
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
    added_evidence: list[EvidenceItem] = field(default_factory=list)  # preuves trouvées par la réparation RAG
    errors: list[dict] = field(default_factory=list)  # échecs isolés (juge, pertinence, réparation) ; la boucle continue

    @property
    def kept_added_evidence(self) -> list[EvidenceItem]:
        """Preuves de réparation encore citées par la note validée."""
        cited = {eid for c in self.final_report.get("claims", []) for eid in c["evidence_ids"]}
        return [item for item in self.added_evidence if item.id in cited]

    @property
    def final_report(self) -> dict:
        return self.result.state.report

    @property
    def removed_evidence_ids(self) -> set[str]:
        """Preuves dont l'affirmation a été retirée par le WritingAgent de réparation."""
        kept = {c["id"] for c in self.final_report.get("claims", [])}
        return {eid for c in self.draft.get("claims", []) if c["id"] not in kept for eid in c["evidence_ids"]}


ERROR_STEP_LABELS = {"judge": "Juge LLM", "relevance": "Contrôle de pertinence (LLM)",
                     "repair": "Réparation quality→rag"}


_SEGMENT = re.compile(r".*?\[(E\d+)\]\s*", re.S)


def validated_execution(execution, removed: set[str], added: list[EvidenceItem] | None = None):
    """Synthèse TD07 alignée sur la version validée par Quality : les phrases et preuves retirées
    disparaissent aussi de la section « Synthèse » du rapport (pas seulement de l'artefact), et les
    preuves de remplacement trouvées par la réparation RAG y sont ajoutées, dans la section de leur RQ."""
    added = list(added or [])
    if not removed and not added:
        return execution
    steps, sections = [], []
    step_by_id = {step.id: step for step in execution.plan.steps}
    for section in execution.sections:
        step = step_by_id[section.step_id]
        extra = [item for item in added if item.rq_id == step.rq_id]
        added = [item for item in added if item not in extra]  # une preuve ajoutée dans UNE section
        kept_ids = [eid for eid in step.evidence_ids if eid not in removed] + [item.id for item in extra]
        if not kept_ids:
            continue
        # « phrase [E1] phrase [E2] … texte final sans preuve » : on retire les phrases des preuves retirées.
        matches = list(_SEGMENT.finditer(section.content))
        tail = section.content[matches[-1].end():] if matches else section.content
        kept_text = "".join(m.group(0) for m in matches if m.group(1) not in removed)
        added_text = "".join(f"{(item.finding or item.text).strip()} [{item.id}] " for item in extra)
        content = kept_text + added_text + tail
        citations = [c for c in section.citations if c not in removed] + [i.paper_id for i in extra if i.paper_id not in section.citations]
        steps.append(step.model_copy(update={"evidence_ids": kept_ids}))
        sections.append(section.model_copy(update={"content": content.strip(), "citations": citations}))
    plan = execution.plan.model_copy(update={"steps": steps + [s for s in execution.plan.steps if s.id not in step_by_id]})
    return execution.model_copy(update={"plan": plan, "sections": sections})


def quality_stage(
    synthesis,
    evidence: list[EvidenceItem],
    questions,
    artifacts: dict[str, dict],
    *,
    judge: Judge | None = None,
    relevance_checker: RelevanceChecker | None = None,
    evidence_repairer: EvidenceRepairer | None = None,
    review_policy=None,
    objective: str = "Produire une note de synthèse SLR dont chaque affirmation est soutenue.",
    failures: FailureLog | None = None,
) -> QualityOutcome:
    """TD08 : Search → Screening → RAG → Writing → Quality, puis réparation routée par Quality.

    Avec `evidence_repairer`, la réparation `quality→rag` relance une recherche pour chaque affirmation
    signalée (une seule tentative par affirmation) ; la preuve trouvée, vérifiée mot pour mot comme les
    autres, remplace l'affirmation au passage suivant du Writer, puis Quality la réévalue.

    Les appels LLM (juge, contrôle de pertinence, réparation) sont isolés : un échec est tracé dans
    `QualityOutcome.errors` et le contrôle déterministe fait foi. Une affirmation dont la pertinence n'a
    pas pu être vérifiée (erreur d'appel) est retentée à l'évaluation suivante ; après plusieurs échecs
    de réparation d'affilée, les réparations restantes ne sont plus tentées (le Writer retire l'affirmation).
    """
    failures = failures if failures is not None else FailureLog()
    required_rqs = {q.identifier for q in questions}
    evidence = list(evidence)  # complétée par les preuves de réparation
    added: list[EvidenceItem] = []
    replacements: dict[str, EvidenceItem] = {}
    attempted: set[str] = set()
    draft = build_writing_artifact(synthesis, evidence, questions)
    history: list[QualityReport] = []

    question_by_rq = {q.identifier: q.question for q in questions}
    relevance_cache: dict[str, str | None] = {}  # un seul avis LLM par affirmation
    human_cache: dict[str, tuple[str | None, str]] = {}  # humain dans la boucle : une résolution par affirmation

    def human_verdict(claim: dict) -> tuple[str | None, str]:
        """Décision déjà connue pour une preuve contestée (mémoire humaine ou RAG fiable), sinon (None, "")."""
        if review_policy is None:
            return None, ""
        if claim["id"] not in human_cache:
            human_cache[claim["id"]] = review_policy.quality_flag(question_by_rq.get(claim["rq_id"], ""),
                                                                  claim.get("evidence_quote", ""))
        return human_cache[claim["id"]]

    def remembered(claim: dict) -> bool:
        from slrresearch.core.feedback import case_key
        return review_policy is not None and case_key(question_by_rq.get(claim["rq_id"], ""),
                                                      claim.get("evidence_quote", "")) in review_policy.memory

    def evaluate(report: dict) -> QualityReport:
        quality = evaluate_rules(report, evidence, required_rqs)
        claims = report.get("claims", [])
        problems = {}
        for claim in claims:
            if missing := missing_numbers(claim["text"], claim.get("evidence_quote", "")):
                problems[claim["id"]] = f"Chiffre(s) absent(s) de la citation : {', '.join(missing)}."
        if relevance_checker is not None:
            # Une preuve déjà tranchée par l'humain n'est pas resoumise au juge LLM (appel économisé).
            unseen = [{**c, "question": question_by_rq.get(c["rq_id"], "")} for c in claims
                      if c["id"] not in relevance_cache and not remembered(c)]
            try:
                verdicts = relevance_checker(unseen) if unseen else {}
            except ValueError as exc:  # réponse invalide : on ne bloque pas la chaîne (et on ne redemande pas)
                failures.record("relevance", exc, counts=False, claims=[c["id"] for c in unseen])
                verdicts = {}
            except Exception as exc:  # noqa: BLE001 - appel en échec : non vérifiées, retentées au tour suivant
                failures.record("relevance", exc, counts=False, claims=[c["id"] for c in unseen])
                unseen = []
                verdicts = {}
            relevance_cache.update({c["id"]: verdicts.get(c["id"]) for c in unseen})
            for claim in claims:
                if (reason := relevance_cache.get(claim["id"])) and claim["id"] not in problems:
                    problems[claim["id"]] = f"Preuve hors sujet pour {claim['rq_id']} : {reason}"
        # Décisions humaines (ou du RAG jugé fiable) : sur les preuves contestées, puis sur celles déjà tranchées.
        by_id = {c["id"]: c for c in claims}
        remembered_only = [c["id"] for c in claims if c["id"] not in problems and remembered(c)]
        for claim_id in [*problems, *remembered_only]:
            decision, by = human_verdict(by_id[claim_id])
            if decision == "accept":  # l'humain maintient la preuve : la contestation tombe
                problems.pop(claim_id, None)
            elif decision == "reject":
                problems[claim_id] = f"Preuve rejetée ({by})."
        quality = apply_extra_findings(quality, problems, len(claims))
        if judge is not None:
            try:
                quality = judge(report, quality)
            except Exception as exc:  # noqa: BLE001 - juge invalide ou injoignable : le contrôle déterministe fait foi
                failures.record("judge", exc, counts=False, revision=len(history))
        history.append(quality.model_copy(update={"revision": len(history)}))
        return quality

    def writing(state) -> dict:
        # 1er appel : le brouillon issu du TD07 ; ensuite : réparation guidée par Quality.
        if "writing" not in state.artifacts:
            return draft
        return repair_writer(state.report, state.quality, questions, replacements)

    def rag(state) -> dict:
        # 1er passage : les preuves vérifiées de la chaîne. En réparation : nouvelle recherche pour
        # chaque affirmation signalée (sans réparateur, le Writer retirera l'affirmation).
        if state.quality is None or evidence_repairer is None:
            return artifacts["rag"]
        claims = {c["id"]: c for c in state.report.get("claims", [])}
        for claim_id in sorted(flagged_claim_ids(state.quality) - attempted):
            attempted.add(claim_id)
            if claim_id not in claims or failures.tripped:
                continue
            try:
                found = evidence_repairer(claims[claim_id])
            except Exception as exc:  # noqa: BLE001 - réparation en échec : le Writer retirera l'affirmation
                failures.record("repair", exc, claim_id=claim_id)
                continue
            failures.success()
            if found is None:
                continue
            item = found.model_copy(update={"id": f"E{_next_evidence_number(evidence)}"})
            evidence.append(item)
            added.append(item)
            state.evidence_ids.append(item.id)
            replacements[claim_id] = item
        return {**artifacts["rag"], "repairs": {cid: item.id for cid, item in replacements.items()}}

    workers = {
        "search": lambda _state: artifacts["search"],
        "screening": lambda _state: artifacts["screening"],
        "rag": rag,
        "writing": writing,
        "quality": lambda state: state.report,
    }
    state = build_state({}, evidence, objective, budget=QUALITY_BUDGET)
    result = full_supervisor_run(state, workers, evaluate, max_handoffs=QUALITY_MAX_HANDOFFS)
    return QualityOutcome(draft=draft, result=result, history=history, added_evidence=added, errors=failures.entries)


def _next_evidence_number(evidence: list[EvidenceItem]) -> int:
    numbers = [int(item.id[1:]) for item in evidence if re.fullmatch(r"E\d+", item.id)]
    return max(numbers, default=0) + 1


def quality_report_markdown(outcome: QualityOutcome) -> list[str]:
    """Section du rapport final consacrée au contrôle qualité."""
    result = outcome.result
    final = result.state.quality
    lines = [
        "## 6. Contrôle qualité", "",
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
    if outcome.errors:
        lines += ["", "Appels en échec pendant le contrôle (isolés : le contrôle déterministe a fait foi) :"]
        lines += [f"- {ERROR_STEP_LABELS.get(e['step'], e['step'])} : {e['error']}" for e in outcome.errors]
    notes = outcome.final_report.get("revision_notes", [])
    if notes:
        lines += ["", "Révisions appliquées par le WritingAgent :"] + [f"- {n}" for n in notes]
    if final.verdict != "ACCEPT":
        lines += ["", "⚠️ Le rapport n'a pas été accepté par QualityAgent : relecture humaine requise. "
                      "Retours : " + " ; ".join(final.feedback)]
    return lines
