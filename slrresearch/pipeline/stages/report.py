"""Rapport final Markdown d'un run, lu depuis `RunState`."""

from __future__ import annotations


from slrresearch.pipeline.checkpoint import RunState, STAGE_LABELS, STAGE_ORDER
from slrresearch.pipeline.human_feedback import review_markdown
from slrresearch.pipeline.slr_quality import quality_report_markdown, validated_execution
from slrresearch.pipeline.stages.evidence import rag_payload
from slrresearch.pipeline.stages.search import RQ_ENGINE, select_rq_queries
from slrresearch.core.picoc import PICOC_ELEMENTS, PICOC_LABELS, Picoc
from slrresearch.core.stats import format_proportion
from slrresearch.rag.diagnostics import behaviour_markdown
from slrresearch.reporting.agreement import screening_vs_human
from slrresearch.synthesis.planning_models import EvidenceItem
from slrresearch.synthesis.td07_runtime import build_report_markdown


def _demote(markdown: str, levels: int = 1) -> str:
    return "\n".join(("#" * levels + line) if line.startswith("#") else line for line in markdown.splitlines())


def picoc_markdown(picoc: Picoc) -> list[str]:
    """Sous-section « Périmètre PICOC » : concepts par élément, couverture par RQ, manques signalés."""
    lines = ["", "### Périmètre PICOC", "",
             "Dérivé des concepts de la décomposition des questions de recherche (aucun appel LLM supplémentaire) ; "
             "il sert de critères d'éligibilité au screening LLM et au filtre à règles, qui n'inclut que si la "
             "population ET l'intervention apparaissent (sauf option `--no-picoc`).", "",
             "| Élément | Concepts (termes de recherche) | RQ |", "|---|---|---|"]
    for name in PICOC_ELEMENTS:
        items = picoc.element(name)
        if not items:
            lines.append(f"| {PICOC_LABELS[name]} | — *non précisé* | — |")
            continue
        concepts = "<br>".join(
            f"{'**' + i.label + '**' if i.essential else i.label} ({', '.join(i.terms[:3])})" for i in items)
        rqs = ", ".join(sorted({rq for i in items for rq in i.rq_ids}))
        lines.append(f"| {PICOC_LABELS[name]} | {concepts} | {rqs} |")
    lines += ["", "En gras : concept essentiel (sans lui, une étude ne répond pas à la RQ)."]
    if picoc.rq_coverage:
        lines += ["", "| RQ | " + " | ".join(PICOC_LABELS[e].split(" (")[0] for e in PICOC_ELEMENTS) + " |",
                  "|---|" + ":---:|" * len(PICOC_ELEMENTS)]
        for rq, covered in picoc.rq_coverage.items():
            lines.append(f"| {rq} | " + " | ".join("✓" if e in covered else "·" for e in PICOC_ELEMENTS) + " |")
    for rq, missing in picoc.rq_missing_required().items():
        names = " et ".join(PICOC_LABELS[e].split(" (")[0].lower() for e in missing)
        lines.append(f"\n> ⚠️ {rq} ne précise pas de {names} : son périmètre est flou, la sélection s'appuie sur les autres RQ.")
    return lines


def build_slr_report(run: RunState, synthesis, evidence: list[EvidenceItem]) -> str:
    flow = run.flow
    lines = [f"# Revue de littérature : {run.topic}", ""]
    if run.mode == "offline":
        lines += ["> Jeu de données de test rejoué sans LLM ni réseau : ce rapport vérifie le fonctionnement de la chaîne, pas des résultats réels.", ""]
    if run.halted_at:
        lines += [f"> ⚠️ **Pipeline interrompu à l'étape : {run.halted_at}.** Les sections suivantes sont absentes ou partielles.", ""]
    if run.resumed:
        stage = run.resumed["stage"]
        reused = ", ".join(STAGE_LABELS[s] for s in STAGE_ORDER[:STAGE_ORDER.index(stage)])
        lines += [f"> Analyse reprise à l'étape « {STAGE_LABELS[stage]} » du run `{run.resumed['source']}` : "
                  f"{reused} repris tels quels (même corpus), la suite a été recalculée.", ""]

    lines += ["## 1. Questions de recherche", ""]
    for q in run.questions:
        lines.append(f"- **{q.identifier}** — {q.question}")
    if run.question_status:
        lines += ["", f"Statut du contrôle de forme : `{run.question_status}`."]

    plan = run.plan
    if plan and plan.picoc and not plan.picoc.is_empty():
        lines += picoc_markdown(plan.picoc)
    if plan:
        lines += ["", "## 2. Stratégie de recherche", ""]
        if len(set(plan.queries.values())) == 1:
            lines.append(f"- {', '.join(f'`{e}`' for e in plan.queries)} (même requête) : `{next(iter(plan.queries.values()))}`")
        else:
            for engine, query in plan.queries.items():
                lines.append(f"- `{engine}` : `{query}`")
        if plan.query_plan:
            lines += ["", f"Requêtes dédiées aux questions de recherche (`{RQ_ENGINE}`) :", ""]
            lines += [f"- {q.query_id} : `{q.boolean_query}`" for q in select_rq_queries(plan.query_plan)]
        search = run.search
        if search:
            lines += ["", f"Sources interrogées : {', '.join(search.search.sources_attempted)} ; arrêt : `{search.search.stop_reason}`."]
            if search.note:
                lines.append(f"{search.note}")
        elif run.search_errors:
            lines += ["", "Aucun article collecté. Erreurs : " + "; ".join(run.search_errors)]
        if run.feedback:
            lines += ["", "Recherches complémentaires déclenchées par la rétroaction (requêtes du plan non encore lancées) :", ""]
            for entry in run.feedback:
                origin = "après la sélection" if entry["trigger"] == "screening" else "après l'extraction des preuves"
                if entry.get("status") == "no_query":
                    lines.append(f"- {origin} ({entry['reason']}) : aucune requête d'élargissement restante dans le plan.")
                    continue
                queries = ", ".join(f"`{q['query_id']}`" for q in entry["queries"])
                found = f"{entry['new_papers']} nouvel(aux) article(s), {len(entry['new_included'])} retenu(s)"
                if entry["trigger"] == "evidence":
                    found += f", {entry.get('evidence', 0)} preuve(s) vérifiée(s)"
                lines.append(f"- {origin} ({entry['reason']}) : {queries} → {found}.")

    if "identified" in flow:
        lines += ["", "## 3. Sélection des études", "", "| Étape | Nombre |", "|---|---:|"]
        rows = [
            ("Enregistrements identifiés (avant déduplication)", flow.get("identified")),
            ("Après déduplication", flow.get("after_dedup")),
            ("Criblés sur titre/résumé", flow.get("screened")),
            ("Exclus", flow.get("excluded")),
            ("En attente d'arbitrage humain (non inclus)", flow.get("pending_human")),
            ("Retenus pour texte intégral", flow.get("included")),
            ("Textes intégraux obtenus", flow.get("fulltext_retrieved")),
            ("Textes intégraux en doublon (même PDF sous deux identifiants)", flow.get("fulltext_duplicate") or None),
            ("Textes intégraux indisponibles", flow.get("fulltext_unavailable")),
            ("… dont exploités via leur seul résumé", flow.get("abstract_only")),
            ("Preuves vérifiées", flow.get("evidence_verified")),
            ("Preuves rejetées par la vérification", flow.get("evidence_rejected")),
            ("Couples (RQ, étude) sans phrase pertinente (abstention)", flow.get("evidence_abstained")),
            ("Phrases déjà retenues pour une autre RQ (écartées)", flow.get("evidence_duplicates") or None),
            ("Couples (RQ, étude) en erreur d'appel (LLM / réseau)", flow.get("evidence_errors") or None),
            ("Couples (RQ, étude) non tentés après erreurs répétées", flow.get("evidence_skipped") or None),
            ("Preuves de remplacement trouvées par le contrôle qualité (nouvelle recherche)", flow.get("evidence_repaired")),
        ]
        lines += [f"| {label} | {value} |" for label, value in rows if value is not None]
        if run.prisma:
            lines += ["", f"![Diagramme de flux PRISMA 2020]({run.prisma})"]
        screening = run.screening
        if screening:
            s = screening.stats
            lines += ["", f"Décisions automatiques : {s['automatic']} ; humaines : {s['human']} ; en attente : {s['pending']}."]
            if s.get("llm_alone"):
                lines.append(f"Dont {s['llm_alone']} décision(s) prise(s) par l'analyse LLM seule : le filtre à règles n'avait "
                             "aucun signal, le LLM était catégorique (confiance ≥ seuil) et sa citation a été vérifiée "
                             "dans le titre ou le résumé (`auto_rule = llm_alone` dans `screening_details.json`).")
            if s["llm_used"]:
                lines.append(f"Filtre à règles et analyse LLM d'accord sur {s['ab_agreement']} article(s), en désaccord sur {s['ab_disagreement']} ; échecs d'appel LLM : {s['llm_errors']}.")
                vs_human = screening_vs_human(screening.details)
                if vs_human["human_decided_cases"]:
                    c = vs_human["confusion"]
                    lines.append(
                        f"Analyse LLM face aux {vs_human['human_decided_cases']} décision(s) humaine(s) (cas arbitrés "
                        f"seulement, donc les plus difficiles) : précision {format_proportion(vs_human['precision'])}, "
                        f"rappel {format_proportion(vs_human['recall'])} pour l'inclusion "
                        f"(VP {c['tp']}, FP {c['fp']}, FN {c['fn']}, VN {c['tn']}).")
            else:
                lines.append("L'analyse LLM n'a pas été exécutée : seuls le filtre à règles et la validation humaine ont décidé.")
            if screening.pending:
                lines += ["", "Cas en attente (voir `artifacts/human_review_queue.json`) : " + ", ".join(p["paper_id"] for p in screening.pending) + "."]

    if evidence:
        lines += ["", "## 4. Extraction des preuves", "", "| Preuve | RQ | Étude | Année | Source | Facettes couvertes |", "|---|---|---|---:|---|---|"]
        for item in evidence:
            where = "résumé" if item.source == "abstract" else f"p. {item.page}"
            lines.append(f"| {item.id} | {item.rq_id} | {item.paper_title} (`{item.paper_id}`) | {item.year or '—'} | {where} | {', '.join(item.facets) or '—'} |")
        if any(item.source == "abstract" for item in evidence):
            lines += ["", "Les preuves marquées « résumé » viennent du seul résumé : texte intégral non accessible, résultats moins détaillés."]
        answered = {item.rq_id for item in evidence}
        uncovered = [q.identifier for q in run.questions if q.identifier not in answered]
        if uncovered:
            lines += ["", "Questions SANS aucune preuve vérifiée (non répondues) : " + ", ".join(uncovered) + "."]

    outcome = run.evidence
    if outcome is not None:  # aussi quand le run s'arrête faute de preuve : c'est là qu'on en a le plus besoin
        if not evidence:
            lines += ["", "## 4. Extraction des preuves", "", "Aucune preuve vérifiée."]
        search = run.search
        titles = {p.id: p.title for p in search.papers} if search else {}
        lines += behaviour_markdown(rag_payload(outcome), titles, repaired=flow.get("evidence_repaired", 0) or 0)
        if run.review:
            lines += review_markdown(*run.review)

    if synthesis:
        metrics = {(c["metrics"].rq_coverage, c["metrics"].consistency, c["metrics"].section_coverage) for c in synthesis.comparisons if c["metrics"].valid}
        why = "métriques identiques entre stratégies valides : la première est retenue" if len(metrics) == 1 else "meilleur triplet couverture des RQ / cohérence / complétude"
        if synthesis.skipped_strategies:
            why = (f"plan optimal : couverture des RQ, cohérence et complétude à 1 ; {', '.join(synthesis.skipped_strategies)} "
                   "non générés, ils ne pouvaient pas être retenus")
        lines += ["", "## 5. Synthèse", "", f"Stratégie de planification retenue : `{synthesis.chosen_strategy}` ({why}).", ""]
        lines += [
            f"- Exécution classique (plan fixe + 1 retry) : `{synthesis.classic.status}`",
            f"- Exécution avec replanning : `{synthesis.adaptive.status}` ({synthesis.adaptive.revisions} révision(s))",
        ]
        step_rq = {step.id: step.rq_id for step in synthesis.adaptive.plan.steps}
        gaps = [(step_rq.get(e.step_id, e.step_id), e.missing_facets) for e in synthesis.adaptive.trace if e.decision == "replan"]
        if gaps:
            lines += ["", "Aspects attendus mais non retrouvés dans les preuves (signalés comme limites, jamais inventés) :"]
            lines += [f"- {rq} : {', '.join(missing)}" for rq, missing in gaps]
        execution = synthesis.adaptive
        if run.quality:  # version validée par le contrôle qualité : affirmations retirées absentes
            execution = validated_execution(execution, run.quality.removed_evidence_ids, run.quality.kept_added_evidence)
        lines += ["", _demote(build_report_markdown(execution, evidence), 2)]

    if run.quality:
        lines += [""] + quality_report_markdown(run.quality)

    lines += [
        "", "## 7. Limites", "",
        "- Recherche limitée à trois bases (OpenAlex, Crossref, Semantic Scholar) et à une requête booléenne : elle n'est pas exhaustive.",
        "- La sélection combine un filtre à règles, une analyse LLM et une validation humaine ; il n'y a pas de double évaluation indépendante.",
        "- Aucune évaluation du risque de biais ; synthèse narrative extractive, sans méta-analyse.",
        "- Les preuves sont des passages vérifiés dans le texte intégral ou, à défaut, dans le résumé (signalé « résumé »).",
        "- Synthèse produite automatiquement : à relire et valider avant toute décision ou publication.",
        "", "## 8. Traçabilité", "",
        "Données de l'analyse dans `artifacts/` : plan de recherche, résultats de recherche, décisions de sélection, file de validation humaine, manifeste des documents, pages extraites, preuves, note de synthèse, contrôle qualité, résumé de l'exécution.",
    ]
    exports = run.exports
    if exports:
        diag = exports["diagnostic"]
        lines += [
            "",
            "Références exportées dans `exports/` (BibTeX, RIS, CSV ; `references_all.*` = tous les articles, `references_included.*` = retenus) : "
            f"{diag['total']} article(s), dont {diag['with_doi']} avec DOI, {diag['with_abstract']} avec résumé, {exports['included']} retenu(s).",
        ]
        if diag["duplicate_dois"]:
            lines.append("DOI en doublon restants : " + ", ".join(f"`{d}`" for d in diag["duplicate_dois"]) + ".")
    if run.prisma:
        lines += ["", f"Diagramme de flux PRISMA 2020 : `{run.prisma}`."]
    return "\n".join(lines) + "\n"
