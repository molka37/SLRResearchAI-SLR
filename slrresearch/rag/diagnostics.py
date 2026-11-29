"""Comportement du RAG d'un run : sélection des preuves, rejets et leurs causes (rapport et interface).

Lit l'artefact `slr_evidence.json` (`evidence`, `rejected`, `traces`). Les runs antérieurs aux traces
détaillées restent lisibles : les champs absents sont simplement comptés comme inconnus.

Vocabulaire :
- une **proposition** est une phrase que le LLM propose comme preuve pour un couple (RQ, étude) ;
- elle est **sélectionnée** si elle passe la vérification mot pour mot (et n'est pas un doublon) ;
- **rejetée** si la vérification échoue (citation absente, trop courte) ou demande une relecture humaine ;
- une **abstention** n'est pas une proposition : le LLM a jugé qu'aucune phrase ne répondait.
"""

from __future__ import annotations

from collections import Counter

STATUS_LABELS = {
    "rejected": "Rejetée par la vérification",
    "human_review": "Citation presque exacte : relecture humaine",
    "duplicate": "Phrase déjà retenue pour une autre RQ",
    "no_evidence": "Abstention : aucune phrase ne répond",
    "no_passage": "Aucun passage retrouvé dans l'étude",
    "error": "Erreur d'appel (LLM / réseau) : couple non traité",
    "skipped": "Non tenté : erreurs répétées sur les couples précédents",
}
OUTCOME_LABELS = {
    "evidence": "Preuve sélectionnée",
    "abstained": "Abstention",
    "rejected": "Propositions rejetées",
    "no_passage": "Aucun passage",
    "error": "Erreur d'appel",
    "skipped": "Non tenté",
}
SECTION_LABELS = {
    "abstract": "résumé", "introduction": "introduction", "methods": "méthodes", "results": "résultats",
    "discussion": "discussion", "conclusion": "conclusion", "backmatter": "annexes", "": "section inconnue",
}
PROPOSAL_STATUSES = {"rejected", "human_review", "duplicate"}


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def rag_behaviour(payload: dict, repaired: int = 0) -> dict:
    """Indicateurs agrégés du RAG pour un run."""
    evidence = payload.get("evidence", []) or []
    rejected = payload.get("rejected", []) or []
    traces = payload.get("traces", []) or []
    statuses = Counter(r.get("status", "") for r in rejected)
    proposals = len(evidence) + sum(statuses[s] for s in PROPOSAL_STATUSES)
    verification_rejects = statuses["rejected"] + statuses["human_review"]
    pairs = len(traces)
    answered = {(e.get("rq_id"), e.get("paper_id")) for e in evidence}

    def by_source(source: str) -> dict:
        group = [t for t in traces if t.get("source") == source]  # runs anciens : source inconnue, groupe vide
        ok = sum((t.get("rq_id"), t.get("paper_id")) in answered for t in group)
        return {"pairs": len(group), "with_evidence": ok, "rate": _rate(ok, len(group))}

    sections = Counter(SECTION_LABELS.get(s, s) for t in traces for s in t.get("evidence_sections", []))
    no_passage = sum(1 for t in traces if t.get("outcome") == "no_passage")
    errors = sum(1 for t in traces if t.get("outcome") == "error")
    skipped = sum(1 for t in traces if t.get("outcome") == "skipped")
    return {
        "pairs": pairs,
        "pairs_with_evidence": len(answered),
        "pair_selection_rate": _rate(len(answered), pairs),
        "proposals": proposals,
        "selected": len(evidence),
        "proposal_selection_rate": _rate(len(evidence), proposals),
        "verification_rejects": verification_rejects,
        "proposal_rejection_rate": _rate(verification_rejects, proposals),
        "human_review": statuses["human_review"],
        "duplicates": statuses["duplicate"],
        "abstentions": statuses["no_evidence"],
        "abstention_rate": _rate(statuses["no_evidence"], pairs),
        "no_passage": no_passage,
        "errors": errors,
        "skipped": skipped,
        "repaired": repaired,
        "fulltext": by_source("fulltext"),
        "abstract": by_source("abstract"),
        "evidence_sections": dict(sections.most_common()),
        "avg_retrieval_calls": _rate(sum(t.get("retrieval_calls", 0) for t in traces), pairs),
        "budget_exhausted_rate": _rate(sum(t.get("status") == "budget_exhausted" for t in traces), pairs),
    }


def cause_rows(payload: dict) -> list[dict]:
    """Causes de non-sélection, regroupées et triées par fréquence."""
    counts = Counter((r.get("status", ""), r.get("reason", "")) for r in payload.get("rejected", []) or [])
    no_passage = sum(1 for t in payload.get("traces", []) or [] if t.get("outcome") == "no_passage")
    if no_passage:
        counts[("no_passage", "Le retrieval n'a renvoyé aucun chunk pour ce couple.")] += no_passage
    for t in payload.get("traces", []) or []:  # erreurs regroupées par type (le message complet est dans la trace)
        if t.get("outcome") in {"error", "skipped"}:
            cause = (t.get("error") or "").split(":")[0] if t["outcome"] == "error" else "Disjoncteur ouvert"
            counts[(t["outcome"], cause or "inconnue")] += 1
    return [{"Type": STATUS_LABELS.get(status, status), "Cause": reason, "Nombre": n}
            for (status, reason), n in counts.most_common()]


def _passage(chunk: dict) -> str:
    section = SECTION_LABELS.get(chunk.get("section", ""), chunk.get("section", ""))
    return f"p.{chunk.get('page', '?')} {section} ({chunk.get('score', 0):.2f})"


def pair_rows(payload: dict, titles: dict[str, str] | None = None) -> list[dict]:
    """Une ligne par couple (RQ, étude) : ce que le RAG a cherché, retenu, proposé et décidé."""
    titles = titles or {}
    causes: dict[tuple, list[str]] = {}
    for r in payload.get("rejected", []) or []:
        causes.setdefault((r.get("rq_id"), r.get("paper_id")), []).append(STATUS_LABELS.get(r.get("status"), r.get("status")))
    evidence_by_pair: dict[tuple, list[str]] = {}
    for e in payload.get("evidence", []) or []:
        evidence_by_pair.setdefault((e.get("rq_id"), e.get("paper_id")), []).append(e.get("id", ""))
    rows = []
    for t in payload.get("traces", []) or []:
        pair = (t.get("rq_id"), t.get("paper_id"))
        outcome = t.get("outcome") or ("evidence" if pair in evidence_by_pair else "abstained" if pair in causes else "no_passage")
        rows.append({
            "RQ": t.get("rq_id"),
            "Étude": titles.get(t.get("paper_id"), t.get("paper_id")),
            "Source": {"abstract": "résumé", "fulltext": "texte intégral"}.get(t.get("source"), "—"),
            "Recherches": t.get("retrieval_calls", 0),
            "Passages retenus (page, section, score)": " ; ".join(_passage(c) for c in t.get("selected", [])) or "—",
            "Propositions du LLM": t.get("proposals", "—"),
            "Résultat": OUTCOME_LABELS.get(outcome, outcome),
            "Preuves": ", ".join(evidence_by_pair.get(pair, [])) or "—",
            "Causes de non-sélection": " ; ".join(dict.fromkeys(causes.get(pair, []))) or "—",
            "Aspects non couverts": ", ".join(t.get("missing_facets", [])) or "—",
        })
    return rows


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def behaviour_markdown(payload: dict, titles: dict[str, str] | None = None, repaired: int = 0) -> list[str]:
    """Sous-section du rapport : indicateurs, causes de non-sélection et suivi par couple (RQ, étude)."""
    b = rag_behaviour(payload, repaired)
    if not b["pairs"]:
        return []
    lines = [
        "", "### Comportement du RAG", "",
        "Pour chaque couple (RQ, étude), le RAG retrouve des passages, le LLM propose des phrases, puis chaque "
        "phrase est vérifiée mot pour mot. Indicateurs du run :", "",
        "| Indicateur | Valeur |", "|---|---:|",
        f"| Couples (RQ, étude) examinés | {b['pairs']} |",
        f"| … avec au moins une preuve sélectionnée | {b['pairs_with_evidence']} ({_pct(b['pair_selection_rate'])}) |",
        f"| Propositions du LLM | {b['proposals']} |",
        f"| … sélectionnées (vérifiées) | {b['selected']} ({_pct(b['proposal_selection_rate'])}) |",
        f"| … rejetées par la vérification (taux de rejet) | {b['verification_rejects']} ({_pct(b['proposal_rejection_rate'])}) |",
        f"| … dont citations presque exactes, à relire | {b['human_review']} |",
        f"| … écartées comme doublons d'une autre RQ | {b['duplicates']} |",
        f"| Abstentions (aucune phrase ne répond) | {b['abstentions']} ({_pct(b['abstention_rate'])} des couples) |",
        f"| Couples sans aucun passage retrouvé | {b['no_passage']} |",
    ]
    if b["errors"] or b["skipped"]:
        lines.append(f"| Couples non traités : erreur d'appel / non tentés | {b['errors']} / {b['skipped']} |")
    for key, label in (("fulltext", "texte intégral"), ("abstract", "résumé seul")):
        group = b[key]
        if group["pairs"]:
            lines.append(f"| Couples sur {label} avec preuve | {group['with_evidence']}/{group['pairs']} ({_pct(group['rate'])}) |")
    if b["repaired"]:
        lines.append(f"| Preuves de remplacement (contrôle qualité) | {b['repaired']} |")
    if b["avg_retrieval_calls"] is not None:
        lines.append(f"| Recherches par couple (moyenne) | {b['avg_retrieval_calls']:.1f} |")
    if b["evidence_sections"]:
        lines += ["", "Sections d'où viennent les preuves : "
                  + ", ".join(f"{name} ({n})" for name, n in b["evidence_sections"].items()) + "."]
    causes = cause_rows(payload)
    if causes:
        lines += ["", "Causes de non-sélection :", "", "| Type | Cause | Nombre |", "|---|---|---:|"]
        lines += [f"| {c['Type']} | {c['Cause']} | {c['Nombre']} |" for c in causes]
    rows = pair_rows(payload, titles)
    if rows and "Passages retenus (page, section, score)" in rows[0]:
        lines += ["", "Suivi par couple :", "",
                  "| RQ | Étude | Source | Passages retenus | Propositions | Résultat | Preuves | Causes |",
                  "|---|---|---|---|---:|---|---|---|"]
        lines += [f"| {r['RQ']} | {r['Étude']} | {r['Source']} | {r['Passages retenus (page, section, score)']} | "
                  f"{r['Propositions du LLM']} | {r['Résultat']} | {r['Preuves']} | {r['Causes de non-sélection']} |" for r in rows]
    return lines
