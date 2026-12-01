"""Fonctions de présentation pures (suivi des agents, graphes DOT, tables) : testables sans Streamlit."""

from __future__ import annotations

from collections import Counter

from slrresearch.core.picoc import PICOC_ELEMENTS, PICOC_LABELS

AGENT_LABELS = {
    "search": "SearchAgent", "screening": "ScreeningAgent", "rag": "RAGAgent",
    "writing": "WritingAgent", "quality": "QualityAgent",
}
AGENT_COLORS = {
    "search": "#dbeafe", "screening": "#dcfce7", "rag": "#fef3c7", "writing": "#fce7f3", "quality": "#ede9fe",
}
GOOD = {"accepted", "done", "completed", "agent_finish", "ACCEPT", "FINISH", "ok", "supported", "verified"}
BAD = {"human_required", "no_results", "failed", "ESCALATE", "WATCHDOG_ABORTED", "REJECT", "unsupported", "halted"}


# ---------------------------------------------------------------------------
# Agents du pipeline et suivi en direct
# ---------------------------------------------------------------------------

AGENTS = [
    {"key": "framing", "name": "Agent Cadrage", "role": "Transforme votre sujet en questions de recherche et en requêtes"},
    {"key": "search", "name": "Agent Recherche", "role": "Interroge OpenAlex, Crossref et Semantic Scholar"},
    {"key": "screening", "name": "Agent Sélection", "role": "Trie les articles : règles, analyse LLM, validation humaine en cas de doute"},
    {"key": "documents", "name": "Agent Documents", "role": "Récupère les textes intégraux en accès libre"},
    {"key": "evidence", "name": "Agent Preuves", "role": "Extrait des citations et les vérifie mot pour mot dans la source"},
    {"key": "synthesis", "name": "Agent Synthèse", "role": "Planifie et rédige la synthèse à partir des seules preuves vérifiées"},
    {"key": "quality", "name": "Agent Qualité", "role": "Contrôle chaque affirmation et fait corriger ce qui n'est pas soutenu"},
]
AGENT_NAMES = {a["key"]: a["name"] for a in AGENTS}

STAGE_LABELS = {
    "TD01-02 questions": "Cadrage", "TD03 recherche": "Recherche", "TD04 screening": "Sélection", "Documents": "Documents",
    "TD05-06 preuves": "Preuves", "TD07 plan-and-execute": "Synthèse", "TD08 qualité": "Qualité",
}


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    seconds = max(0, int(round(seconds)))
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60:02d} s"


def pipeline_state(events: list[dict], now: float | None = None) -> dict:
    """Résume le journal d'événements : état de chaque agent, activité récente, erreur éventuelle.

    Les événements fins (appels aux bases, lectures, extractions, appels LLM) sont attribués à l'agent
    en cours, car les agents s'exécutent l'un après l'autre.
    """
    agents = {
        a["key"]: {**a, "index": i + 1, "status": "waiting", "detail": "", "summary": "", "started": None, "ended": None,
                   "llm_calls": 0, "sources": [], "documents": 0, "extractions": 0}
        for i, a in enumerate(AGENTS)
    }
    state = {"agents": list(agents.values()), "finished": False, "error": None, "started": None, "ended": None,
             "llm_calls": 0, "activity": [], "current": None}
    current: dict | None = None

    def note(t: float, text: str) -> None:
        state["activity"].append({"t": t, "text": text})

    for e in events:
        kind, t = e.get("kind"), e.get("t", 0.0)
        if state["started"] is None:
            state["started"] = t
        if kind == "agent_start" and e.get("agent") in agents:
            current = agents[e["agent"]]
            current.update(status="running", detail=e.get("detail", ""), started=t)
            note(t, f"{current['name']} démarre : {current['detail']}")
        elif kind == "agent_detail" and e.get("agent") in agents:
            agents[e["agent"]]["detail"] = e.get("detail", "")
        elif kind == "agent_done" and e.get("agent") in agents:
            agent = agents[e["agent"]]
            agent.update(status="halted" if e.get("status") == "halted" else "done", summary=e.get("summary", ""), ended=t)
            note(t, f"{agent['name']} terminé : {agent['summary']}")
            current = None if current is agent else current
        elif kind == "tool" and current is not None:
            tool = e.get("tool", "?")
            if e.get("status") == "start":
                current["detail"] = f"Interrogation de {tool}"
                note(t, f"{tool} : requête envoyée")
            elif e.get("status") == "done":
                current["sources"].append(f"{tool} ({e.get('n', 0)})")
                note(t, f"{tool} : {e.get('n', 0)} résultat(s)")
            else:
                note(t, f"{tool} : échec ({e.get('message', 'erreur')})")
        elif kind == "fetch" and current is not None:
            title = short(e.get("title", ""), 70)
            if e.get("status") == "start":
                current["detail"] = f"Lecture de « {title} »"
            elif e.get("status") == "done":
                current["documents"] += 1
                note(t, f"Texte intégral obtenu : {title}")
            else:
                note(t, f"Texte indisponible : {title}")
        elif kind == "extract" and current is not None:
            current["extractions"] += 1
            current["detail"] = f"Recherche de preuves : {short(e.get('question', ''), 80)}"
        elif kind == "llm":
            state["llm_calls"] += 1
            if current is not None:
                current["llm_calls"] += 1
        elif kind == "run_error":
            state["error"] = f"{e.get('error_type', 'Erreur')} : {e.get('message', '')}"
            if current is not None:
                current.update(status="error", ended=t)
                note(t, f"{current['name']} : échec")
            state["ended"] = t
        elif kind == "run_done":
            state["finished"] = True
            state["ended"] = t
    state["current"] = next((a for a in agents.values() if a["status"] == "running"), None)
    for a in agents.values():
        if a["started"] is not None:
            end = a["ended"] if a["ended"] is not None else (now if now is not None else a["started"])
            a["duration"] = max(0.0, end - a["started"])
        else:
            a["duration"] = None
    if state["started"] is not None:
        end = state["ended"] if state["ended"] is not None else (now if now is not None else state["started"])
        state["elapsed"] = max(0.0, end - state["started"])
    else:
        state["elapsed"] = 0.0
    state["activity"] = state["activity"][-60:]
    return state


def friendly_error(exc: BaseException) -> str:
    """Message clair pour l'utilisateur ; le détail technique reste disponible à part."""
    text = f"{type(exc).__name__} {exc}"
    low = text.lower()
    if "401" in text or "invalid api key" in low or "authentication" in low:
        return "La clé API Groq a été refusée. Vérifiez qu'elle est correcte et toujours active."
    if "429" in text or "rate limit" in low or "rate_limit" in low:
        return "Le quota Groq est atteint, même après plusieurs tentatives automatiques. Patientez une minute puis relancez : les appels déjà réussis sont conservés."
    if any(word in low for word in ("connection", "timeout", "timed out", "name resolution", "network")):
        return "Connexion impossible : vérifiez votre accès internet puis relancez l'analyse."
    return "L'analyse s'est interrompue de façon inattendue. Le détail technique ci-dessous peut aider à comprendre pourquoi."


def esc(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def status_icon(status: str) -> str:
    if status in GOOD:
        return "✅"
    if status in BAD:
        return "⚠️"
    return "🔹"


def short(text: str, n: int = 70) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Graphes
# ---------------------------------------------------------------------------


def prisma_dot(flow: dict, halted_at: str | None = None) -> str:
    """Diagramme de flux de type PRISMA, construit uniquement avec les compteurs réellement produits."""
    f = flow or {}
    lines = [
        "digraph prisma {", "rankdir=TB;",
        'graph [bgcolor="transparent", nodesep=0.45, ranksep=0.5, pad=0.2];',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#64748b", '
        'fontcolor="#0f172a", margin="0.18,0.10"];',
        'edge [color="#64748b", arrowsize=0.7, fontname="Helvetica", fontsize=10, fontcolor="#64748b"];',
    ]
    present: set[str] = set()

    def node(nid: str, title: str, value, fill: str) -> None:
        present.add(nid)
        lines.append(f'{nid} [label="{esc(title)}\\n{esc(value)}", fillcolor="{fill}"];')

    def edge(a: str, b: str, label: str = "") -> None:
        if a in present and b in present:
            suffix = f' [label="{esc(label)}"]' if label else ""
            lines.append(f"{a} -> {b}{suffix};")

    BLUE, GREEN, RED, AMBER, VIOLET = "#dbeafe", "#dcfce7", "#fee2e2", "#fef3c7", "#ede9fe"
    if "identified" in f:
        node("ident", "Enregistrements identifiés", f["identified"], BLUE)
    if "after_dedup" in f:
        node("dedup", "Après déduplication", f["after_dedup"], BLUE)
        edge("ident", "dedup", f"−{f['identified'] - f['after_dedup']} doublons" if f.get("identified", 0) > f["after_dedup"] else "")
    if "screened" in f:
        node("screen", "Criblés (titre / résumé)", f["screened"], BLUE)
        edge("dedup", "screen")
        if f.get("excluded"):
            node("excl", "Exclus", f["excluded"], RED)
            edge("screen", "excl")
        if f.get("pending_human"):
            node("pend", "En attente d'arbitrage humain", f["pending_human"], AMBER)
            edge("screen", "pend")
    if "included" in f:
        node("incl", "Retenus pour texte intégral", f["included"], GREEN)
        edge("screen", "incl")
    if "fulltext_retrieved" in f:
        node("full", "Textes intégraux obtenus", f["fulltext_retrieved"], GREEN)
        edge("incl", "full")
        if f.get("fulltext_unavailable"):
            node("unav", "Texte indisponible", f["fulltext_unavailable"], RED)
            edge("incl", "unav")
        if f.get("abstract_only"):
            node("abst", "Exploités via le résumé seul", f["abstract_only"], AMBER)
            edge("incl", "abst")
    if "evidence_verified" in f:
        rq = f.get("rqs_with_evidence")
        node("evid", "Preuves vérifiées", f"{f['evidence_verified']}" + (f" · {rq} RQ couvertes" if rq is not None else ""), GREEN)
        edge("full", "evid")
        edge("abst", "evid")
        lost = f.get("evidence_rejected", 0) + f.get("evidence_abstained", 0)
        if lost:
            node("lost", "Rejetées / abstentions", f"{f.get('evidence_rejected', 0)} / {f.get('evidence_abstained', 0)}", RED)
            edge("evid", "lost")
    if "quality_verdict" in f:
        node("qual", "Contrôle qualité", f"{f['quality_verdict']} · {f.get('quality_score', 0):.0%}", VIOLET)
        edge("evid", "qual")
    if halted_at:
        last = next((n for n in ("qual", "evid", "full", "incl", "screen", "dedup", "ident") if n in present), None)
        lines.append(f'halt [label="ARRÊT\\n{esc(halted_at)}", shape=octagon, fillcolor="{RED}", color="#dc2626"];')
        if last:
            lines.append(f"{last} -> halt [color=\"#dc2626\"];")
    if not present and not halted_at:
        lines.append('empty [label="Aucune donnée de flux"];')
    lines.append("}")
    return "\n".join(lines)


def agent_graph_dot(transitions: list[str], status: str = "") -> str:
    """Trace réellement exécutée : arêtes répétées en rouge épais (×n), révisions qualité en rouge."""
    counts = Counter(transitions or [])
    lines = [
        "digraph agents {", "rankdir=LR;",
        'graph [bgcolor="transparent", pad=0.2];',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#334155", fontcolor="#0f172a"];',
        'edge [fontname="Helvetica", fontsize=10];',
    ]
    nodes: set[str] = set()
    edges: list[str] = []
    for transition, n in counts.items():
        source, _, target = transition.partition("→")
        source, target = source.strip(), (target.strip() or "?")
        nodes.update((source, target))
        revise = source == "quality" and target not in {"finish", "escalate", "?"}
        repeated = n > 2
        color = "#dc2626" if (revise or repeated) else "#2563eb"
        label = " ".join(x for x in ("REVISE" if revise else "", f"×{n}" if n > 1 else "") if x)
        edges.append(
            f'"{esc(source)}" -> "{esc(target)}" [label="{label}", color="{color}", fontcolor="{color}", '
            f'penwidth={3 if repeated else 1.5}];'
        )
    for name in sorted(nodes):
        if name == "finish":
            lines.append('"finish" [label="FINISH", shape=doublecircle, fillcolor="#bbf7d0"];')
        elif name == "escalate":
            lines.append('"escalate" [label="ESCALATE", shape=octagon, fillcolor="#fecaca"];')
        else:
            lines.append(f'"{esc(name)}" [label="{esc(AGENT_LABELS.get(name, name))}", fillcolor="{AGENT_COLORS.get(name, "#e2e8f0")}"];')
    if status == "WATCHDOG_ABORTED":
        lines.append('watchdog [label="WATCHDOG\\nABORTED", shape=doublecircle, color="#dc2626", fontcolor="#b91c1c"];')
        last = (transitions or ["?→?"])[-1].partition("→")[2].strip() or "?"
        lines.append(f'"{esc(last)}" -> watchdog [color="#dc2626", penwidth=2];')
    lines.extend(edges)
    if not nodes:
        lines.append('empty [label="Aucune transition", fillcolor="#f8fafc"];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def stages_rows(stages: list[dict]) -> list[dict]:
    rows = []
    for item in stages:
        details = {k: v for k, v in item.items() if k not in {"stage", "status", "ab_kappa", "ab_kappa_n"} and v not in ([], None, "")}
        rows.append({
            "": status_icon(item.get("status", "")),
            "Étape": STAGE_LABELS.get(item.get("stage", "?"), item.get("stage", "?")),
            "Statut": item.get("status", ""),
            "Détails": ", ".join(f"{k}={v}" for k, v in details.items()),
        })
    return rows


def picoc_rows(picoc: dict | None) -> list[dict]:
    """Une ligne par élément PICOC (lu depuis `search_plan.json`) ; vide sans PICOC."""
    if not picoc:
        return []
    rows = []
    for name in PICOC_ELEMENTS:
        items = picoc.get(name) or []
        rows.append({
            "Élément": PICOC_LABELS[name],
            "Concepts": " ; ".join(f"{i['label']}{' ★' if i.get('essential') else ''}" for i in items) or "non précisé",
            "Termes de recherche": " ; ".join(", ".join(i.get("terms", [])[:3]) for i in items),
            "RQ": ", ".join(sorted({rq for i in items for rq in i.get("rq_ids", [])})),
        })
    return rows


def picoc_coverage_rows(picoc: dict | None) -> list[dict]:
    """Couverture PICOC de chaque RQ (✓ / ·)."""
    coverage = (picoc or {}).get("rq_coverage") or {}
    return [{"RQ": rq, **{PICOC_LABELS[e].split(" (")[0]: "✓" if e in covered else "·" for e in PICOC_ELEMENTS}}
            for rq, covered in coverage.items()]


def papers_rows(papers: list[dict]) -> list[dict]:
    return [
        {
            "ID": p.get("id"), "Titre": p.get("title"), "Source": p.get("source"),
            "Année": p.get("year"), "Résumé": bool((p.get("abstract") or "").strip()),
            "Accès libre": bool(p.get("open_access")), "Lien": p.get("url") or None,
        }
        for p in papers
    ]


def screening_rows(details: list[dict], papers_by_id: dict) -> list[dict]:
    rows = []
    for d in details:
        agree = d.get("agreement")
        rows.append({
            "ID": d["paper_id"],
            "Titre": short(papers_by_id.get(d["paper_id"], {}).get("title", ""), 80),
            "Filtre à règles": d.get("a_decision"),
            "Confiance règles": d.get("a_confidence"),
            "Analyse LLM": d.get("b_decision") or ("erreur" if d.get("b_error") else "—"),
            "Confiance LLM": d.get("b_confidence"),
            "Accord": "—" if agree is None else ("✅" if agree else "❌"),
            "Décision finale": d.get("final_decision") or "en attente",
            "Décidé par": d.get("decided_by"),
        })
    return rows


def filter_details(details: list[dict], mode: str) -> list[dict]:
    if mode == "À arbitrer":
        return [d for d in details if d.get("needs_human")]
    if mode == "Désaccords":
        return [d for d in details if d.get("agreement") is False]
    if mode == "Inclus":
        return [d for d in details if d.get("final_decision") == "include"]
    if mode == "Exclus":
        return [d for d in details if d.get("final_decision") == "exclude"]
    return list(details)


def evidence_by_rq(evidence: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for item in evidence:
        grouped.setdefault(item.get("rq_id", "?"), []).append(item)
    return grouped


def coverage_rows(evidence: list[dict], rq_ids: list[str]) -> list[dict]:
    """Matrice étude × question de recherche : nombre de preuves vérifiées."""
    table: dict[str, dict] = {}
    for item in evidence:
        row = table.setdefault(item["paper_id"], {"Étude": short(item.get("paper_title") or item["paper_id"], 60), **{rq: 0 for rq in rq_ids}})
        row[item["rq_id"]] = row.get(item["rq_id"], 0) + 1
    return list(table.values())


def findings_rows(findings: list[dict]) -> list[dict]:
    return [
        {"": status_icon(f.get("status", "")), "Affirmation": f.get("claim_id"), "Statut": f.get("status"), "Justification": f.get("reason")}
        for f in findings
    ]


def evolution_rows(before: dict, after: dict) -> list[dict]:
    """Note initiale vs note révisée, affirmation par affirmation."""
    b = {c.get("id"): c for c in (before or {}).get("claims", [])}
    a = {c.get("id"): c for c in (after or {}).get("claims", [])}
    rows = []
    for cid in sorted(set(b) | set(a), key=str):
        old, new = b.get(cid, {}), a.get(cid, {})
        rows.append({
            "ID": cid,
            "Texte initial": old.get("text", "—"),
            "Texte après révision": new.get("text", "—"),
            "Preuves initiales": ", ".join(old.get("evidence_ids", [])) or "—",
            "Preuves après révision": ", ".join(new.get("evidence_ids", [])) or "—",
            "Modifiée": "oui" if old != new else "non",
        })
    return rows


# ---------------------------------------------------------------------------
# Comportement du RAG (onglet Preuves)
# ---------------------------------------------------------------------------

from slrresearch.rag.diagnostics import OUTCOME_LABELS, cause_rows, pair_rows, rag_behaviour  # noqa: E402


def percent(value) -> str:
    return "—" if value is None else f"{value:.0%}"


def rag_cards(evidence_payload: dict, repaired: int = 0) -> list[tuple[str, str, str]]:
    """(libellé court, valeur courte, aide détaillée) des indicateurs du RAG, dans l'ordre d'affichage."""
    b = rag_behaviour(evidence_payload, repaired)
    full = b["fulltext"]
    return [
        ("Sélection", percent(b["proposal_selection_rate"]),
         f"{b['selected']} proposition(s) du LLM sur {b['proposals']} retenues après vérification mot pour mot"),
        ("Rejet", percent(b["proposal_rejection_rate"]),
         f"Taux de rejet des propositions : {b['verification_rejects']} sur {b['proposals']} refusées par la "
         "vérification (citation absente, trop courte) ou envoyées en relecture"),
        ("Abstention", percent(b["abstention_rate"]),
         f"{b['abstentions']} couple(s) (RQ, étude) sur {b['pairs']} où le LLM a jugé qu'aucune phrase ne répondait "
         "(préférable à une preuve hors sujet)"),
        ("Couples couverts", percent(b["pair_selection_rate"]),
         f"{b['pairs_with_evidence']} couple(s) (RQ, étude) sur {b['pairs']} avec au moins une preuve"),
        ("Textes intégraux", percent(full["rate"]),
         f"{full['with_evidence']} couple(s) sur {full['pairs']} dont l'étude est en texte intégral ont donné une preuve"),
        ("Doublons", str(b["duplicates"]), "Phrases déjà retenues pour une autre RQ, écartées car une autre preuve existait"),
        ("À relire", str(b["human_review"]), "Citations presque exactes : à vérifier par un humain"),
        ("Recherches", f"{b['avg_retrieval_calls']:.1f}" if b["avg_retrieval_calls"] is not None else "—",
         "Nombre moyen de recherches de l'agent par couple (2e recherche si des aspects attendus manquent)"),
    ]


def rag_counts_line(evidence_payload: dict) -> str:
    """Les nombres bruts derrière les taux, sur une ligne."""
    b = rag_behaviour(evidence_payload)
    return (f"{b['pairs']} couples (RQ, étude) · {b['proposals']} propositions du LLM · {b['selected']} sélectionnées · "
            f"{b['verification_rejects']} rejetées · {b['abstentions']} abstentions · {b['no_passage']} sans passage"
            + (f" · {b['errors']} en erreur · {b['skipped']} non tentés" if b["errors"] or b["skipped"] else ""))


RESULT_FILTERS = ["Tous", *OUTCOME_LABELS.values()]


def rag_pair_rows(evidence_payload: dict, titles: dict[str, str] | None = None, result: str = "Tous") -> list[dict]:
    rows = pair_rows(evidence_payload, titles)
    return rows if result == "Tous" else [r for r in rows if r["Résultat"] == result]


def rag_cause_rows(evidence_payload: dict) -> list[dict]:
    return cause_rows(evidence_payload)


# ---------------------------------------------------------------------------
# Humain dans la boucle du RAG
# ---------------------------------------------------------------------------

from slrresearch.core.feedback import KIND_LABELS as REVIEW_KIND_LABELS  # noqa: E402
from slrresearch.pipeline.human_feedback import decision_from_case  # noqa: E402


def review_choice(decision: str) -> str:
    return {"accept": "accepter la preuve", "reject": "rejeter la preuve"}.get(decision, decision)


def evidence_decision(case: dict, decision: str, justification: str, run: str) -> dict:
    return decision_from_case(case, decision, justification, run).model_dump()


def applied_rows(applied: list[dict]) -> list[dict]:
    return [{"Type": REVIEW_KIND_LABELS.get(a["kind"], a["kind"]), "Décision": review_choice(a["decision"]),
             "Tranché par": a["decided_by"], "Phrase": short(a.get("quote", ""), 120)} for a in applied]


def self_evaluation_rows(metrics: dict) -> list[dict]:
    rows = []
    for kind, stats in metrics["by_kind"].items():
        if not stats["decisions"]:
            continue
        rows.append({
            "Type de cas": REVIEW_KIND_LABELS.get(kind, kind),
            "Décisions humaines": stats["decisions"],
            "Accord du RAG": percent(stats["rag_accuracy"]),
            "Erreurs du RAG": percent(stats["rag_error_rate"]),
            "Le RAG décide seul ?": ("oui (fiable)" if stats["rag_trusted"] else
                                     "oui (corrigé : il se trompe systématiquement)" if stats["rag_corrected"] else
                                     "non : l'humain est sollicité"),
        })
    return rows
