from slrresearch.ui import views as vw


FLOW = {
    "identified": 10, "after_dedup": 8, "screened": 8, "excluded": 3, "pending_human": 1, "included": 4,
    "fulltext_retrieved": 2, "fulltext_unavailable": 1, "abstract_only": 1, "evidence_verified": 6,
    "evidence_rejected": 1, "evidence_abstained": 2, "rqs_with_evidence": 3, "quality_verdict": "ACCEPT", "quality_score": 0.9,
}


def test_prisma_contient_les_vrais_compteurs():
    dot = vw.prisma_dot(FLOW)
    for text in ("Enregistrements identifiés\\n10", "−2 doublons", "Exclus\\n3", "En attente d'arbitrage humain\\n1",
                 "Texte indisponible\\n1", "Exploités via le résumé seul\\n1", "3 RQ couvertes", "ACCEPT · 90%"):
        assert text in dot
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")


def test_prisma_flux_partiel_et_arret():
    dot = vw.prisma_dot({"identified": 5, "after_dedup": 5}, halted_at="TD04 screening")
    assert "ARRÊT" in dot and "TD04 screening" in dot and "Preuves vérifiées" not in dot
    assert "Aucune donnée" in vw.prisma_dot({})


def test_prisma_echappe_les_guillemets():
    assert 'ARRÊT\\n\\"x\\"' in vw.prisma_dot({}, halted_at='"x"')


def test_graphe_agents_repetitions_et_revision():
    dot = vw.agent_graph_dot(["search→rag", "rag→writing", "writing→quality", "quality→rag", "rag→writing", "writing→quality", "quality→finish"])
    assert "×2" in dot and 'label="REVISE' in dot and "FINISH" in dot and "SearchAgent" in dot
    loop = vw.agent_graph_dot(["a→b"] * 3, "WATCHDOG_ABORTED")
    assert "×3" in loop and "penwidth=3" in loop and "WATCHDOG" in loop
    assert "Aucune transition" in vw.agent_graph_dot([])


def test_tables_screening_et_filtres():
    details = [
        {"paper_id": "P1", "a_decision": "include", "a_confidence": 0.9, "b_decision": "exclude", "b_confidence": 0.7, "agreement": False,
         "needs_human": True, "final_decision": None, "decided_by": "pending", "b_error": False},
        {"paper_id": "P2", "a_decision": "exclude", "a_confidence": 1.0, "b_decision": None, "b_confidence": None, "agreement": None,
         "needs_human": False, "final_decision": "exclude", "decided_by": "automatic", "b_error": True},
    ]
    rows = vw.screening_rows(details, {"P1": {"title": "Un titre"}})
    assert rows[0]["Accord"] == "❌" and rows[0]["Décision finale"] == "en attente"
    assert rows[1]["Analyse LLM"] == "erreur" and rows[1]["Accord"] == "—"
    assert [d["paper_id"] for d in vw.filter_details(details, "À arbitrer")] == ["P1"]
    assert [d["paper_id"] for d in vw.filter_details(details, "Désaccords")] == ["P1"]
    assert [d["paper_id"] for d in vw.filter_details(details, "Exclus")] == ["P2"]
    assert len(vw.filter_details(details, "Tous")) == 2


def test_couverture_et_evolution():
    ev = [{"id": "E1", "rq_id": "RQ1", "paper_id": "P1", "paper_title": "T1"}, {"id": "E2", "rq_id": "RQ1", "paper_id": "P1"},
          {"id": "E3", "rq_id": "RQ2", "paper_id": "P2", "paper_title": "T2"}]
    rows = vw.coverage_rows(ev, ["RQ1", "RQ2"])
    assert rows[0]["RQ1"] == 2 and rows[0]["RQ2"] == 0 and rows[1]["RQ2"] == 1
    before = {"claims": [{"id": "A1", "text": "a", "evidence_ids": ["E1"]}]}
    after = {"claims": [{"id": "A1", "text": "a2", "evidence_ids": ["E1"]}, {"id": "A2", "text": "b", "evidence_ids": []}]}
    evo = vw.evolution_rows(before, after)
    assert [r["Modifiée"] for r in evo] == ["oui", "oui"] and evo[1]["Texte initial"] == "—"


def test_icones_et_troncature():
    assert vw.status_icon("done") == "✅" and vw.status_icon("human_required") == "⚠️" and vw.status_icon("autre") == "🔹"
    assert len(vw.short("mot " * 50, 20)) <= 20


# --- suivi des agents en direct -------------------------------------------------------------------


def ev(kind, t, **data):
    return {"kind": kind, "t": float(t), **data}


EVENTS = [
    ev("run_start", 100), ev("agent_start", 100, agent="framing", detail="Formulation des questions"),
    ev("llm", 101), ev("llm", 102),
    ev("agent_done", 105, agent="framing", summary="3 questions de recherche"),
    ev("agent_start", 105, agent="search", detail="Interrogation des bases"),
    ev("tool", 106, tool="OpenAlex", query="q", status="start"), ev("tool", 108, tool="OpenAlex", status="done", n=25),
]


def test_etat_du_pipeline_agent_en_cours_et_termine():
    state = vw.pipeline_state(EVENTS, now=110)
    by = {a["key"]: a for a in state["agents"]}
    assert by["framing"]["status"] == "done" and by["framing"]["summary"] == "3 questions de recherche" and by["framing"]["duration"] == 5
    assert by["framing"]["llm_calls"] == 2 and state["llm_calls"] == 2
    assert by["search"]["status"] == "running" and by["search"]["duration"] == 5 and by["search"]["sources"] == ["OpenAlex (25)"]
    assert by["screening"]["status"] == "waiting" and by["screening"]["duration"] is None
    assert state["current"]["key"] == "search" and not state["finished"] and state["elapsed"] == 10
    assert any("OpenAlex : 25 résultat(s)" in a["text"] for a in state["activity"])


def test_etat_du_pipeline_arret_erreur_et_fin():
    halted = vw.pipeline_state([ev("agent_start", 1, agent="search", detail="x"), ev("agent_done", 2, agent="search", status="halted", summary="Aucun article"), ev("run_done", 3, halted_at="TD03 recherche")])
    assert halted["agents"][1]["status"] == "halted" and halted["finished"] and halted["current"] is None
    failed = vw.pipeline_state([ev("agent_start", 1, agent="evidence", detail="x"), ev("run_error", 4, error_type="ValueError", message="boom")])
    assert failed["agents"][4]["status"] == "error" and failed["error"] == "ValueError : boom" and failed["elapsed"] == 3
    empty = vw.pipeline_state([])
    assert len(empty["agents"]) == 7 and all(a["status"] == "waiting" for a in empty["agents"]) and empty["elapsed"] == 0


def test_erreurs_lisibles_et_durees():
    assert "clé API Groq" in vw.friendly_error(RuntimeError("Error code: 401 - invalid api key"))
    assert "quota" in vw.friendly_error(RuntimeError("429 rate limit reached"))
    assert "Connexion impossible" in vw.friendly_error(ConnectionError("Connection refused"))
    assert "inattendue" in vw.friendly_error(KeyError("x"))
    assert vw.format_duration(42) == "42 s" and vw.format_duration(125) == "2 min 05 s" and vw.format_duration(None) == ""


def test_etapes_affichees_sans_numerotation_de_cours():
    rows = vw.stages_rows([{"stage": "TD04 screening", "status": "done", "automatic": 2, "ab_kappa": 0.5, "ab_kappa_n": 3}])
    assert rows[0]["Étape"] == "Sélection" and "kappa" not in rows[0]["Détails"] and "automatic=2" in rows[0]["Détails"]


def test_picoc_rows_et_couverture():
    from slrresearch.core.picoc import Picoc, PicocTerm

    picoc = Picoc(intervention=[PicocTerm(label="LLM", terms=["LLM", "GPT"], essential=True, rq_ids=["RQ2", "RQ1"])],
                  rq_coverage={"RQ1": ["intervention"]}).model_dump()
    rows = vw.picoc_rows(picoc)
    assert [r["Élément"] for r in rows][1] == "Intervention (I)"
    assert rows[1] == {"Élément": "Intervention (I)", "Concepts": "LLM ★", "Termes de recherche": "LLM, GPT", "RQ": "RQ1, RQ2"}
    assert rows[0]["Concepts"] == "non précisé"
    assert vw.picoc_coverage_rows(picoc) == [{"RQ": "RQ1", "Population": "·", "Intervention": "✓", "Comparaison": "·",
                                              "Résultat": "·", "Contexte": "·"}]
    assert vw.picoc_rows(None) == [] and vw.picoc_coverage_rows(None) == []
