"""Comportement du RAG : indicateurs, causes de non-sélection et suivi par couple (rapport et interface)."""

from slrresearch.rag.diagnostics import behaviour_markdown, cause_rows, pair_rows, rag_behaviour

PAYLOAD = {
    "evidence": [
        {"id": "E1", "rq_id": "RQ1", "paper_id": "P1", "source": "fulltext"},
        {"id": "E2", "rq_id": "RQ2", "paper_id": "P2", "source": "abstract"},
    ],
    "rejected": [
        {"rq_id": "RQ1", "paper_id": "P2", "status": "no_evidence", "reason": "Aucune phrase pertinente."},
        {"rq_id": "RQ2", "paper_id": "P1", "status": "rejected", "reason": "Citation absente du chunk annoncé."},
        {"rq_id": "RQ2", "paper_id": "P1", "status": "human_review", "reason": "Citation proche."},
        {"rq_id": "RQ2", "paper_id": "P2", "status": "duplicate", "reason": "Phrase déjà retenue pour RQ1."},
    ],
    "traces": [
        {"rq_id": "RQ1", "paper_id": "P1", "source": "fulltext", "status": "completed", "retrieval_calls": 1,
         "selected": [{"chunk_id": "P1_p4_s2", "page": 4, "section": "results", "score": 1.0}], "proposals": 1,
         "outcome": "evidence", "evidence_sections": ["results"], "missing_facets": []},
        {"rq_id": "RQ1", "paper_id": "P2", "source": "abstract", "status": "budget_exhausted", "retrieval_calls": 2,
         "selected": [{"chunk_id": "P2_p1_s1", "page": 1, "section": "", "score": 1.0}], "proposals": 0,
         "outcome": "abstained", "missing_facets": ["rq1_f2"]},
        {"rq_id": "RQ2", "paper_id": "P1", "source": "fulltext", "status": "completed", "retrieval_calls": 1,
         "selected": [], "proposals": 2, "outcome": "rejected"},
        {"rq_id": "RQ2", "paper_id": "P2", "source": "abstract", "status": "completed", "retrieval_calls": 1,
         "selected": [], "proposals": 2, "outcome": "evidence", "evidence_sections": [""]},
    ],
}


def test_indicateurs_du_rag():
    b = rag_behaviour(PAYLOAD, repaired=1)
    assert b["pairs"] == 4 and b["pairs_with_evidence"] == 2 and b["pair_selection_rate"] == 0.5
    # 2 sélectionnées + rejet + relecture + doublon = 5 propositions ; l'abstention n'en est pas une
    assert b["proposals"] == 5 and b["selected"] == 2 and b["proposal_selection_rate"] == 0.4
    assert b["verification_rejects"] == 2 and b["proposal_rejection_rate"] == 0.4
    assert b["abstentions"] == 1 and b["abstention_rate"] == 0.25 and b["duplicates"] == 1 and b["human_review"] == 1
    assert b["fulltext"] == {"pairs": 2, "with_evidence": 1, "rate": 0.5}
    assert b["evidence_sections"] == {"résultats": 1, "section inconnue": 1} and b["repaired"] == 1


def test_causes_regroupees_et_suivi_par_couple():
    causes = cause_rows(PAYLOAD)
    assert {c["Type"] for c in causes} == {"Abstention : aucune phrase ne répond", "Rejetée par la vérification",
                                          "Citation presque exacte : relecture humaine", "Phrase déjà retenue pour une autre RQ"}
    rows = {(r["RQ"], r["Étude"]): r for r in pair_rows(PAYLOAD, {"P1": "Étude un"})}
    assert rows[("RQ1", "Étude un")]["Passages retenus (page, section, score)"] == "p.4 résultats (1.00)"
    assert rows[("RQ1", "Étude un")]["Résultat"] == "Preuve sélectionnée" and rows[("RQ1", "Étude un")]["Preuves"] == "E1"
    assert rows[("RQ2", "Étude un")]["Résultat"] == "Propositions rejetées"
    assert "relecture humaine" in rows[("RQ2", "Étude un")]["Causes de non-sélection"]
    assert rows[("RQ1", "P2")]["Aspects non couverts"] == "rq1_f2"


def test_rapport_markdown_et_run_ancien_sans_traces_detaillees():
    text = "\n".join(behaviour_markdown(PAYLOAD, repaired=1))
    assert "### Comportement du RAG" in text and "taux de rejet) | 2 (40%)" in text and "| RQ1 | P1 |" in text
    old = {"evidence": PAYLOAD["evidence"], "rejected": PAYLOAD["rejected"],
           "traces": [{"rq_id": "RQ1", "paper_id": "P1", "status": "budget_exhausted", "retrieval_calls": 2}]}
    b = rag_behaviour(old)
    assert b["pairs"] == 1 and b["fulltext"]["pairs"] == 0 and b["proposals"] == 5
    assert pair_rows(old)[0]["Résultat"] == "Preuve sélectionnée"
    assert behaviour_markdown({"evidence": [], "rejected": [], "traces": []}) == []
