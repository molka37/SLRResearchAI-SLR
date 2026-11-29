import xml.dom.minidom

import pytest

from slrresearch.pipeline.slr_pipeline import SLRConfig, run_slr, screening_stage
from slrresearch.pipeline.slr_components import build_offline_components
from slrresearch.reporting.agreement import cohen_kappa, interpret_kappa
from slrresearch.reporting.prisma import build_prisma_svg, prisma_rows
from slrresearch.screening.artifacts import PaperRecord
from slrresearch.screening.llm_screening_agent import LLMScreeningDecision
from pathlib import Path

ROOT = Path(__file__).parents[2]
FLOW = {"identified": 120, "after_dedup": 98, "screened": 98, "excluded": 70, "pending_human": 3,
        "included": 25, "fulltext_retrieved": 15, "fulltext_duplicate": 1, "fulltext_unavailable": 9, "abstract_only": 4}


# --- kappa ------------------------------------------------------------------


def test_kappa_valeur_connue():
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3  # po = 0.7, pe = 0.5
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_accord_parfait_hasard_et_desaccord_total():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)
    assert cohen_kappa(list("ab"), list("ba")) == pytest.approx(-1.0)


def test_kappa_non_defini_dans_les_cas_degeneres():
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["a"], ["a", "b"]) is None
    assert cohen_kappa(["include"] * 4, ["include"] * 4) is None  # une seule catégorie : pe == 1


def test_interpretation_landis_koch():
    assert interpret_kappa(None) == "non défini"
    assert interpret_kappa(-0.1) == "inférieur au hasard"
    assert [interpret_kappa(k) for k in (0.1, 0.3, 0.5, 0.7, 0.9)] == ["faible", "passable", "modéré", "substantiel", "quasi parfait"]


class FakeLLM:
    def __init__(self, verdicts):
        self.verdicts = verdicts

    def with_structured_output(self, schema):
        owner = self

        class Structured:
            def invoke(self, messages):
                text = messages[1].content
                pid = next(l.split(": ", 1)[1] for l in text.splitlines() if l.startswith("Identifiant"))
                title = next(l.split(": ", 1)[1] for l in text.splitlines() if l.startswith("Titre"))
                return LLMScreeningDecision(paper_id="x", decision=owner.verdicts[pid], confidence=0.9,
                                            reasons=["test"], evidence=title, needs_human_review=False)

        return Structured()


def test_screening_stage_expose_le_kappa_ab():
    papers = [
        PaperRecord(id="P1", title="LLM screening one", abstract="About screening.", source="openalex"),
        PaperRecord(id="P2", title="Screening in medicine one", abstract="About medicine.", source="openalex"),
        PaperRecord(id="P3", title="LLM screening two", abstract="About screening.", source="openalex"),
        PaperRecord(id="P4", title="Screening in medicine two", abstract="About medicine.", source="openalex"),
    ]
    # règles : include, exclude, include, exclude ; LLM : include, exclude, exclude, include -> po = 0.5, pe = 0.5
    llm = FakeLLM({"P1": "include", "P2": "exclude", "P3": "exclude", "P4": "include"})
    stats = screening_stage(papers, "sujet", {"screening"}, {"medicine"}, llm_model=llm).stats
    assert stats["ab_kappa_n"] == 4 and stats["ab_kappa"] == pytest.approx(0.0)
    agree = FakeLLM({"P1": "include", "P2": "exclude", "P3": "include", "P4": "exclude"})
    assert screening_stage(papers, "sujet", {"screening"}, {"medicine"}, llm_model=agree).stats["ab_kappa"] == pytest.approx(1.0)


def test_screening_stage_sans_llm_pas_de_kappa():
    papers = [PaperRecord(id="P1", title="LLM screening", abstract="About screening.", source="openalex")]
    stats = screening_stage(papers, "sujet", {"screening"}, {"medicine"}).stats
    assert stats["ab_kappa"] is None and stats["ab_kappa_n"] == 0


# --- PRISMA -----------------------------------------------------------------


def test_prisma_svg_est_du_xml_valide_et_contient_les_nombres():
    svg = build_prisma_svg(FLOW)
    xml.dom.minidom.parseString(svg)
    for expected in ("n = 120", "n = 22", "n = 98", "n = 70", "n = 25", "n = 9", "n = 19"):
        assert expected in svg
    assert "PRISMA 2020" in svg


def test_prisma_coherence_arithmetique_des_boites():
    rows = {r["stage"]: r for r in prisma_rows(FLOW)}
    assert rows["Identification"]["side"][1] == FLOW["identified"] - FLOW["after_dedup"]
    assert rows["Inclusion"]["main"][1] == FLOW["fulltext_retrieved"] + FLOW["abstract_only"]


def test_prisma_flux_partiel_ne_invente_rien():
    partial = {"identified": 10, "after_dedup": 10, "screened": 10, "excluded": 10, "pending_human": 0, "included": 0}
    svg = build_prisma_svg(partial)
    xml.dom.minidom.parseString(svg)
    assert "Études incluses dans la synthèse" not in svg  # pas de texte intégral : pas de boîte finale
    assert build_prisma_svg({}) == ""


def test_prisma_echappe_les_caracteres_xml():
    assert "&lt;" in build_prisma_svg(FLOW, title="A <b> & B") and "<b>" not in build_prisma_svg(FLOW, title="A <b> & B")


# --- intégration pipeline ---------------------------------------------------


def test_pipeline_offline_produit_exports_prisma_et_rapport(tmp_path):
    workdir = tmp_path / "run"
    result = run_slr(SLRConfig(topic="Utilisation des LLM pour assister le screening des SLR", workdir=workdir),
                     build_offline_components(ROOT / "data" / "course_artifacts"))
    assert (workdir / "prisma_flow.svg").exists()
    xml.dom.minidom.parse(str(workdir / "prisma_flow.svg"))
    exports = workdir / "exports"
    assert len(list(exports.iterdir())) == 6
    n_included = len(result.included_ids)
    assert (exports / "references_included.bib").read_text(encoding="utf-8").count("@misc{") == n_included
    assert "![Diagramme de flux PRISMA 2020](prisma_flow.svg)" in result.report
    assert "Références exportées dans `exports/`" in result.report


def test_pipeline_arrete_tot_ecrit_quand_meme_les_exports(tmp_path):
    workdir = tmp_path / "run"
    components = build_offline_components(ROOT / "data" / "course_artifacts")
    components.fetcher = lambda paper: None
    result = run_slr(SLRConfig(topic="Utilisation des LLM pour assister le screening des SLR", workdir=workdir), components)
    assert result.halted_at == "Documents"
    assert (workdir / "exports" / "references_all.csv").exists() and (workdir / "prisma_flow.svg").exists()


def test_screening_llm_face_a_l_humain():
    from slrresearch.reporting.agreement import screening_vs_human

    details = [
        {"decided_by": "human", "b_decision": "include", "final_decision": "include"},
        {"decided_by": "human", "b_decision": "include", "final_decision": "exclude"},
        {"decided_by": "human", "b_decision": "uncertain", "final_decision": "include"},
        {"decided_by": "human", "b_decision": "exclude", "final_decision": "exclude"},
        {"decided_by": "automatic", "b_decision": "include", "final_decision": "include"},  # pas une référence
        {"decided_by": "pending", "b_decision": "exclude", "final_decision": None},
    ]
    m = screening_vs_human(details)
    assert m["human_decided_cases"] == 4 and m["llm_uncertain"] == 1
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert m["precision"]["value"] == 0.5 and m["recall"]["value"] == 0.5 and m["f1"] == 0.5
    assert screening_vs_human([])["precision"]["value"] is None
