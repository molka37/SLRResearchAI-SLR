"""TD08 dans la chaîne : synthèse TD07 → QualityAgent → réparation routée."""

from types import SimpleNamespace

from slrresearch.core.evidence import EvidenceItem
from slrresearch.pipeline.slr_pipeline import limitation_replanner, make_rule_based_planner, synthesis_stage
from slrresearch.pipeline.slr_quality import build_writing_artifact, quality_stage, repair_writer
from slrresearch.quality.quality_agent import evaluate_rules

QUESTIONS = [SimpleNamespace(identifier=f"RQ{i}", question=f"Question {i} ?") for i in (1, 2, 3)]
EVIDENCE = [
    EvidenceItem(id="E1", rq_id="RQ1", paper_id="P1", text="Sensitivity reached 0.97 with GPT-4.", facets=["f"], page=1,
                 finding="La sensibilité atteint 0,97 avec GPT-4 pour le screening."),
    EvidenceItem(id="E2", rq_id="RQ2", paper_id="P2", text="Human oversight remains necessary.", facets=["f"], page=2,
                 finding="Le contrôle humain reste nécessaire pour affiner les prompts."),
]
ARTIFACTS = {"search": {"papers": []}, "screening": {"decisions": []}, "rag": {"evidence": []}}


def _synthesis():
    return synthesis_stage(EVIDENCE, make_rule_based_planner({}), limitation_replanner, "Produire une note.")


def test_brouillon_relie_chaque_affirmation_a_sa_preuve():
    draft = build_writing_artifact(_synthesis(), EVIDENCE, QUESTIONS)
    assert {s["rq_id"] for s in draft["sections"]} == {"RQ1", "RQ2"}
    assert [(c["id"], c["evidence_ids"]) for c in draft["claims"]] == [("A1", ["E1"]), ("A2", ["E2"])]
    assert draft["claims"][0]["evidence_quote"] == "Sensitivity reached 0.97 with GPT-4."


def test_rq_sans_preuve_renvoyee_au_writer_puis_acceptee():
    outcome = quality_stage(_synthesis(), EVIDENCE, QUESTIONS, ARTIFACTS)
    first, last = outcome.history[0], outcome.history[-1]
    assert first.verdict == "REVISE" and first.rq_coverage < 1 and first.repair_target == "writing"
    assert outcome.result.transitions[4:] == ["quality→writing", "writing→quality", "quality→finish"]
    assert last.verdict == "ACCEPT" and outcome.result.status == "FINISH"
    rq3 = [s for s in outcome.final_report["sections"] if s["rq_id"] == "RQ3"][0]
    assert rq3["mode"] == "limitation" and "Aucune preuve" in rq3["content"]


def test_affirmation_non_soutenue_retiree_par_le_writer():
    draft = build_writing_artifact(_synthesis(), EVIDENCE, QUESTIONS[:2])
    draft["claims"][1]["text"] = "Les LLM suppriment tout coût de relecture."  # type A5
    quality = evaluate_rules(draft, EVIDENCE, {"RQ1", "RQ2"})
    assert quality.verdict == "REVISE" and quality.repair_target == "rag"
    repaired = repair_writer(draft, quality, QUESTIONS[:2])
    assert [c["id"] for c in repaired["claims"]] == ["A1"]
    assert evaluate_rules(repaired, EVIDENCE, {"RQ1", "RQ2"}).verdict == "ACCEPT"


def test_juge_llm_invalide_ne_bloque_pas_la_chaine():
    def broken(report, rule_report):
        raise ValueError("JSON invalide")
    outcome = quality_stage(_synthesis(), EVIDENCE, QUESTIONS[:2], ARTIFACTS, judge=broken)
    assert outcome.result.status == "FINISH"
