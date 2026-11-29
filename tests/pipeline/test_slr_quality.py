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


# --- Contrôles complémentaires : chiffres et pertinence -------------------------------------

from slrresearch.pipeline.slr_quality import (  # noqa: E402
    RelevanceVerdict, build_llm_relevance_checker, missing_numbers, validated_execution,
)


def test_chiffres_de_l_affirmation_compares_a_la_citation():
    assert missing_numbers("Sensibilité de 99,6 % sur 22 666 citations (> 87 %).",
                           "Sensitivity was 99.6% across 22,666 citations (>87%).") == []
    assert missing_numbers("Sensibilité de 95 %.", "Sensitivity was 99.6%.") == ["95"]


def test_preuve_hors_sujet_renvoyee_au_rag_puis_retiree_du_rapport():
    def checker(claims):
        return {"A2": "parle d'erreurs humaines, pas de biais des LLM"} if any(c["id"] == "A2" for c in claims) else {}

    synthesis = _synthesis()
    outcome = quality_stage(synthesis, EVIDENCE, QUESTIONS[:2], ARTIFACTS, relevance_checker=checker)
    assert outcome.history[0].verdict == "REVISE" and outcome.history[0].repair_target == "rag"
    assert outcome.result.transitions[4:] == ["quality→rag", "rag→writing", "writing→quality", "quality→finish"]
    assert [c["id"] for c in outcome.final_report["claims"]] == ["A1"]
    assert outcome.removed_evidence_ids == {"E2"}
    validated = validated_execution(synthesis.adaptive, outcome.removed_evidence_ids)
    text = " ".join(section.content for section in validated.sections)
    assert "[E2]" not in text and "[E1]" in text
    assert all("E2" not in step.evidence_ids for step in validated.plan.steps)


def test_chiffre_modifie_detecte_sans_llm():
    synthesis = _synthesis()
    bad = [e.model_copy(update={"finding": "La sensibilité atteint 0,99 avec GPT-4."}) if e.id == "E1" else e for e in EVIDENCE]
    outcome = quality_stage(synthesis, bad, QUESTIONS[:2], ARTIFACTS)
    finding = {f.claim_id: f for f in outcome.history[0].findings}["A1"]
    assert finding.status == "unsupported" and "0,99" in finding.reason


class _FakeModel:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def with_structured_output(self, schema):
        assert schema is RelevanceVerdict
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def test_juge_de_pertinence_un_seul_appel_et_ids_inconnus_ignores():
    model = _FakeModel({"off_topic": [{"claim_id": "A2", "reason": "hors sujet"}, {"claim_id": "A99", "reason": "inventé"}]})
    claims = [{"id": "A1", "rq_id": "RQ1", "question": "Q ?", "text": "t", "evidence_quote": "q"},
              {"id": "A2", "rq_id": "RQ2", "question": "Q ?", "text": "t", "evidence_quote": "q"}]
    assert build_llm_relevance_checker(model)(claims) == {"A2": "hors sujet"}
    assert len(model.prompts) == 1 and "[A2]" in model.prompts[0]


def test_reparation_rag_remplace_l_affirmation_par_une_nouvelle_preuve():
    def checker(claims):
        return {"A2": "hors sujet"} if any(c["id"] == "A2" for c in claims) else {}

    asked = []

    def repairer(claim):
        asked.append(claim["id"])
        return EvidenceItem(id="E0", rq_id="RQ2", paper_id="P2", text="Reviewers kept the final decision on every record.",
                            facets=["f"], page=3, finding="Les relecteurs gardent la décision finale sur chaque article.")

    synthesis = _synthesis()
    outcome = quality_stage(synthesis, EVIDENCE, QUESTIONS[:2], ARTIFACTS, relevance_checker=checker, evidence_repairer=repairer)
    assert asked == ["A2"]  # une seule tentative par affirmation signalée
    assert [c["id"] for c in outcome.final_report["claims"]] == ["A1", "A2-r"]
    assert outcome.final_report["claims"][1]["evidence_ids"] == ["E3"]
    assert [e.id for e in outcome.kept_added_evidence] == ["E3"] and outcome.removed_evidence_ids == {"E2"}
    assert outcome.result.state.quality.verdict == "ACCEPT"
    validated = validated_execution(synthesis.adaptive, outcome.removed_evidence_ids, outcome.kept_added_evidence)
    text = " ".join(section.content for section in validated.sections)
    assert "[E2]" not in text and "[E3]" in text and "décision finale" in text


def test_reparation_sans_nouvelle_preuve_retire_l_affirmation():
    def checker(claims):
        return {"A2": "hors sujet"} if any(c["id"] == "A2" for c in claims) else {}

    outcome = quality_stage(_synthesis(), EVIDENCE, QUESTIONS[:2], ARTIFACTS, relevance_checker=checker,
                            evidence_repairer=lambda claim: None)
    assert [c["id"] for c in outcome.final_report["claims"]] == ["A1"] and outcome.added_evidence == []


# --- Messages de réparation structurés ----------------------------------------------------------

from slrresearch.pipeline.slr_quality import ClaimJudgeDecision, build_claim_judge, flagged_claim_ids  # noqa: E402


class StructuredModel:
    def __init__(self, decision):
        self.decision, self.prompts = decision, []

    def with_structured_output(self, schema):
        assert schema is ClaimJudgeDecision
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.decision


def test_juge_structure_conteste_une_affirmation_qui_part_en_reparation_rag():
    model = StructuredModel(ClaimJudgeDecision(verdict="ACCEPT", score=0.9, feedback=["RAS"],
                                               unsupported=[{"claim_id": "A2", "reason": "la citation parle d'autre chose"},
                                                            {"claim_id": "Z9", "reason": "inconnue, ignorée"}]))
    outcome = quality_stage(_synthesis(), EVIDENCE, QUESTIONS[:2], ARTIFACTS, judge=build_claim_judge(model))
    first = outcome.history[0]
    assert first.verdict == "REVISE" and first.repair_target == "rag" and flagged_claim_ids(first) == {"A2"}
    assert [c["id"] for c in outcome.final_report["claims"]] == ["A1"]
    assert "unsupported" in model.prompts[0]


def test_le_texte_du_feedback_ne_route_plus_aucune_reparation():
    report = evaluate_rules(build_writing_artifact(_synthesis(), EVIDENCE, QUESTIONS[:2]), EVIDENCE, {"RQ1", "RQ2"})
    noisy = report.model_copy(update={"feedback": ["Réviser A1 : écrit par un juge en texte libre"]})
    assert flagged_claim_ids(noisy) == set()
