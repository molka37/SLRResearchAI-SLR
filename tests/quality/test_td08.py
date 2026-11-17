"""TD08 — un test ciblé par TODO, sur un mini-cas reproduisant A5 (affirmation mal soutenue)."""

import pytest

from slrresearch.core.evidence import EvidenceItem
from slrresearch.quality.orchestrator import (
    FULL_TRANSITIONS, full_pipeline_run, full_supervisor_run, make_handoff, validate_handoff,
)
from slrresearch.quality.quality_agent import build_llm_judge, evaluate_rules, parse_claims, run_quality_loop
from slrresearch.quality.quality_models import Claim, Handoff, QualityJudgeDecision, SharedState
from slrresearch.quality.td08_runtime import artifact_writer, build_state

EVIDENCE = [
    EvidenceItem(id="E1", rq_id="RQ1", paper_id="P1", text="t", facets=["f"], page=1,
                 finding="Sensitivity reached 0.97 for GPT-4 abstract screening."),
    EvidenceItem(id="E2", rq_id="RQ2", paper_id="P2", text="t", facets=["f"], page=1,
                 finding="Human oversight remains necessary for prompt refinement."),
]
REQUIRED = {"RQ1", "RQ2"}
SECTIONS = [{"rq_id": "RQ1", "content": "..."}, {"rq_id": "RQ2", "content": "..."}]
GOOD_A5 = {"id": "A5", "rq_id": "RQ2", "text": "Human oversight remains necessary.", "evidence_ids": ["E2"]}
BAD_A5 = {"id": "A5", "rq_id": "RQ2", "text": "LLMs eliminate every cost of reviewing.", "evidence_ids": ["E2"]}
A1 = {"id": "A1", "rq_id": "RQ1", "text": "GPT-4 sensitivity reached 0.97 in screening.", "evidence_ids": ["E1"]}
DRAFT = {"sections": SECTIONS, "claims": [A1, BAD_A5]}
REPAIRED = {"sections": SECTIONS, "claims": [A1, GOOD_A5]}
OBJECTIVE = "Produire un rapport SLR contrôlé."


def _evaluate(report):
    return evaluate_rules(report, EVIDENCE, REQUIRED)


def _workers():
    calls = {"writing": 0}

    def writing(_state):
        calls["writing"] += 1
        return REPAIRED if calls["writing"] > 1 else DRAFT

    return {"search": lambda s: {"papers": []}, "screening": lambda s: {"decisions": []},
            "rag": lambda s: {"evidence": []}, "writing": writing, "quality": lambda s: s.report}


def test_todo_1_claims_valides():
    claims = parse_claims(DRAFT)
    assert len(claims) == 2 and all(isinstance(c, Claim) for c in claims)
    assert parse_claims({}) == []


def test_todo_2_couverture_diminue_si_section_manquante():
    assert _evaluate(REPAIRED).rq_coverage == 1
    assert _evaluate({**REPAIRED, "sections": SECTIONS[:1]}).rq_coverage == 0.5


def test_todo_3_a5_non_soutenue_revise_vers_rag():
    quality = _evaluate(DRAFT)
    assert {f.claim_id: f.status for f in quality.findings}["A5"] == "unsupported"
    assert quality.verdict == "REVISE" and quality.repair_target == "rag"
    assert _evaluate(REPAIRED).verdict == "ACCEPT"
    unknown = _evaluate({"sections": SECTIONS, "claims": [{**A1, "evidence_ids": ["E99"]}]})
    assert unknown.citation_validity == 0 and unknown.verdict == "REVISE"


class _Judge:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def with_structured_output(self, schema):
        assert schema is QualityJudgeDecision
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def test_todo_4_juge_structure_ne_rend_pas_acceptable_une_preuve_non_ancree():
    model = _Judge({"verdict": "ACCEPT", "score": 1.0, "feedback": ["RAS"]})
    judged = build_llm_judge(model)(DRAFT, _evaluate(DRAFT))
    assert len(model.prompts) == 1 and "Contrôle" in model.prompts[0]
    assert judged.verdict == "REVISE" and judged.llm_calls == 1 and "RAS" in judged.feedback


def test_todo_5_reflexion_bornee():
    accepted = run_quality_loop(DRAFT, EVIDENCE, REQUIRED, artifact_writer(REPAIRED), max_revisions=1)
    assert accepted["quality"].verdict == "ACCEPT" and len(accepted["history"]) == 2
    calls = []
    escalated = run_quality_loop(DRAFT, EVIDENCE, REQUIRED, lambda r, f: calls.append(f) or r, max_revisions=0)
    assert escalated["quality"].verdict == "ESCALATE" and not calls  # Writer jamais appelé


def test_todo_6_handoff_permissions_preuves_budget():
    state = build_state(DRAFT, EVIDENCE, OBJECTIVE)
    validate_handoff(make_handoff("rag", "writing", state), FULL_TRANSITIONS, {"E1", "E2"})
    with pytest.raises(PermissionError):
        validate_handoff(make_handoff("search", "writing", state), FULL_TRANSITIONS, {"E1", "E2"})
    with pytest.raises(ValueError):
        validate_handoff(make_handoff("rag", "writing", state), FULL_TRANSITIONS, {"E1"})
    negative = Handoff.model_construct(**{**make_handoff("rag", "writing", state).model_dump(), "budget_left": -1})
    with pytest.raises(ValueError):
        validate_handoff(negative, FULL_TRANSITIONS, {"E1", "E2"})


def test_todo_7_pipeline_fixe_escalade_sur_a5():
    result = full_pipeline_run(build_state({}, EVIDENCE, OBJECTIVE, budget=8), _workers(), _evaluate)
    assert result.transitions == ["search→screening", "screening→rag", "rag→writing", "writing→quality", "quality→escalate"]
    assert [(h.source, h.target) for h in result.handoffs][2] == ("rag", "writing")
    assert result.handoffs[2].artifact == {"evidence": []} and result.status == "ESCALATE"


# Chemin A5 complet = 4 handoffs initiaux + 1 évaluation Quality + 3 handoffs de réparation
# (quality→rag, rag→writing, writing→quality) : il faut max_handoffs >= 8 et un budget >= 7.
def test_todo_8_superviseur_route_a5_vers_rag_puis_accepte():
    result = full_supervisor_run(build_state({}, EVIDENCE, OBJECTIVE, budget=8), _workers(), _evaluate, max_handoffs=8)
    assert result.transitions[4:] == ["quality→rag", "rag→writing", "writing→quality", "quality→finish"]
    assert result.status == "FINISH" and result.state.quality.verdict == "ACCEPT"
    assert result.state.history[-3:] == ["rag", "writing", "quality"]


def test_todo_8_budget_insuffisant_escalade_sans_boucler():
    result = full_supervisor_run(build_state({}, EVIDENCE, OBJECTIVE, budget=6), _workers(), _evaluate, max_handoffs=8)
    assert result.status == "BUDGET_EXHAUSTED" and result.transitions[-1] == "quality→escalate"
