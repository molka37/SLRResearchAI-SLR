"""Filtre A « population ET intervention » (PICOC) et décision du LLM seul quand A s'abstient. Sans LLM réel."""

import pytest

from slrresearch.core.picoc import Picoc, PicocTerm
from slrresearch.pipeline.slr_pipeline import picoc_rule_decisions, screening_stage
from slrresearch.screening.llm_screening_agent import LLMScreeningDecision
from slrresearch.search.contracts import PaperRecord

PICOC = Picoc(
    population=[PicocTerm(label="Predictive Maintenance", terms=["predictive maintenance", "failure prediction"])],
    intervention=[PicocTerm(label="Generative AI", terms=["generative AI", "GAN"])],
)
ABSTRACT = "This paper studies the problem in depth with a new method."


def paper(pid, title, abstract=ABSTRACT):
    return PaperRecord(source="openalex", id=pid, title=title, abstract=abstract, doi="", url="", open_access=False)


class FakeLLM:
    """verdicts : id → (décision, confiance, demande d'humain) ; la preuve est le titre (donc vérifiée)."""

    def __init__(self, verdicts):
        self.verdicts = verdicts

    def with_structured_output(self, schema):
        owner = self

        class Structured:
            def invoke(self, messages):
                lines = messages[1].content.splitlines()
                pid = next(l.split(": ", 1)[1] for l in lines if l.startswith("Identifiant"))
                title = next(l.split(": ", 1)[1] for l in lines if l.startswith("Titre"))
                decision, confidence, human = owner.verdicts[pid]
                return LLMScreeningDecision(paper_id="x", decision=decision, confidence=confidence, reasons=["test"],
                                            evidence="" if decision == "uncertain" else title, needs_human_review=human)

        return Structured()


# --- Filtre A PICOC ---------------------------------------------------------


def test_regle_picoc_exige_population_et_intervention():
    papers = [
        paper("PI", "Generative AI for predictive maintenance"),
        paper("I", "Generative AI for maintenance planning"),
        paper("P", "Maintenance prédictive des pompes"),
        paper("FR", "IA et maintenance prédictive : un GAN pour la Failure Prediction"),
    ]
    decisions = picoc_rule_decisions(papers, PICOC, set(), {"medicine"})
    assert decisions["PI"].decision == "include"
    assert decisions["I"].decision == "uncertain"
    assert any("intervention trouvée (Generative AI, generative AI), population absente" in r for r in decisions["I"].reasons)
    assert decisions["P"].decision == "uncertain"  # « prédictive » sans accent ≠ terme anglais : pas d'inclusion
    assert decisions["FR"].decision == "include"  # GAN + failure prediction, accents et casse ignorés


def test_regle_picoc_mots_entiers_exclusion_prioritaire_et_terme_explicite():
    papers = [
        paper("ORG", "Organization of predictive maintenance teams"),  # « GAN » dans « organization » : pas un signal
        paper("MED", "Generative AI for predictive maintenance in medicine"),
        paper("USER", "A screening tool"),
    ]
    decisions = picoc_rule_decisions(papers, PICOC, {"screening"}, {"medicine"})
    assert decisions["ORG"].decision == "uncertain"
    assert decisions["MED"].decision == "exclude" and decisions["MED"].needs_human_review  # conflit inclusion/exclusion
    assert decisions["USER"].decision == "include"  # terme d'inclusion donné par l'utilisateur : un seul suffit


# --- Décision du LLM seul sur abstention de A --------------------------------


PAPERS = [
    paper("OFF", "Facial attractiveness in mandrills"),  # A sans signal
    paper("LOW", "An ambiguous study on assets"),  # A sans signal, LLM peu sûr
    paper("ASK", "Another unrelated study"),  # A sans signal, LLM demande un humain
    paper("NOABS", "Maintenance study", abstract=""),  # résumé absent
    paper("CONFLICT", "Generative AI for predictive maintenance"),  # A inclut, LLM exclut
]
VERDICTS = {"OFF": ("exclude", 0.95, False), "LOW": ("exclude", 0.6, False), "ASK": ("exclude", 0.9, True),
            "NOABS": ("exclude", 0.9, False), "CONFLICT": ("exclude", 0.9, False)}


def run(threshold):
    return screening_stage(PAPERS, "sujet", set(), {"medicine"}, llm_model=FakeLLM(VERDICTS), picoc=PICOC,
                           picoc_rule=True, llm_alone_threshold=threshold, max_workers=1)


def test_llm_tranche_seul_seulement_si_a_sabstient_et_quil_est_sur():
    outcome = run(0.80)
    by_id = {d["paper_id"]: d for d in outcome.details}
    assert by_id["OFF"]["auto_rule"] == "llm_alone" and by_id["OFF"]["final_decision"] == "exclude"
    record = next(r for r in outcome.records if r.paper_id == "OFF")
    assert record.decided_by == "automatic" and record.reason.startswith("Règles sans signal")
    assert {p["paper_id"] for p in outcome.pending} == {"LOW", "ASK", "NOABS", "CONFLICT"}
    assert outcome.stats["llm_alone"] == 1 and outcome.stats["pending"] == 4


def test_sans_seuil_la_regle_du_td05_est_conservee():
    outcome = run(None)
    assert outcome.stats["llm_alone"] == 0 and outcome.stats["pending"] == len(PAPERS)


@pytest.mark.parametrize("picoc_rule", [False, True])
def test_sans_picoc_le_filtre_a_reste_celui_du_td05(picoc_rule):
    """Sans PICOC, `picoc_rule` est sans effet : même filtre à règles qu'avant."""
    outcome = screening_stage(PAPERS, "sujet", {"generative ai"}, {"medicine"}, picoc=None, picoc_rule=picoc_rule)
    assert {d["paper_id"]: d["a_decision"] for d in outcome.details}["CONFLICT"] == "include"
