"""Isolation des erreurs : un appel LLM / réseau en échec ne fait pas tomber tout le run."""

from pathlib import Path
from types import SimpleNamespace

from slrresearch.core.evidence import EvidenceItem
from slrresearch.pipeline.slr_components import HashingEmbeddings, build_offline_components, quote_extractor
from slrresearch.pipeline.slr_pipeline import (
    SLRConfig,
    evidence_stage,
    limitation_replanner,
    make_rule_based_planner,
    run_slr,
    synthesis_stage,
)
from slrresearch.pipeline.slr_quality import quality_stage
from slrresearch.rag.diagnostics import rag_behaviour
from slrresearch.rag.rag_artifacts import SourceDocument

ROOT = Path(__file__).parents[2]
QUESTIONS = [SimpleNamespace(identifier="RQ1", question="How do LLMs improve screening recall?")]
DOCS = [
    SourceDocument(paper_id=f"D{i}", title=f"Étude D{i}",
                   pages=[f"Recall was 0.9{i} for few-shot prompting and human oversight remains important for validation."])
    for i in range(1, 6)
]


class RateLimitError(Exception):
    """Même nom que l'erreur Groq après épuisement des nouvelles tentatives."""


def failing_for(paper_ids: set[str] | None = None):
    """Extracteur qui échoue pour `paper_ids` (tous si None) et compte ses appels."""
    calls = []

    def extract(question, context):
        calls.append(context)
        if paper_ids is None or any(f"[PAPER {pid}]" in context for pid in paper_ids):
            raise RateLimitError("Rate limit reached for model")
        return quote_extractor(question, context)

    extract.calls = calls
    return extract


# --- Étape des preuves ----------------------------------------------------------------------


def test_un_couple_en_erreur_n_empeche_pas_les_autres():
    outcome = evidence_stage(DOCS[:3], QUESTIONS, embeddings=HashingEmbeddings(), extractor=failing_for({"D2"}))
    assert {e.paper_id for e in outcome.items} == {"D1", "D3"}
    errored = [t for t in outcome.traces if t["outcome"] == "error"]
    assert [t["paper_id"] for t in errored] == ["D2"] and errored[0]["error"].startswith("RateLimitError")
    assert outcome.errors[0]["step"] == "evidence" and outcome.errors[0]["paper_id"] == "D2"
    assert rag_behaviour({"traces": outcome.traces})["errors"] == 1


def test_erreurs_repetees_ouvrent_le_disjoncteur_et_les_couples_restants_ne_sont_pas_tentes():
    extractor = failing_for(None)
    outcome = evidence_stage(DOCS, QUESTIONS, embeddings=HashingEmbeddings(), extractor=extractor)
    assert len(extractor.calls) == 3  # plus aucun appel après 3 échecs d'affilée
    assert [t["outcome"] for t in outcome.traces] == ["error"] * 3 + ["skipped"] * 2
    assert not outcome.items and outcome.errors[-1].get("breaker_opened")


def test_facettes_llm_en_echec_basculent_sur_les_facettes_generiques():
    def broken(rq_id, question):
        raise RateLimitError("quota")

    outcome = evidence_stage(DOCS[:1], QUESTIONS, embeddings=HashingEmbeddings(), extractor=quote_extractor,
                             facet_provider=broken)
    assert outcome.items and [f.id for f in outcome.facets_by_rq["RQ1"]] == ["rq1_results", "rq1_practice"]
    assert outcome.errors == [{"step": "facets", "rq_id": "RQ1", "error": "RateLimitError: quota",
                               "error_type": "RateLimitError"}]


# --- Contrôle qualité -----------------------------------------------------------------------

Q3 = [SimpleNamespace(identifier=f"RQ{i}", question=f"Question {i} ?") for i in (1, 2, 3)]
EVIDENCE = [
    EvidenceItem(id="E1", rq_id="RQ1", paper_id="P1", text="Sensitivity reached 0.97 with GPT-4.", facets=["f"], page=1,
                 finding="La sensibilité atteint 0,97 avec GPT-4 pour le screening."),
    EvidenceItem(id="E2", rq_id="RQ2", paper_id="P2", text="Human oversight remains necessary.", facets=["f"], page=2,
                 finding="Le contrôle humain reste nécessaire pour affiner les prompts."),
]
ARTIFACTS = {"search": {"papers": []}, "screening": {"decisions": []}, "rag": {"evidence": []}}


def _synthesis():
    return synthesis_stage(EVIDENCE, make_rule_based_planner({}), limitation_replanner, "Produire une note.")


def test_juge_injoignable_le_controle_deterministe_fait_foi():
    def unreachable(report, rule_report):
        raise RateLimitError("quota")

    outcome = quality_stage(_synthesis(), EVIDENCE, Q3[:2], ARTIFACTS, judge=unreachable)
    assert outcome.result.status == "FINISH"
    assert outcome.errors[0]["step"] == "judge" and outcome.errors[0]["error_type"] == "RateLimitError"


def test_pertinence_en_echec_est_retentee_a_l_evaluation_suivante():
    seen = []

    def flaky(claims):
        seen.append([c["id"] for c in claims])
        if len(seen) == 1:
            raise RateLimitError("quota")
        return {}

    # RQ3 sans preuve : 1re évaluation REVISE (couverture), donc une 2e évaluation a lieu.
    outcome = quality_stage(_synthesis(), EVIDENCE, Q3, ARTIFACTS, relevance_checker=flaky)
    assert seen == [["A1", "A2"], ["A1", "A2"]]  # pas mises en cache comme « pertinentes » après l'échec
    assert [e["step"] for e in outcome.errors] == ["relevance"]
    assert outcome.result.status == "FINISH"


def test_reparation_rag_en_echec_retire_l_affirmation_sans_arreter_la_boucle():
    def checker(claims):
        return {"A2": "hors sujet"} if any(c["id"] == "A2" for c in claims) else {}

    def repairer(claim):
        raise RateLimitError("quota")

    outcome = quality_stage(_synthesis(), EVIDENCE, Q3[:2], ARTIFACTS, relevance_checker=checker, evidence_repairer=repairer)
    assert [c["id"] for c in outcome.final_report["claims"]] == ["A1"]
    assert outcome.errors[0] == {"step": "repair", "claim_id": "A2", "error": "RateLimitError: quota",
                                 "error_type": "RateLimitError"}


# --- Chaîne complète --------------------------------------------------------------------------


def _offline(tmp_path, extractor):
    components = build_offline_components(ROOT / "data" / "course_artifacts")
    original = components.extractor
    components.extractor = lambda question, context: extractor(question, context, original)
    events = []
    config = SLRConfig(topic="Utilisation des LLM pour assister le screening des SLR", workdir=tmp_path / "run",
                       on_event=lambda kind, **data: events.append((kind, data)))
    return run_slr(config, components), events


def test_chaine_termine_malgre_un_couple_en_erreur_et_le_signale(tmp_path):
    state = {"n": 0}

    def once_failing(question, context, original):
        state["n"] += 1
        if state["n"] == 1:
            raise RateLimitError("Rate limit reached")
        return original(question, context)

    result, events = _offline(tmp_path, once_failing)
    assert result.status == "completed" and result.flow["evidence_errors"] == 1
    assert "Couples (RQ, étude) en erreur d'appel (LLM / réseau) | 1" in result.report
    assert any(kind == "agent_detail" and "Échec isolé" in data["detail"] for kind, data in events)


def test_chaine_sans_aucune_preuve_apres_erreurs_s_arrete_proprement(tmp_path):
    def always_failing(question, context, original):
        raise RateLimitError("quota épuisé")

    result, _ = _offline(tmp_path, always_failing)
    assert result.status == "halted" and result.halted_at == "TD05-06 preuves"
    assert result.flow["evidence_errors"] + result.flow["evidence_skipped"] == len(result.questions) * result.flow["fulltext_retrieved"]
    assert "Erreur d'appel" in result.report


# --- Cadrage --------------------------------------------------------------------------------------


def test_llm_injoignable_au_cadrage_arrete_proprement_le_run(tmp_path):
    class Down:
        def invoke(self, prompt):
            raise RateLimitError("quota épuisé")

    components = build_offline_components(ROOT / "data" / "course_artifacts")
    components.model = Down()
    result = run_slr(SLRConfig(topic="Sujet", workdir=tmp_path / "run"), components)
    assert result.status == "halted" and result.halted_at == "TD01-02 questions"
    assert result.stages[0]["status"] == "error" and result.stages[0]["error"].startswith("RateLimitError")
