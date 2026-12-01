"""PICOC dérivé du plan de requêtes : rejoue une décomposition Groq réelle, aucun appel LLM ni réseau."""

import json
from pathlib import Path

import pytest

from slrresearch.core.picoc import PICOC_ELEMENTS, Picoc, PicocTerm
from slrresearch.pipeline import slr_pipeline
from slrresearch.pipeline.slr_components import build_offline_components
from slrresearch.protocol.handoff import SearchPlanArtifact, load_search_plan
from slrresearch.protocol.query_planning import (
    Concept, ConceptFacet as F, ConceptRole, FACET_TO_PICOC, RQConceptMap, build_query_plan, picoc_from_maps,
    picoc_from_plan,
)
from slrresearch.protocol.query_planning.runner import DEFAULT_TOPIC, SavedResponseModel, load_decomposition, questions_from_texts
from slrresearch.screening.artifacts import PaperRecord
from slrresearch.screening.llm_screening_agent import build_screening_messages

LIVE = Path(__file__).parent / "fixtures" / "pdm_live_gpt_oss_20b.json"
COURSE = Path(__file__).resolve().parents[2] / "data" / "course_artifacts"


@pytest.fixture
def questions():
    return questions_from_texts([rq["question"] for rq in json.loads(LIVE.read_text(encoding="utf-8"))["rqs"]])


@pytest.fixture
def plan(questions):
    return build_query_plan(SavedResponseModel(load_decomposition(LIVE)), DEFAULT_TOPIC, questions)


def _c(label, facet, terms, role=ConceptRole.ESSENTIAL):
    return Concept(label=label, facet=facet, role=role, terms=terms)


def test_chaque_facette_a_un_element_picoc():
    assert set(FACET_TO_PICOC) == set(F)
    assert set(FACET_TO_PICOC.values()) == set(PICOC_ELEMENTS)


def test_picoc_reel_couvre_les_cinq_elements(plan):
    picoc = picoc_from_plan(plan)
    assert picoc.missing() == []
    assert picoc.intervention[0].label == "Generative AI" and picoc.intervention[0].essential
    assert any("Predictive Maintenance" in t for item in picoc.population for t in item.terms)
    assert picoc.comparison and picoc.context
    # Défaut réel de la décomposition : RQ2 classe le domaine en contexte, pas en population.
    assert picoc.rq_missing_required() == {"RQ2": ["population"]}


def test_concept_partage_fusionne_et_essentiels_en_tete():
    maps = [
        RQConceptMap(rq_id="RQ1", question="Q1", concepts=[
            _c("data", F.DATA, ["sensor data"], ConceptRole.COMPLEMENTARY), _c("llm", F.TECHNOLOGY, ["LLM"])]),
        RQConceptMap(rq_id="RQ2", question="Q2", concepts=[
            _c("LLM", F.TECHNOLOGY, ["large language models"]), _c("triage", F.TASK, ["ticket triage"])]),
    ]
    picoc = picoc_from_maps(maps)
    assert len(picoc.intervention) == 1
    assert picoc.intervention[0].rq_ids == ["RQ1", "RQ2"]
    assert picoc.intervention[0].terms == ["LLM", "large language models"]
    assert [i.label for i in picoc.population] == ["triage", "data"]  # l'essentiel passe devant
    assert picoc.rq_coverage == {"RQ1": ["population", "intervention"], "RQ2": ["population", "intervention"]}
    assert picoc.missing() == ["comparison", "outcome", "context"]


PAPER = PaperRecord(id="P1", title="LLM screening", abstract="Study selection with LLMs.", source="test", url="", open_access=True)


def test_prompt_de_screening_inchange_sans_picoc():
    base = build_screening_messages(PAPER, "sujet", {"llm"}, {"medicine"})
    assert build_screening_messages(PAPER, "sujet", {"llm"}, {"medicine"}, Picoc()) == base
    assert "PICOC" not in base[1].content


def test_prompt_de_screening_contient_les_criteres_picoc():
    picoc = Picoc(population=[PicocTerm(label="study selection", terms=["study selection", "abstract screening"])],
                  intervention=[PicocTerm(label="LLM", terms=["large language models"])])
    content = build_screening_messages(PAPER, "sujet", {"llm"}, {"medicine"}, picoc)[1].content
    assert "Population (P) : study selection (study selection, abstract screening)" in content
    assert "Intervention (I) : LLM (large language models)" in content
    assert "Comparaison" not in content  # élément vide : pas de ligne
    assert content.index("PICOC") < content.index("Titre :")


def test_picoc_persiste_dans_le_plan_de_recherche(plan, questions, tmp_path):
    artifact = slr_pipeline.search_plan_stage(DEFAULT_TOPIC, questions, query_plan=plan)
    path = tmp_path / "search_plan.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    assert load_search_plan(path).picoc == picoc_from_plan(plan)


def test_ancien_plan_sans_picoc_reste_valide():
    payload = {  # artefact écrit avant l'ajout du PICOC (pas de clé picoc)
        "origin": "slr_pipeline", "produced_by": "TD02", "topic": "LLM screening",
        "questions": [{"identifier": "RQ1", "question": "Comment les LLM trient-ils les études ?"}],
        "queries": {"openalex": "q", "crossref": "q", "semantic_scholar": "q"},
    }
    assert SearchPlanArtifact.model_validate(payload).picoc is None


@pytest.mark.parametrize("enabled", [True, False])
def test_pipeline_transmet_le_picoc_au_screening_et_au_rapport(plan, tmp_path, monkeypatch, enabled):
    seen = []
    real = slr_pipeline.screening_stage

    def spy(*args, **kwargs):
        seen.append(kwargs.get("picoc"))
        return real(*args, **kwargs)

    monkeypatch.setattr(slr_pipeline, "build_query_plan", lambda *a: plan)
    monkeypatch.setattr(slr_pipeline, "screening_stage", spy)
    components = build_offline_components(COURSE)
    components.derive_concepts = True
    config = slr_pipeline.SLRConfig(topic="LLM screening for systematic reviews", workdir=tmp_path, picoc_screening=enabled)
    result = slr_pipeline.run_slr(config, components)
    assert seen and all((p is not None) == enabled for p in seen)
    assert "### Périmètre PICOC" in result.report
    assert "RQ2 ne précise pas de population" in result.report
    assert load_search_plan(tmp_path / "artifacts" / "search_plan.json").picoc is not None
