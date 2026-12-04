"""Régressions observées avec une réponse réelle de Groq (gpt-oss-20b), rejouée sans aucun appel."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from slrresearch.core.cache import DiskCache
from slrresearch.core.config import PLANNING_MAX_TOKENS, tune_for_planning
from slrresearch.core.llm import JsonFallbackModel
from slrresearch.pipeline import slr_pipeline
from slrresearch.pipeline.slr_components import build_offline_components
from slrresearch.pipeline.slr_pipeline import planned_searches, search_plan_stage, search_stage, select_rq_queries, state_to_artifact
from slrresearch.protocol.query_planning import (
    Concept, ConceptFacet as F, ConceptRole, QueryPlanningError, RQConceptMap, build_query_plan,
    build_query_plan_from_maps, to_legacy_queries,
)
from slrresearch.protocol.query_planning.runner import DEFAULT_TOPIC, SavedResponseModel, load_decomposition, questions_from_texts
from slrresearch.search.policies import ScriptedPolicy
from slrresearch.search.tools import SearchTool, ToolRegistry

LIVE = Path(__file__).parent / "fixtures" / "pdm_live_gpt_oss_20b.json"


@pytest.fixture
def questions():
    return questions_from_texts([rq["question"] for rq in json.loads(LIVE.read_text(encoding="utf-8"))["rqs"]])


@pytest.fixture
def plan(questions):
    return build_query_plan(SavedResponseModel(load_decomposition(LIVE)), DEFAULT_TOPIC, questions)


def _concept(label, facet, terms):
    return Concept(label=label, facet=facet, role=ConceptRole.ESSENTIAL, terms=terms)


def test_requete_transversale_garde_la_maintenance_predictive(plan):
    legacy = to_legacy_queries(plan)
    assert legacy["crossref"] == legacy["semantic_scholar"] == "Generative AI Predictive Maintenance"
    assert '"Predictive Maintenance"' in legacy["openalex"] and " AND " in legacy["openalex"]
    assert plan.legacy_mapping.strategy == "shared_essential_concepts+domain_anchor"


def test_repli_sans_concept_commun_ecarte_le_critere_mesure():
    maps = [
        RQConceptMap(rq_id="RQ1", question="Q1", concepts=[
            _concept("llm", F.TECHNOLOGY, ["large language models"]), _concept("accuracy", F.OUTCOME, ["screening accuracy"])]),
        RQConceptMap(rq_id="RQ2", question="Q2", concepts=[
            _concept("cost", F.OUTCOME, ["screening cost"]), _concept("review", F.TASK, ["systematic review"])]),
    ]
    query = to_legacy_queries(build_query_plan_from_maps("t", maps))["openalex"]
    assert query == '("large language models") AND ("systematic review")'


@pytest.mark.parametrize("error", [RuntimeError("429 rate limit"), ConnectionError("réseau")])
def test_erreur_api_devient_une_erreur_de_plan(questions, error):
    class Down:
        def with_structured_output(self, schema):
            return self

        def invoke(self, *args, **kwargs):
            raise error

    with pytest.raises(QueryPlanningError, match=str(error)):
        build_query_plan(Down(), DEFAULT_TOPIC, questions)


def test_chaque_rq_est_recherchee_sans_augmenter_le_volume(plan, questions):
    artifact = search_plan_stage(DEFAULT_TOPIC, [SimpleNamespace(**vars(q)) for q in questions], query_plan=plan)
    decisions = planned_searches(artifact)
    selected = select_rq_queries(plan)
    assert [q.rq_id for q in selected] == ["RQ1", "RQ2", "RQ3"]
    assert all(len(q.essential_concepts) >= 2 for q in selected)
    assert sum(d["limit"] for d in decisions) == 30

    calls = []

    def backend(name):
        def search(query, limit):
            calls.append((name, query))
            return [{"id": f"{name}-{len(calls)}", "title": f"Article {len(calls)}"}]

        return SearchTool(name, search)

    registry = ToolRegistry([backend(n) for n in ("openalex", "crossref", "semantic_scholar")])
    state = search_stage(artifact, registry, ScriptedPolicy([*decisions, {"action": "finish"}]), len(decisions) + 1)
    assert {("openalex", q.boolean_query) for q in selected} <= set(calls) and len(calls) == len(set(calls)) == len(decisions)
    exported = state_to_artifact(state, DEFAULT_TOPIC)
    assert exported.search.sources_attempted == ["openalex", "crossref", "semantic_scholar"]
    assert {q.boolean_query for q in selected} <= set(exported.search.queries.values())


def test_rq2_broad_n_exige_que_la_technologie_et_le_domaine(plan):
    rq2 = plan.get("RQ2-broad")
    assert rq2.essential_concepts == ["Generative AI", "Predictive Maintenance"]
    assert set(rq2.relaxed_concepts) == {"Traditional Predictive Maintenance", "Economic Impact", "Operational Impact"}


def test_chaque_rq_execute_une_requete_distincte_de_la_requete_principale(plan):
    selected = {q.rq_id: q for q in select_rq_queries(plan)}
    assert {q.query_type for q in selected.values()} == {"focused"}
    queries = [q.boolean_query for q in selected.values()]
    assert len(set(queries)) == 3 and plan.topic_query.boolean_query not in queries
    for query in queries:  # sujet commun conservé, angle de la RQ ajouté en un seul groupe OU
        assert query.startswith(plan.topic_query.boolean_query + " AND (")
    assert '"Economic Impact" OR ' in selected["RQ2"].boolean_query
    assert '"Operational Impact"' in selected["RQ2"].boolean_query
    assert '"Synthetic Failure Data"' in selected["RQ3"].boolean_query
    assert '"Model Robustness"' in selected["RQ3"].boolean_query


def test_reglage_du_modele_reserve_a_gpt_oss():
    tuned = tune_for_planning(SimpleNamespace(max_tokens=None, reasoning_effort=None), "openai/gpt-oss-20b")
    assert (tuned.max_tokens, tuned.reasoning_effort) == (PLANNING_MAX_TOKENS, "low")
    assert tuned.model_kwargs == {"response_format": {"type": "json_object"}}
    other = tune_for_planning(SimpleNamespace(max_tokens=None), "llama-3.3-70b-versatile")
    assert other.max_tokens is None and not hasattr(other, "reasoning_effort")


def test_mode_json_un_seul_appel_sans_sortie_structuree(questions):
    calls = []

    class JsonModeModel:
        model_kwargs = {"response_format": {"type": "json_object"}}

        def with_structured_output(self, schema):
            raise AssertionError("appel d'outil inutile en mode JSON")

        def invoke(self, prompt):
            calls.append(prompt)
            return SimpleNamespace(content=LIVE.read_text(encoding="utf-8"))

    assert build_query_plan(JsonModeModel(), DEFAULT_TOPIC, questions).rq_plans
    assert len(calls) == 1


def test_reponse_invalide_retiree_du_cache(questions, tmp_path):
    answers = ['{"rqs": [ cassé', LIVE.read_text(encoding="utf-8")]

    class Chat:
        model_kwargs = {"response_format": {"type": "json_object"}}

        def invoke(self, prompt):
            return SimpleNamespace(content=answers.pop(0))

    model = JsonFallbackModel(Chat(), cache=DiskCache(tmp_path))
    # la réponse cassée est retirée du cache, puis le second essai (même appel) réussit
    assert build_query_plan(model, DEFAULT_TOPIC, questions).rq_plans and not answers
    assert build_query_plan(model, DEFAULT_TOPIC, questions).rq_plans  # relu du cache : plus aucun appel


@pytest.mark.parametrize("plan_ok", [True, False])
def test_pipeline_n_extrait_les_anciens_concepts_qu_en_repli(plan, tmp_path, monkeypatch, plan_ok):
    fallback_calls = []

    def fake_plan(*args):
        if not plan_ok:
            raise QueryPlanningError("indisponible")
        return plan

    def fake_derive(*args):
        fallback_calls.append(1)
        return {"task": ["screening"], "technology": ["LLM"]}

    monkeypatch.setattr(slr_pipeline, "build_query_plan", fake_plan)
    monkeypatch.setattr(slr_pipeline, "derive_concepts", fake_derive)
    components = build_offline_components(Path(__file__).resolve().parents[2] / "data" / "course_artifacts")
    components.derive_concepts = True
    slr_pipeline.run_slr(slr_pipeline.SLRConfig(topic="LLM screening for systematic reviews", workdir=tmp_path), components)
    assert len(fallback_calls) == (0 if plan_ok else 1)


def test_termes_de_screening_sans_sigles_trop_courts(plan):
    terms = slr_pipeline.plan_screening_terms(plan)["topic"]
    assert "Predictive Maintenance" in terms and "GAN" not in terms


PARTIAL = Path(__file__).parent / "fixtures" / "pdm_live_domaine_partiel.json"


def test_domaine_present_dans_la_majorite_des_rq_sans_ajouter_de_secteurs():
    """Réponse réelle où RQ3 ne cite pas la maintenance prédictive : le repli réunissait tous les secteurs."""
    payload = load_decomposition(PARTIAL)
    questions = questions_from_texts([rq["question"] for rq in payload["rqs"]])
    legacy = to_legacy_queries(build_query_plan(SavedResponseModel(payload), DEFAULT_TOPIC, questions))
    assert legacy["crossref"] == "Generative AI Predictive Maintenance"
    for sector in ("Energy", "Automotive", "Aerospace", "Oil and Gas", "Manufacturing"):
        assert sector not in legacy["openalex"]


def test_repli_de_domaine_prend_un_seul_concept_et_prefere_la_tache():
    sectors = Concept(label="sectors", facet=F.CONTEXT, role=ConceptRole.CONTEXTUAL, terms=["energy", "automotive"])
    maps = [
        RQConceptMap(rq_id="RQ1", question="Q1", concepts=[
            _concept("llm", F.TECHNOLOGY, ["large language models"]), sectors]),
        RQConceptMap(rq_id="RQ2", question="Q2", concepts=[
            _concept("llm", F.TECHNOLOGY, ["large language models"]), _concept("triage", F.TASK, ["ticket triage"])]),
        RQConceptMap(rq_id="RQ3", question="Q3", concepts=[
            _concept("llm", F.TECHNOLOGY, ["large language models"]), _concept("routing", F.TASK, ["call routing"])]),
    ]
    query = to_legacy_queries(build_query_plan_from_maps("t", maps))["openalex"]
    assert query == '("large language models") AND ("ticket triage")'
