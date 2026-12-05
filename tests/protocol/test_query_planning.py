"""Tests de la génération de requêtes pilotée par les RQ (LLM simulé, aucun appel réseau)."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from slrresearch.pipeline.slr_pipeline import search_plan_stage
from slrresearch.protocol.handoff import EXPECTED_TOOLS, SearchPlanArtifact
from slrresearch.protocol.query_planning import (
    ENGINES, Concept, ConceptFacet, ConceptRole, PlannedQuery, QueryPlanningError, RQConceptMap,
    build_query_plan, build_query_plan_from_maps, to_legacy_queries,
)
from slrresearch.protocol.query_planning.boolean import QuerySyntaxError, parse_boolean, sanitize_term
from slrresearch.protocol.query_planning.decomposition import (
    MAX_PHRASE_WORDS, Decomposition, decompose_research_questions, normalize_decomposition,
)
from slrresearch.protocol.query_planning.models import RQQueryPlan
from slrresearch.protocol.query_planning.validator import REDUNDANCY_JACCARD, revise_plan, validate_rq

FIXTURE = Path(__file__).parent / "fixtures" / "pdm_decomposition.json"
TOPIC = "Impact of Generative AI on Industrial Predictive Maintenance"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _questions(data: dict):
    return [NS(identifier=r["rq_id"], question=r["question"]) for r in data["rqs"]]


class MockModel:
    """LLM simulé : sortie structurée valide, ou texte JSON si `structured=False`, ou texte invalide."""

    def __init__(self, payload=None, *, structured=True, raw=None):
        self.payload, self.structured, self.raw, self.calls = payload, structured, raw, 0

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, prompt):
                outer.calls += 1
                if not outer.structured:
                    raise RuntimeError("tool_use_failed")
                return schema.model_validate(outer.payload)

        return _S()

    def invoke(self, prompt):
        self.calls += 1
        return NS(content=self.raw if self.raw is not None else json.dumps(self.payload))


def _concept(label, role, facet, terms, specialized=(), french=()):
    return Concept(label=label, role=role, facet=facet, terms=list(terms),
                   specialized_terms=list(specialized), french_terms=list(french))


E, C, X = ConceptRole.ESSENTIAL, ConceptRole.COMPLEMENTARY, ConceptRole.CONTEXTUAL
F = ConceptFacet


@pytest.fixture(scope="module")
def plan():
    data = _fixture()
    return build_query_plan(MockModel(data), TOPIC, _questions(data))


# --- syntaxe booléenne ------------------------------------------------------


def test_parse_boolean_accepte_les_requetes_bien_formees():
    assert parse_boolean('("a b" OR c) AND (d OR "e f")') == ["a b", "c", "d", "e f"]


@pytest.mark.parametrize("bad", ["(a AND b", "a AND", "(a OR b AND c)", "()", "a and b", '"abc', "AND a", "a b)"])
def test_parse_boolean_refuse_les_requetes_mal_formees(bad):
    with pytest.raises(QuerySyntaxError):
        parse_boolean(bad)


def test_sanitize_term_retire_les_caracteres_reserves_sans_tronquer():
    assert sanitize_term('"fault, prediction": (a|b)') == "fault prediction a b"
    long_term = "remaining useful life estimation of rotating machinery bearings"
    assert sanitize_term(long_term) == long_term


# --- décomposition / normalisation -----------------------------------------


def test_normalisation_retire_generiques_doublons_et_phrases_sans_tronquer():
    phrase = "a very long sentence that is not really a scientific term at all"
    assert len(phrase.split()) > MAX_PHRASE_WORDS
    data = {"rqs": [{"rq_id": "RQ1", "question": "Q1 long enough?", "concepts": [
        {"label": "alpha", "facet": "technology", "role": "essential",
         "terms": ["Alpha Net", "alpha net", "impact", "approach", phrase, "AND", "alpha-net, v2"]}]}]}
    maps, notes = normalize_decomposition(Decomposition.model_validate(data), [NS(identifier="RQ1", question="Q1")])
    assert maps[0].concepts[0].terms == ["Alpha Net", "alpha-net v2"]
    assert any("générique" in n for n in notes) and any("non tronquée" in n for n in notes)


def test_rq_sans_concept_essentiel_ou_absente_leve_une_erreur():
    only_ctx = {"rqs": [{"rq_id": "RQ1", "question": "Q1", "concepts": [
        {"label": "plant", "facet": "context", "role": "contextual", "terms": ["factory"]}]}]}
    with pytest.raises(QueryPlanningError, match="aucun concept essentiel"):
        normalize_decomposition(Decomposition.model_validate(only_ctx), [NS(identifier="RQ1", question="Q1")])
    valid_rq1 = {"rqs": [{"rq_id": "RQ1", "question": "Q1", "concepts": [
        {"label": "alpha", "facet": "technology", "role": "essential", "terms": ["alpha net"]}]}]}
    with pytest.raises(QueryPlanningError, match="RQ2"):  # RQ2 attendue mais absente de la réponse du LLM
        normalize_decomposition(Decomposition.model_validate(valid_rq1),
                                [NS(identifier="RQ1", question="Q1"), NS(identifier="RQ2", question="Q2")])


def test_concept_essentiel_reduit_a_un_mot_generique_leve_une_erreur():
    data = {"rqs": [{"rq_id": "RQ1", "question": "Q1", "concepts": [
        {"label": "thing", "facet": "task", "role": "essential", "terms": ["impact", "method"]}]}]}
    with pytest.raises(QueryPlanningError, match="sans aucun terme"):
        normalize_decomposition(Decomposition.model_validate(data), [NS(identifier="RQ1", question="Q1")])


def test_rq_ou_sujet_vide_et_reponse_llm_invalide():
    with pytest.raises(QueryPlanningError):
        decompose_research_questions(MockModel(), TOPIC, [])
    with pytest.raises(QueryPlanningError):
        decompose_research_questions(MockModel(), "  ", [NS(identifier="RQ1", question="Q")])
    with pytest.raises(QueryPlanningError, match="invalide"):
        decompose_research_questions(MockModel(structured=False, raw="pas du JSON"), TOPIC,
                                     [NS(identifier="RQ1", question="Q")])


def test_json_validate_failed_est_retente_une_fois_puis_abandonne():
    """Groq renvoie parfois 400 json_validate_failed en mode JSON : un second essai, sans relire le cache."""
    data = _fixture()

    class FlakyJsonModel(MockModel):
        def __init__(self, failures):
            super().__init__(data, structured=False)
            self.failures, self.forgotten = failures, 0
            self.model_kwargs = {"response_format": {"type": "json_object"}}  # mode JSON : pas d'appel d'outil

        def invoke(self, prompt):
            if self.failures:
                self.failures -= 1
                self.calls += 1
                raise RuntimeError("Error code: 400 - json_validate_failed")
            return super().invoke(prompt)

        def forget(self, prompt):
            self.forgotten += 1

    model = FlakyJsonModel(failures=1)
    maps, _ = decompose_research_questions(model, TOPIC, _questions(data))
    assert [m.rq_id for m in maps] == [r["rq_id"] for r in data["rqs"]]
    assert model.calls == 2 and model.forgotten == 1

    model = FlakyJsonModel(failures=2)
    with pytest.raises(QueryPlanningError, match="json_validate_failed"):
        decompose_research_questions(model, TOPIC, _questions(data))
    assert model.calls == 2  # pas plus de deux essais : le quota Groq reste borné


def test_la_reponse_refusee_par_groq_apparait_en_tete_de_l_erreur(capsys):
    class GroqError(Exception):  # forme de groq.BadRequestError : le corps JSON est dans `.body`
        def __init__(self, generated):
            super().__init__("Error code: 400 - json_validate_failed " + "x" * 400)
            self.body = {"error": {"code": "json_validate_failed", "failed_generation": generated}}

    class Broken(MockModel):
        model_kwargs = {"response_format": {"type": "json_object"}}

        def invoke(self, prompt):
            raise GroqError('{"rqs":[{"rq_id":"RQ1","concepts":[{"label":"x" CASSÉ')

    with pytest.raises(QueryPlanningError) as info:
        decompose_research_questions(Broken(), TOPIC, [NS(identifier="RQ1", question="Q")])
    # la fin de la réponse est avant le message Groq : elle survit à la troncature à 300 caractères des artefacts
    assert str(info.value).index("CASSÉ") < str(info.value).index("Error code")
    assert "CASSÉ" in capsys.readouterr().err


def test_reponse_reelle_refusee_par_groq_recuperee_sans_nouvel_appel():
    """Réponse gpt-oss enregistrée le 2026-12-05, refusée deux fois par Groq (json_validate_failed) : retours à
    la ligne bruts dans les chaînes ET liste fermée avant RQ3. Elle doit donner un plan complet en un appel."""
    recorded = json.loads((FIXTURE.parent / "pdm_groq_failed_generation.json").read_text(encoding="utf-8"))

    class GroqError(Exception):
        body = {"error": {"code": "json_validate_failed", "failed_generation": recorded["failed_generation"]}}

    class Rejecting(MockModel):
        model_kwargs = {"response_format": {"type": "json_object"}}

        def invoke(self, prompt):
            self.calls += 1
            raise GroqError("Error code: 400 - json_validate_failed")

    model = Rejecting()
    questions = [NS(identifier=q["identifier"], question=q["question"]) for q in recorded["questions"]]
    maps, notes = decompose_research_questions(model, recorded["topic"], questions)
    assert model.calls == 1 and notes == []
    assert [m.rq_id for m in maps] == ["RQ1", "RQ2", "RQ3"]
    labels = [c.label for m in maps for c in m.concepts]
    assert "generative AI models" in labels and not any("\n" in t for m in maps for c in m.concepts for t in c.terms)


def test_reparation_de_liste_seulement_si_le_json_est_invalide():
    from slrresearch.protocol.query_planning.decomposition import parse_decomposition

    concept = '{"label":"generative AI","facet":"technology","role":"essential","terms":["generative AI"]}'
    valid = '{"rqs":[{"concepts":[' + concept + '],"rq_id":"RQ1"}]}'  # rq_id après un tableau : JSON valide
    assert parse_decomposition(valid).rqs[0].rq_id == "RQ1"
    broken = '{"rqs":[{"rq_id":"RQ1","concepts":[' + concept + ']}],"rq_id":"RQ2","concepts":[' + concept + ']}]}'
    assert [r.rq_id for r in parse_decomposition(broken).rqs] == ["RQ1", "RQ2"]


def test_chaines_vides_intercalees_entre_les_rq_ignorees():
    """Forme réellement renvoyée par gpt-oss le 2026-12-04 : `rqs.1` et `rqs.3` étaient des chaînes vides."""
    rq = lambda i: {"rq_id": f"RQ{i}", "concepts": [  # noqa: E731
        {"label": "generative AI", "facet": "technology", "role": "essential", "terms": ["generative AI"]}]}
    questions = [NS(identifier=f"RQ{i}", question=f"Q{i}") for i in (1, 2, 3)]
    decomposition = Decomposition.model_validate({"rqs": [rq(1), "", rq(2), " ", rq(3)]})
    maps, _ = normalize_decomposition(decomposition, questions)
    assert [m.rq_id for m in maps] == ["RQ1", "RQ2", "RQ3"]
    with pytest.raises(QueryPlanningError, match="RQ3"):  # une RQ réellement absente reste refusée
        normalize_decomposition(Decomposition.model_validate({"rqs": [rq(1), "", rq(2)]}), questions)


def test_le_modele_ne_recopie_plus_les_questions():
    from slrresearch.protocol.query_planning.decomposition import build_decomposition_prompt

    question = "Comment l’IA générative améliore-t-elle la maintenance ?"
    prompt = build_decomposition_prompt(TOPIC, [NS(identifier="RQ1", question=question)])
    assert '"question"' not in prompt
    answer = {"rqs": [{"rq_id": "RQ1", "concepts": [
        {"label": "generative AI", "facet": "technology", "role": "essential", "terms": ["generative AI"]}]}]}
    maps, _ = normalize_decomposition(Decomposition.model_validate(answer), [NS(identifier="RQ1", question=question)])
    assert maps[0].question == question  # la question validée est reprise telle quelle, sans passer par le LLM


def test_repli_json_quand_la_sortie_structuree_echoue():
    data = _fixture()
    model = MockModel(data, structured=False)
    plan = build_query_plan(model, TOPIC, _questions(data))
    assert model.calls == 2 and len(plan.rq_plans) == 3


# --- plan : RQ, types, traçabilité ------------------------------------------


def test_chaque_rq_a_ses_requetes_dediees_et_tracables(plan):
    assert [rq.rq_id for rq in plan.rq_plans] == ["RQ1", "RQ2", "RQ3"]
    ids = [q.query_id for q in plan.all_queries()]
    assert len(ids) == len(set(ids))
    for rq in plan.rq_plans:
        assert any(q.query_type == "core" for q in rq.queries)
        for q in rq.queries:
            assert q.query_id.startswith(rq.rq_id + "-") and q.rq_id == rq.rq_id
            assert q.rationale and q.expected_coverage
            assert plan.get(q.query_id) is q


def test_types_omis_quand_il_n_y_a_pas_de_matiere_distincte(plan):
    types = {rq.rq_id: {q.query_type for q in rq.queries} for rq in plan.rq_plans}
    assert types["RQ1"] == {"core", "broad", "technical", "methodological", "application", "focused"}
    assert "methodological" not in types["RQ2"]  # aucun concept de méthode pour RQ2 : pas de requête inventée
    assert {"methodological", "application", "technical"} <= types["RQ3"]


def test_toutes_les_requetes_sont_syntaxiquement_valides_et_les_concepts_essentiels_presents(plan):
    for rq in plan.rq_plans:
        essentials = [c for c in rq.concepts if c.role == E]
        for q in (q for q in rq.queries if q.query_type != "focused"):  # `focused` : un angle de la RQ seulement
            terms = {t.lower() for t in parse_boolean(q.boolean_query)}
            for c in essentials:
                forms = {t.lower() for t in c.terms + c.specialized_terms + c.french_terms}
                if c.label in q.relaxed_concepts:
                    assert q.query_type not in ("core", "technical") and c.facet in (F.OUTCOME, F.BASELINE)
                else:
                    assert forms & terms, f"{q.query_id} perd {c.label}"
                    assert any(f in q.keyword_query.lower() for f in forms), f"{q.query_id}: forme sans opérateurs"


def test_concepts_relaches_declares_seulement_hors_core_et_technical(plan):
    for q in plan.all_queries():
        if q.query_type in ("core", "technical"):
            assert q.relaxed_concepts == []
    assert plan.get("RQ1-broad").relaxed_concepts == ["prediction accuracy"]
    assert set(plan.get("RQ2-broad").relaxed_concepts) == {"economic and operational impact", "traditional approaches"}


def test_roles_essentiel_complementaire_contextuel_conserves(plan):
    meth = plan.get("RQ1-methodological")
    assert meth.complementary_concepts == ["machine learning methods"] and "industrial setting" not in meth.essential_concepts
    app = plan.get("RQ1-application")
    assert app.contextual_concepts == ["industrial setting"]
    assert plan.get("RQ1-core").complementary_concepts == [] and plan.get("RQ1-core").contextual_concepts == []


def test_requetes_complementaires_non_redondantes(plan):
    for rq in plan.rq_plans:
        issues = validate_rq(rq)
        assert not [i for i in issues if i.severity == "error"]
        assert not [i for i in issues if i.code == "REDUNDANT"]
        assert len({q.boolean_query for q in rq.queries}) == len(rq.queries)


def test_requete_francaise_seulement_si_tous_les_concepts_essentiels_ont_un_equivalent(plan):
    fr = [q for q in plan.all_queries() if q.language == "fr"]
    assert [q.query_id for q in fr] == ["RQ1-core-fr"]
    assert '"maintenance prédictive"' in fr[0].boolean_query


def test_donnees_rq3_synthetiques_et_defaillance_sont_toutes_deux_couvertes(plan):
    core = plan.get("RQ3-core").boolean_query.lower()
    assert "synthetic data" in core and "failure data" in core and "robustness" in core
    assert "gan" in plan.get("RQ3-technical").boolean_query.lower().split("(")[1]


# --- requêtes historiques (compatibilité d'exécution) -----------------------


def test_moteurs_identiques_au_contrat_handoff():
    assert set(ENGINES) == EXPECTED_TOOLS


def test_champ_queries_historique_derive_du_plan_sans_perdre_de_concept_essentiel(plan):
    legacy = to_legacy_queries(plan)
    assert set(legacy) == EXPECTED_TOOLS and all(v.strip() for v in legacy.values())
    parse_boolean(legacy["openalex"])
    assert legacy["crossref"] == legacy["semantic_scholar"] == "generative AI predictive maintenance"
    assert plan.legacy_mapping.shared_essential_concepts == ["generative AI", "predictive maintenance"]
    for label in plan.legacy_mapping.shared_essential_concepts:
        concept = next(c for c in plan.rq_plans[0].concepts if c.label == label)
        assert concept.terms[0].lower() in legacy["crossref"].lower()


def test_requetes_historiques_en_anglais_meme_pour_un_sujet_francais():
    data = _fixture()
    q = _questions(data)
    plan = build_query_plan(MockModel(data), "Impact de l'IA générative sur la maintenance prédictive industrielle", q)
    legacy = to_legacy_queries(plan)
    assert "Impact" not in legacy["crossref"] and "maintenance prédictive" not in legacy["openalex"]


# --- compatibilité du schéma SearchPlanArtifact ----------------------------

LEGACY_PAYLOAD = {
    "schema_version": "1.0", "origin": "slr_pipeline", "produced_by": "TD02",
    "topic": "Impact de l'IA générative sur la maintenance prédictive industrielle",
    "questions": [{"identifier": "RQ1", "question": "Does generative AI improve failure prediction?"}],
    "queries": {"crossref": "a", "openalex": "(\"maintenance planning\") AND (\"generative AI\")", "semantic_scholar": "a"},
}


def test_ancien_artefact_sans_query_plan_reste_lisible():
    artifact = SearchPlanArtifact.model_validate(LEGACY_PAYLOAD)
    assert artifact.query_plan is None and set(artifact.queries) == EXPECTED_TOOLS


def test_search_plan_stage_sans_plan_est_inchange_et_avec_plan_derive_les_requetes(plan):
    questions = [NS(identifier="RQ1", question="Does generative AI improve failure prediction?")]
    old = search_plan_stage(TOPIC, questions, {"task": ["predictive maintenance"], "technology": ["generative AI"]})
    assert old.query_plan is None and set(old.queries) == EXPECTED_TOOLS
    new = search_plan_stage(TOPIC, questions, None, query_plan=plan)
    assert new.queries == to_legacy_queries(plan) and new.query_plan is plan


def test_aller_retour_json_du_plan_dans_l_artefact(plan):
    questions = [NS(identifier="RQ1", question="Does generative AI improve failure prediction?")]
    artifact = search_plan_stage(TOPIC, questions, None, query_plan=plan)
    reloaded = SearchPlanArtifact.model_validate_json(artifact.model_dump_json())
    assert reloaded.query_plan.get("RQ3-core").boolean_query == plan.get("RQ3-core").boolean_query
    assert set(json.loads(artifact.model_dump_json())) >= {"queries", "questions", "topic", "query_plan"}


# --- doublons, généricité, autres domaines ---------------------------------


def _pq(query_id, boolean, *, rq="RQ1", qtype="core", essentials=("alpha", "beta")):
    return PlannedQuery(query_id=query_id, rq_id=rq, query_type=qtype, boolean_query=boolean, keyword_query="alpha beta",
                        essential_concepts=list(essentials), rationale="r", expected_coverage="c")


def _rqplan(queries):
    concepts = [_concept("alpha", E, F.TECHNOLOGY, ["alpha"]), _concept("beta", E, F.TASK, ["beta"])]
    return RQQueryPlan(rq_id="RQ1", question="Q", concepts=concepts, queries=queries)


def test_validation_detecte_et_revision_retire_les_requetes_redondantes():
    rq = _rqplan([_pq("RQ1-core", "(alpha) AND (beta)"), _pq("RQ1-broad", "(alpha) AND (beta)", qtype="broad")])
    assert any(i.code == "REDUNDANT" and i.query_id == "RQ1-broad" for i in validate_rq(rq))
    assert REDUNDANCY_JACCARD <= 1
    from slrresearch.protocol.query_planning.models import QueryPlan
    revised = revise_plan(QueryPlan(topic="t", rq_plans=[rq]))
    assert [q.query_id for q in revised.rq_plans[0].queries] == ["RQ1-core"] and revised.revisions


def test_validation_signale_termes_generiques_not_et_syntaxe():
    rq = _rqplan([_pq("RQ1-core", "(alpha OR impact) AND (beta)")])
    assert any(i.code == "GENERIC_TERM" for i in validate_rq(rq))
    assert any(i.code == "NOT_UNJUSTIFIED" for i in validate_rq(_rqplan([_pq("RQ1-core", "(alpha) AND (beta) NOT (gamma)")])))
    assert any(i.code == "SYNTAX" for i in validate_rq(_rqplan([_pq("RQ1-core", "(alpha AND (beta)")])))


def test_validation_detecte_concept_essentiel_manquant_et_rq_sans_requete():
    assert any(i.code == "ESSENTIAL_MISSING" for i in validate_rq(_rqplan([_pq("RQ1-core", "(alpha) AND (gamma)")])))
    assert [i.code for i in validate_rq(_rqplan([]))] == ["RQ_NO_QUERIES"]


def test_requete_core_invalide_arrete_la_revision():
    from slrresearch.protocol.query_planning.models import QueryPlan
    with pytest.raises(QueryPlanningError):
        revise_plan(QueryPlan(topic="t", rq_plans=[_rqplan([_pq("RQ1-core", "(alpha AND beta")])]))


def test_autre_domaine_sans_concept_partage_utilise_le_repli_documente():
    maps = [
        RQConceptMap(rq_id="RQ1", question="Q1", concepts=[
            _concept("deep learning", E, F.TECHNOLOGY, ["deep learning", "DL"]),
            _concept("medical image segmentation", E, F.TASK, ["medical image segmentation", "organ segmentation"]),
            _concept("convolutional networks", C, F.METHOD, ["convolutional neural networks", "CNN"])]),
        RQConceptMap(rq_id="RQ2", question="Q2", concepts=[
            _concept("annotation cost", E, F.TASK, ["annotation cost", "labeling effort"]),
            _concept("semi-supervised learning", E, F.METHOD, ["semi-supervised learning"])]),
    ]
    plan = build_query_plan_from_maps("Deep learning for medical imaging", maps)
    assert plan.legacy_mapping.strategy == "fallback_first_rq_core"
    assert any(i.code == "NO_SHARED_CONCEPT" for i in plan.issues)
    assert to_legacy_queries(plan)["crossref"] == "deep learning medical image segmentation"
    assert {q.query_type for q in plan.rq_plans[1].queries} == {"core", "focused"}
    assert any(i.code == "NO_BROAD_OR_FOCUSED_VARIANT" for i in plan.issues)


def test_rq_a_un_seul_concept_est_signalee_trop_large():
    maps = [RQConceptMap(rq_id="RQ1", question="Q1", concepts=[_concept("quantum annealing", E, F.TECHNOLOGY, ["quantum annealing"])])]
    plan = build_query_plan_from_maps("Quantum annealing", maps)
    assert any(i.code == "TOO_BROAD" for i in plan.issues)


def test_terme_long_legitime_n_est_pas_tronque_dans_la_requete():
    term = "remaining useful life estimation of rotating machinery"
    maps = [RQConceptMap(rq_id="RQ1", question="Q1", concepts=[
        _concept("rul", E, F.TASK, [term, "RUL estimation"]), _concept("transformers", E, F.TECHNOLOGY, ["transformer models"])])]
    plan = build_query_plan_from_maps("RUL", maps)
    assert f'"{term}"' in plan.get("RQ1-core").boolean_query
    assert f'"{term}"' in to_legacy_queries(plan)["openalex"]
    assert to_legacy_queries(plan)["crossref"].startswith(term)  # terme canonique complet, jamais raccourci
