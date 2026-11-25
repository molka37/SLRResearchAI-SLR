import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from slrresearch.screening.artifacts import SearchArtifact, load_search_artifact
from slrresearch.search.contracts import PaperRecord
from slrresearch.protocol.handoff import EXPECTED_TOOLS, load_search_plan
from slrresearch.screening.llm_screening_agent import LLMScreeningDecision
from slrresearch.rag.rag_artifacts import ScreeningArtifact, SourceDocument
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.protocol.search_plan import ResearchQuestion, build_queries
from slrresearch.pipeline.slr_components import HashingEmbeddings, build_offline_components, quote_extractor
from slrresearch.pipeline.slr_pipeline import (
    HumanReviewRequired,
    ScriptedArbiter,
    SLRConfig,
    build_boolean_query,
    documents_stage,
    evidence_stage,
    limitation_replanner,
    make_rule_based_planner,
    questions_stage,
    run_slr,
    screening_stage,
    search_plan_stage,
    search_stage,
    sequential_policy,
    state_to_artifact,
    synthesis_stage,
)
from slrresearch.search.tools import SearchTool, ToolRegistry

ROOT = Path(__file__).parents[2]
GOOD = (
    "RQ1. Comment les LLM améliorent-ils le rappel du screening ?\n"
    "RQ2. Quel contrôle humain doit-il être conservé ?\n"
    "RQ3. Quelles métriques évaluent-elles cette amélioration ?"
)
QUESTIONS = [
    ResearchQuestion(identifier=f"RQ{i}", question=q.split(". ", 1)[1]) for i, q in enumerate(GOOD.splitlines(), 1)
]


def raw(pid, title, abstract="", **kw):
    return {"id": pid, "title": title, "abstract": abstract, "doi": kw.get("doi", ""), "url": kw.get("url", ""), "open_access": kw.get("oa", False)}


def registry(openalex=(), crossref=(), semantic=None):
    def failing(query, limit):
        raise semantic

    return ToolRegistry(
        [
            SearchTool("openalex", lambda q, n: list(openalex)[:n]),
            SearchTool("crossref", lambda q, n: list(crossref)[:n]),
            SearchTool("semantic_scholar", failing if semantic else (lambda q, n: [])),
        ]
    )


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content=self.outputs.pop(0))


# --- TD02 -> TD03 ---------------------------------------------------------


def test_questions_stage_repare_une_fois_puis_accepte():
    model = ScriptedModel(["Voici les questions :\n" + GOOD, GOOD])
    outcome = questions_stage(model, "LLM et SLR")
    assert outcome.status == "repaired" and model.calls == 2


def test_questions_stage_escalade_vers_humain_apres_second_echec():
    with pytest.raises(HumanReviewRequired):
        questions_stage(ScriptedModel(["n'importe quoi", "toujours faux"]), "LLM et SLR")


def test_plan_de_recherche_respecte_le_contrat_du_td03(tmp_path):
    plan = search_plan_stage("LLM et SLR", QUESTIONS)
    assert set(plan.queries) == EXPECTED_TOOLS
    legacy = build_queries([q for q in QUESTIONS])
    assert plan.queries["openalex"] == legacy["scholar"]  # le TD02 n'est pas contourné
    (tmp_path / "search_plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    assert load_search_plan(tmp_path / "search_plan.json").topic == "LLM et SLR"


def test_concepts_specifiques_au_sujet():
    concepts = {"task": ["code review"], "technology": ["LLM", "transformer"]}
    plan = search_plan_stage("Autre sujet", QUESTIONS, concepts)
    assert plan.queries["openalex"] == '("code review") AND ("LLM" OR "transformer")'
    assert plan.queries["crossref"] == plan.queries["semantic_scholar"] == "Autre sujet"
    with pytest.raises(ValueError):
        build_boolean_query({"task": [], "technology": ["LLM"]})


# --- TD03 -> TD04 : SearchState -> SearchArtifact -------------------------


def run_search(reg):
    plan = search_plan_stage("Sujet de test", QUESTIONS)
    return plan, search_stage(plan, reg, sequential_policy(plan.queries))


def test_state_to_artifact_conserve_provenance_requetes_sources_et_compte():
    dup = raw("W1", "Titre A", "résumé", doi="10.1/a", url="https://x/a.pdf", oa=True)
    reg = registry(openalex=[dup, raw("W2", "Titre B")], crossref=[dup])
    plan, state = run_search(reg)
    artifact = state_to_artifact(state, "Sujet de test")
    assert artifact.origin == "TD03" and artifact.pedagogical_fixture is False
    assert artifact.search.queries == plan.queries
    assert artifact.search.sources_attempted == ["openalex", "crossref", "semantic_scholar"]
    assert artifact.search.raw_results == 3 and artifact.search.unique_results == len(artifact.papers) == 2
    first = artifact.papers[0]
    assert (first.title, first.abstract, first.doi, first.url) == ("Titre A", "résumé", "10.1/a", "https://x/a.pdf")


def test_state_to_artifact_trace_le_429_et_se_recharge_avec_le_contrat_du_prof(tmp_path):
    limited = httpx.HTTPStatusError("429", request=httpx.Request("GET", "http://x"), response=httpx.Response(429))
    _, state = run_search(registry(openalex=[raw("W1", "Titre A")], semantic=limited))
    artifact = state_to_artifact(state, "Sujet de test")
    assert "rate_limited" in artifact.note and "semantic_scholar" in artifact.note
    path = tmp_path / "search_results.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    assert isinstance(load_search_artifact(path), SearchArtifact)


def test_state_to_artifact_refuse_etat_non_termine_ou_vide():
    _, state = run_search(registry())
    with pytest.raises(ValueError, match="Aucun article"):
        state_to_artifact(state, "Sujet")
    unfinished = state.model_copy(update={"finished": False})
    with pytest.raises(ValueError, match="terminé"):
        state_to_artifact(unfinished, "Sujet")


# --- TD04 -----------------------------------------------------------------


def paper(pid, title, abstract="", **kw):
    return PaperRecord(source="openalex", **raw(pid, title, abstract, **kw))


class FakeScreeningLLM:
    """Renvoie une décision donnée, avec une preuve réellement extraite du titre."""

    def __init__(self, verdicts, fail_for=()):
        self.verdicts, self.fail_for = verdicts, set(fail_for)

    def with_structured_output(self, schema):
        owner = self

        class Structured:
            def invoke(self, messages):
                text = messages[1].content
                pid = next(line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("Identifiant"))
                if pid in owner.fail_for:
                    raise RuntimeError("LLM indisponible")
                title = next(line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("Titre"))
                return LLMScreeningDecision(
                    paper_id="x", decision=owner.verdicts[pid], confidence=0.9, reasons=["test"],
                    evidence=title, needs_human_review=False,
                )

        return Structured()


INCLUDE, EXCLUDE = {"screening"}, {"medicine"}


def test_screening_accord_automatique_desaccord_et_resume_absent_vont_a_lhumain():
    papers = [
        paper("P1", "LLM screening of studies", "Abstract about screening."),
        paper("P2", "Screening in medicine", "Abstract about screening in medicine."),
        paper("P3", "Titre sans résumé", ""),
    ]
    llm = FakeScreeningLLM({"P1": "include", "P2": "include", "P3": "include"})
    outcome = screening_stage(papers, "sujet", INCLUDE, EXCLUDE, llm_model=llm)
    assert [r.paper_id for r in outcome.records] == ["P1"] and outcome.records[0].decided_by == "automatic"
    assert {p["paper_id"] for p in outcome.pending} == {"P2", "P3"}  # jamais décidés en silence
    assert outcome.stats["ab_disagreement"] >= 1
    resolved = screening_stage(
        papers, "sujet", INCLUDE, EXCLUDE, llm_model=llm,
        arbiter=ScriptedArbiter({"P2": ("exclude", "domaine médical"), "P3": ("exclude", "pas de résumé")}),
    )
    assert not resolved.pending and {r.paper_id: r.decided_by for r in resolved.records}["P2"] == "human"


def test_screening_erreur_llm_devient_un_cas_humain():
    papers = [paper("P1", "LLM screening of studies", "Abstract about screening.")]
    outcome = screening_stage(papers, "sujet", INCLUDE, EXCLUDE, llm_model=FakeScreeningLLM({}, fail_for={"P1"}))
    assert outcome.stats["llm_errors"] == 1 and len(outcome.pending) == 1


def test_screening_sans_llm_applique_seulement_les_regles_et_lhumain():
    outcome = screening_stage([paper("P1", "LLM screening", "About screening.")], "sujet", INCLUDE, EXCLUDE)
    assert outcome.stats["llm_used"] is False and outcome.records[0].final_decision == "include"


# --- documents ------------------------------------------------------------


def test_documents_statuts_honnetes():
    ok = paper("P1", "A", "x", url="https://x/a.pdf", oa=True)
    closed = paper("P2", "B", "x", url="https://doi.org/b", oa=False)
    broken = paper("P3", "C", "x", url="https://x/c.pdf", oa=True)

    def fetch(p):
        if p.id == "P3":
            raise httpx.ConnectError("réseau")
        return ["page 1"] if p.id == "P1" else None

    manifest, pages = documents_stage([ok, closed, broken], fetch)
    assert {d.paper_id: d.status for d in manifest.documents} == {"P1": "downloaded", "P2": "manual_required", "P3": "unavailable"}
    assert list(pages) == ["doc_P1"]


# --- TD05/06 : preuves ----------------------------------------------------

DOC = SourceDocument(
    paper_id="D1", title="Étude D1",
    pages=["Recall was 0.9 for few-shot prompting and human oversight remains important for validation."],
)


def test_evidence_stage_ne_garde_que_des_citations_verifiees():
    items = evidence_stage([DOC], QUESTIONS[:1], embeddings=HashingEmbeddings(), extractor=quote_extractor)
    assert len(items.items) == 1 and items.items[0].text in DOC.pages[0] and items.items[0].paper_id == "D1"

    def inventing(question, context):
        return ProposedEvidence(answer="x", supporting_quote="phrase inventée absente", paper_id="D1", chunk_id="D1_p1_c1", page=1)

    rejected = evidence_stage([DOC], QUESTIONS[:1], embeddings=HashingEmbeddings(), extractor=inventing)
    assert not rejected.items and rejected.rejected[0]["status"] in {"rejected", "human_review"}


# --- TD07 : synthèse ------------------------------------------------------


def test_synthese_replanifie_quand_une_facette_manque_sans_inventer_de_preuve():
    outcome = evidence_stage([DOC], QUESTIONS, embeddings=HashingEmbeddings(), extractor=quote_extractor)
    facets = {rq: [f for f in fs] for rq, fs in outcome.facets_by_rq.items()}
    # on exige une facette que le document ne couvre pas
    from slrresearch.rag.agentic_rag_models import EvidenceFacet

    facets["RQ1"] = [*facets["RQ1"], EvidenceFacet(id="rq1_prospective", label="x", keywords=["prospective"], query_hint="prospective")]
    result = synthesis_stage(outcome.items, make_rule_based_planner(facets), limitation_replanner, "objectif")
    assert result.classic.status == "abstained"  # plan fixe : échec
    assert result.adaptive.status == "completed" and result.adaptive.revisions >= 1
    assert {c for s in result.adaptive.sections for c in s.citations} <= {"D1"}


# --- orchestration complète ----------------------------------------------


def offline_run(tmp_path, **overrides):
    workdir = tmp_path / "run"
    components = build_offline_components(ROOT / "data" / "course_artifacts")
    for key, value in overrides.items():
        setattr(components, key, value)
    return workdir, run_slr(SLRConfig(topic="Utilisation des LLM pour assister le screening des SLR", workdir=workdir), components)


def test_chaine_complete_offline_produit_rapport_et_artefacts_valides(tmp_path):
    workdir, result = offline_run(tmp_path)
    assert result.status == "completed" and result.halted_at is None
    flow = result.flow
    assert flow["identified"] >= flow["after_dedup"] >= flow["screened"] >= flow["included"] >= flow["fulltext_retrieved"] >= 1
    assert flow["excluded"] + flow["pending_human"] + flow["included"] == flow["screened"]
    assert {e.rq_id for e in result.evidence} == {"RQ1", "RQ2", "RQ3"}
    artifacts = workdir / "artifacts"
    for name in ["search_plan", "search_results", "screening_decisions", "human_review_queue", "document_manifest", "extracted_pages", "slr_evidence", "slr_run"]:
        assert (artifacts / f"{name}.json").exists()
    assert load_search_artifact(artifacts / "search_results.json").origin == "TD03"
    assert ScreeningArtifact.model_validate_json((artifacts / "screening_decisions.json").read_text(encoding="utf-8")).origin == "TD04"
    report = result.report
    assert "Jeu de données de test" in report and "à relire et valider" in report
    for rq in ("RQ1", "RQ2", "RQ3"):
        assert rq in report
    assert "Recall was 0.82" in report  # la preuve provient bien du texte intégral


def test_chaine_ne_modifie_pas_les_artefacts_du_cours(tmp_path):
    before = {p.name: p.read_bytes() for p in (ROOT / "data" / "course_artifacts").glob("*.json")}
    offline_run(tmp_path)
    assert before == {p.name: p.read_bytes() for p in (ROOT / "data" / "course_artifacts").glob("*.json")}


def test_arbitrage_humain_absent_ne_fait_pas_entrer_larticle_dans_la_synthese(tmp_path):
    from slrresearch.pipeline.slr_pipeline import pending_arbiter

    _, result = offline_run(tmp_path, arbiter=pending_arbiter)
    assert result.flow["pending_human"] == 1 and result.flow["included"] == 2
    assert "W4410813691" in json.loads((tmp_path / "run" / "artifacts" / "human_review_queue.json").read_text())[0]["paper_id"]


def test_chaine_sarrete_proprement_si_aucun_texte_integral(tmp_path):
    _, result = offline_run(tmp_path, fetcher=lambda paper: None)
    assert result.status == "halted" and result.halted_at == "Documents"
    assert "interrompu" in result.report and result.evidence == []


def test_chaine_sarrete_si_questions_invalides(tmp_path):
    bad = ScriptedModel(["faux", "toujours faux"])
    _, result = offline_run(tmp_path, model=bad)
    assert result.halted_at == "TD01-02 questions"
    assert bad.calls == 2  # génération + un seul repair, jamais plus : la borne du TD02 est conservée


def test_screening_parallele_meme_resultat_que_sequentiel():
    papers = [paper(f"P{i}", "LLM screening", "About screening.") for i in range(12)]
    sequential = screening_stage(papers, "sujet", INCLUDE, EXCLUDE, llm_model=FakeScreeningLLM({}), max_workers=1)
    parallel = screening_stage(papers, "sujet", INCLUDE, EXCLUDE, llm_model=FakeScreeningLLM({}), max_workers=6)
    assert parallel.stats == sequential.stats
    assert [r.paper_id for r in parallel.records] == [r.paper_id for r in sequential.records]
    assert [r.final_decision for r in parallel.records] == [r.final_decision for r in sequential.records]
