"""Rétroaction vers la recherche : sélection trop maigre ou RQ sans preuve → recherche complémentaire ciblée."""

import json
from pathlib import Path

from slrresearch.pipeline.slr_components import build_offline_components, quote_extractor
from slrresearch.pipeline.slr_pipeline import SLRConfig, run_slr
from slrresearch.pipeline.stages.feedback import novel_papers, widening_queries
from slrresearch.protocol.query_planning import build_query_plan
from slrresearch.protocol.query_planning.runner import (
    DEFAULT_TOPIC,
    SavedResponseModel,
    load_decomposition,
    questions_from_texts,
)
from slrresearch.screening.artifacts import PaperRecord
from slrresearch.search.tools import SearchTool, ToolRegistry

ROOT = Path(__file__).parents[2]
LIVE = ROOT / "tests" / "protocol" / "fixtures" / "pdm_live_gpt_oss_20b.json"
TOPIC = "Utilisation des LLM pour assister le screening des SLR"
ABSTRACT = ("This study evaluates large language models for title and abstract screening in systematic review "
            "workflows, reporting recall, precision and the workload saved for human reviewers across datasets. ")


def paper(pid, title):
    return {"id": pid, "title": title, "abstract": ABSTRACT + f"Study {pid}.", "doi": f"10.1/{pid}", "url": "",
            "open_access": False, "year": 2024}


PAGES = {pid: [f"Recall was 0.9{i} for few-shot prompting and human oversight remains important for validation in "
               f"systematic review screening study {pid}. Precision reached 0.8{i} with GPT-4 screening."]
         for i, pid in enumerate(["B1", "B2", "B3", "N1", "N2"], 1)}


def components(base, extra, extra_phase):
    """Composants offline + plan de requêtes rejoué ; la base renvoie `extra` une fois l'étape `extra_phase` lancée."""
    c = build_offline_components(ROOT / "data" / "course_artifacts")
    c.query_model, c.derive_concepts, c.concepts = SavedResponseModel(load_decomposition(LIVE)), True, None
    c.screening_model, c.feedback_rounds = None, 2
    state = {"phase": None, "queries": []}

    def openalex(query, limit):
        state["queries"].append((state["phase"], query))
        return list(extra if state["phase"] == extra_phase else base)[:limit]

    empty = lambda query, limit: []
    c.registry = ToolRegistry([SearchTool("openalex", openalex), SearchTool("crossref", empty),
                               SearchTool("semantic_scholar", empty)])
    c.fetcher = lambda p: PAGES.get(p.id)

    def on_event(kind, **data):
        if kind == "agent_start":
            state["phase"] = data["agent"]

    return c, state, on_event


def run(tmp_path, c, on_event):
    return run_slr(SLRConfig(topic=TOPIC, workdir=tmp_path / "run", on_event=on_event), c)


def test_selection_trop_maigre_declenche_une_recherche_elargie(tmp_path):
    c, state, on_event = components([paper("B1", "LLM screening for systematic review")],
                                    [paper("N1", "GPT screening in systematic review automation"),
                                     paper("B1", "LLM screening for systematic review")],  # déjà connu : ignoré
                                    "screening")
    result = run(tmp_path, c, on_event)
    rounds = [r for r in json.loads((tmp_path / "run" / "artifacts" / "checkpoint.json").read_text(encoding="utf-8"))
              ["stages"]["screening"]["data"]["feedback"]]
    assert rounds[0]["trigger"] == "screening" and rounds[0]["new_papers"] == 1 and rounds[0]["new_included"] == ["N1"]
    assert "N1" in result.included_ids and result.flow["feedback_rounds"] >= 1
    widening = [q for phase, q in state["queries"] if phase == "screening"]
    assert widening and all(q not in [q2 for p, q2 in state["queries"] if p == "search"] for q in widening)
    assert "Recherches complémentaires déclenchées par la rétroaction" in result.report
    assert result.flow["identified"] > 1  # PRISMA compte aussi les résultats complémentaires


def test_rq_sans_preuve_relance_une_recherche_ciblee_puis_le_rag_sur_les_seuls_nouveaux_articles(tmp_path):
    base = [paper(p, f"LLM screening for systematic review {p}") for p in ("B1", "B2", "B3")]
    c, state, on_event = components(base, [paper("N2", "GPT-4 screening for systematic review N2")], "evidence")
    original_questions = {}
    asked = []

    def extractor(question, context):
        asked.append(context)
        third = original_questions.setdefault("rq3", None)
        if "N2" not in context and question == third:
            return []  # 1er passage : aucune phrase pour la dernière RQ
        return quote_extractor(question, context)

    c.extractor = extractor
    seen = {}

    def provider(rq_id, question):
        seen[rq_id] = question
        if rq_id == "RQ3":
            original_questions["rq3"] = question
        from slrresearch.pipeline.slr_pipeline import default_facet_provider
        return default_facet_provider(rq_id, question)

    c.facet_provider = provider
    result = run(tmp_path, c, on_event)
    assert result.status == "completed"
    evidence_round = next(r for r in result_feedback(tmp_path) if r["trigger"] == "evidence")
    assert evidence_round["rq_ids"] == ["RQ3"] and evidence_round["new_included"] == ["N2"]
    assert evidence_round["evidence"] >= 1 and any(e.rq_id == "RQ3" and e.paper_id == "N2" for e in result.evidence)
    assert list(seen) == ["RQ1", "RQ2", "RQ3"]  # facettes réutilisées au 2e passage : pas de nouvel appel
    ids = [e.id for e in result.evidence]
    assert len(ids) == len(set(ids))  # numérotation continue, sans doublon
    checkpoint = json.loads((tmp_path / "run" / "artifacts" / "checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["completed"] == ["framing", "search", "screening", "documents"]


def result_feedback(tmp_path):
    return json.loads((tmp_path / "run" / "artifacts" / "checkpoint.json").read_text(encoding="utf-8"))["stages"]["documents"]["data"]["feedback"]


def test_sans_plan_de_requetes_aucune_retroaction(tmp_path):
    c = build_offline_components(ROOT / "data" / "course_artifacts")
    c.feedback_rounds = 2  # offline : pas de plan de requêtes, donc rien à élargir
    result = run_slr(SLRConfig(topic=TOPIC, workdir=tmp_path / "run"), c)
    assert result.flow["included"] == 2 and "feedback_rounds" not in result.flow


def test_requetes_d_elargissement_et_articles_nouveaux():
    questions = questions_from_texts([rq["question"] for rq in json.loads(LIVE.read_text(encoding="utf-8"))["rqs"]])
    plan = build_query_plan(SavedResponseModel(load_decomposition(LIVE)), DEFAULT_TOPIC, questions)
    first = widening_queries(plan, set())
    assert first and {q.query_type for q in first} <= {"broad", "core"}
    again = widening_queries(plan, {q.boolean_query for q in first}, ["RQ1"])
    assert all(q.rq_id == "RQ1" and q.boolean_query not in {x.boolean_query for x in first} for q in again)
    rec = lambda **kw: PaperRecord(source="openalex", **kw)
    known = [rec(**paper("A", "Same Title"))]
    fresh = novel_papers(known, [rec(**{**paper("Z", "Same title"), "doi": ""}), rec(**paper("Y", "Other"))])
    assert [p.id for p in fresh] == ["Y"]


def test_reprise_apres_retroaction_ne_relance_pas_la_recherche(tmp_path):
    test_rq_sans_preuve_relance_une_recherche_ciblee_puis_le_rag_sur_les_seuls_nouveaux_articles(tmp_path)
    c, state, on_event = components([], [], "never")
    c.extractor = quote_extractor
    resumed = run_slr(SLRConfig(topic=TOPIC, workdir=tmp_path / "resumed", on_event=on_event,
                                resume_from="evidence", resume_dir=tmp_path / "run"), c)
    assert resumed.status == "completed" and state["queries"] == []  # tour « preuves » déjà fait : pas rejoué
    assert "N2" in resumed.included_ids
