"""Reprise d'un run à une étape : l'amont est rechargé (même corpus), seule la suite est recalculée."""

import json
from pathlib import Path

import pytest

from slrresearch.pipeline.checkpoint import CHECKPOINT_FILE, ResumeError, resume_problem
from slrresearch.pipeline.slr_components import build_offline_components
from slrresearch.pipeline.slr_pipeline import SLRConfig, ScriptedArbiter, pending_arbiter, run_slr
from slrresearch.search.tools import SearchTool, ToolRegistry

ROOT = Path(__file__).parents[2]
TOPIC = "Utilisation des LLM pour assister le screening des SLR"
PENDING = "W4410813691"  # cas laissé à l'arbitrage humain dans le jeu du cours


def components(**overrides):
    c = build_offline_components(ROOT / "data" / "course_artifacts")
    for key, value in overrides.items():
        setattr(c, key, value)
    return c


def no_search():
    def refuse(query, limit):
        raise AssertionError("la recherche ne doit pas être relancée")
    return ToolRegistry([SearchTool(name, refuse) for name in ("openalex", "crossref", "semantic_scholar")])


def run(workdir, comps=None, **config):
    return run_slr(SLRConfig(topic=TOPIC, workdir=workdir, **config), comps or components())


def body(report: str) -> str:
    return report.split("## 1.", 1)[1]


def test_reprise_au_screening_ne_relance_ni_la_recherche_ni_les_telechargements(tmp_path):
    full = run(tmp_path / "full")
    fetched = []
    comps = components(registry=no_search(), fetcher=lambda paper: fetched.append(paper.id))
    resumed = run(tmp_path / "resumed", comps, resume_from="screening", resume_dir=tmp_path / "full")
    assert fetched == []  # les 2 textes intégraux viennent du run source
    assert body(resumed.report) == body(full.report) and resumed.flow == full.flow
    assert "Analyse reprise à l'étape « sélection » du run `full`" in resumed.report
    assert [s["stage"] for s in resumed.stages] == [s["stage"] for s in full.stages]
    artifacts = tmp_path / "resumed" / "artifacts"
    assert (artifacts / "search_results.json").read_bytes() == (tmp_path / "full" / "artifacts" / "search_results.json").read_bytes()
    assert not list(artifacts.glob("source_*"))  # copies de travail retirées après l'étape documents
    run_json = json.loads((artifacts / "slr_run.json").read_text(encoding="utf-8"))
    assert run_json["provenance"]["resumed"] == {"stage": "screening", "source": "full"}


def test_decision_humaine_appliquee_par_reprise_sur_le_meme_corpus(tmp_path):
    first = run(tmp_path / "first", components(arbiter=pending_arbiter))
    assert first.flow["pending_human"] == 1 and PENDING not in first.included_ids
    fetched = []
    original = components().fetcher

    def fetch(paper):
        fetched.append(paper.id)
        return original(paper)

    comps = components(registry=no_search(), fetcher=fetch, arbiter=ScriptedArbiter({PENDING: ("include", "relecture")}))
    second = run(tmp_path / "second", comps, resume_from="screening", resume_dir=tmp_path / "first")
    assert PENDING in second.included_ids and second.flow["pending_human"] == 0
    assert fetched == [PENDING]  # seul l'article nouvellement inclus est téléchargé
    assert second.stages[-1]["stage"] == "TD08 qualité"


def test_reprise_aux_preuves_et_reprise_sur_place(tmp_path):
    workdir = tmp_path / "run"
    full = run(workdir)
    stale = workdir / "artifacts" / "quality_check.json"
    stale.write_text("{}", encoding="utf-8")
    comps = components(registry=no_search(), fetcher=lambda paper: pytest.fail("pas de téléchargement"))
    resumed = run(workdir, comps, resume_from="evidence")  # resume_dir par défaut : le run lui-même
    assert body(resumed.report) == body(full.report)
    assert json.loads(stale.read_text(encoding="utf-8"))["status"] == "FINISH"  # recalculé, pas l'ancien


def test_point_de_reprise_ecrit_apres_chaque_etape(tmp_path):
    run(tmp_path / "run")
    checkpoint = json.loads((tmp_path / "run" / "artifacts" / CHECKPOINT_FILE).read_text(encoding="utf-8"))
    assert checkpoint["completed"] == ["framing", "search", "screening", "documents"]
    assert checkpoint["stages"]["framing"]["data"]["questions"][0]["identifier"] == "RQ1"
    assert checkpoint["stages"]["screening"]["flow"]["included"] == 2


def test_reprises_refusees_avec_une_raison(tmp_path):
    assert "aucun point de reprise" in resume_problem(tmp_path, "screening", TOPIC, "offline")
    run(tmp_path / "run", components(fetcher=lambda paper: None))  # arrêt à l'étape documents
    source = tmp_path / "run"
    assert resume_problem(source, "screening", TOPIC, "offline") is None
    assert "sujet diffère" in resume_problem(source, "screening", "Autre sujet", "offline")
    assert "mode différent" in resume_problem(source, "screening", TOPIC, "live")
    assert "inconnue" in resume_problem(source, "synthesis", TOPIC, "offline")
    (source / "artifacts" / "search_results.json").unlink()
    assert "artefacts manquants" in resume_problem(source, "screening", TOPIC, "offline")
    with pytest.raises(ResumeError):
        run(tmp_path / "other", resume_from="screening", resume_dir=source)


def test_run_arrete_au_cadrage_n_a_pas_de_point_de_reprise_pour_la_recherche(tmp_path):
    from types import SimpleNamespace

    class Bad:
        def invoke(self, prompt):
            return SimpleNamespace(content="faux")

    run(tmp_path / "run", components(model=Bad()))
    assert "aucun point de reprise" in resume_problem(tmp_path / "run", "search", TOPIC, "offline")


def test_journal_unique_dans_slr_run_et_events(tmp_path):
    events = []
    result = run(tmp_path / "run", on_event=lambda kind, **data: events.append((kind, data)))
    logged = [data for kind, data in events if kind == "stage_log"]
    assert logged == result.stages
    assert events[-1][0] == "run_done" and events[-1][1]["flow"] == result.flow
