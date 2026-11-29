import json
import time

import pytest

from slrresearch.ui import run_service as rs
from slrresearch.ui import views as vw


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("SLR_RUNS_DIR", str(tmp_path))
    return tmp_path


def test_run_offline_complet_et_chargement(runs):
    workdir = rs.execute_run(mode="offline", topic="ignoré", workdir=rs.new_run_dir("offline"))
    run = rs.load_run(workdir)
    assert run.status == "completed" and run.mode == "offline" and run.topic == rs.OFFLINE_TOPIC
    assert run.flow["included"] == 2 and run.flow["quality_verdict"] == "ACCEPT"
    assert len(run.details) == 3 and run.meta["duration_s"] >= 0 and run.report.startswith("# Revue")
    assert [r.name for r in rs.list_runs()] == [workdir.name]
    state = vw.pipeline_state(rs.load_events(workdir))
    assert state["finished"] and [a["status"] for a in state["agents"]] == ["done"] * 7  # les 7 agents ont signalé leur travail
    assert "artifacts/ui_meta.json" in __import__("zipfile").ZipFile(__import__("io").BytesIO(rs.zip_run(workdir))).namelist()


def test_decision_humaine_modifie_le_run_sans_ecraser_lancien(runs):
    first = rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline"))
    second = rs.execute_run(
        mode="offline", topic="", workdir=rs.new_run_dir("offline"), parent=first.name,
        human_decisions={"W4410813691": ("include", "relecture")},
    )
    assert first != second and rs.load_run(first).flow["included"] == 2
    new = rs.load_run(second)
    assert new.flow["included"] == 3 and new.meta["parent"] == first.name
    assert new.human_decisions == {"W4410813691": ("include", "relecture")}
    assert len(rs.list_runs()) == 2


def test_relance_reprend_le_run_parent_au_screening(runs):
    first = rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline"))
    second = rs.execute_run(
        mode="offline", topic="", workdir=rs.new_run_dir("offline"), parent=first.name, resume_from="screening",
        human_decisions={"W4410813691": ("include", "relecture")},
    )
    new = rs.load_run(second)
    assert new.flow["included"] == 3 and new.meta["resume_from"] == "screening" and new.meta["resume_fallback"] is None
    events = rs.load_events(second)
    assert not any(e.get("kind") == "tool" for e in events)  # aucune base interrogée : corpus du run parent
    state = vw.pipeline_state(events)
    assert [a["status"] for a in state["agents"]] == ["done"] * 7


def test_relance_sans_point_de_reprise_refait_l_analyse_complete(runs):
    first = rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline"))
    (first / "artifacts" / "checkpoint.json").unlink()  # run antérieur à la reprise
    second = rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline"), parent=first.name,
                            resume_from="evidence")
    meta = rs.load_run(second).meta
    assert meta["resume_from"] is None and "aucun point de reprise" in meta["resume_fallback"]
    assert any(e.get("kind") == "tool" for e in rs.load_events(second))


def test_dossiers_de_run_uniques(runs):
    assert rs.new_run_dir("offline") != rs.new_run_dir("offline")


def test_run_incomplet_et_runs_absents(runs):
    broken = runs / "partiel"
    (broken / "artifacts").mkdir(parents=True)
    (broken / "artifacts" / "search_plan.json").write_text("{pas du json", encoding="utf-8")
    run = rs.load_run(broken)  # aucun artefact exploitable : valeurs vides, jamais d'exception
    assert run.flow == {} and run.papers == [] and run.status == "completed"
    assert rs.list_runs() == []  # pas de slr_run.json => pas listé
    assert rs.list_runs(runs / "inexistant") == []


def test_background_run_remonte_les_erreurs_et_resultats():
    ok = rs.BackgroundRun(lambda: "fait")
    bad = rs.BackgroundRun(lambda: 1 / 0)
    time.sleep(0.2)
    assert ok.done and ok.result == "fait" and ok.error is None
    assert bad.done and isinstance(bad.error, ZeroDivisionError)


def test_split_terms():
    assert rs.split_terms("slr, screening; systematic review ,") == ["slr", "screening", "systematic review"]
    assert rs.split_terms("") == []


class FakeResponse:
    def __init__(self, status, models=()):
        self.status_code = status
        self._models = models

    def json(self):
        return {"data": [{"id": m} for m in self._models]}


def test_controles_prealables_sans_cle_aucun_appel_reseau(monkeypatch):
    from slrresearch.core.config import Settings

    monkeypatch.setattr("httpx.get", lambda *a, **k: pytest.fail("pas d'appel réseau sans clé"))
    checks = rs.live_readiness(Settings(groq_api_key=""))
    assert [c.name for c in checks] == ["Clé API Groq"] and not checks[0].ok


def test_controles_prealables_cle_valide_refusee_ou_injoignable(monkeypatch):
    from slrresearch.core.config import Settings

    settings = Settings(groq_api_key="k", groq_model="m1")
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeResponse(200, ["m1", "m2"]))
    assert all(c.ok for c in rs.live_readiness(settings))
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeResponse(200, ["autre"]))
    assert not next(c for c in rs.live_readiness(settings) if c.name.startswith("Modèle")).ok
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeResponse(401))
    refused = rs.live_readiness(settings)
    assert not refused[0].ok and "refusée" in refused[0].hint
    monkeypatch.setattr("httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down")))
    offline = {c.name: c for c in rs.live_readiness(settings)}
    assert offline["Clé API Groq"].ok and not offline["Connexion à Groq"].ok


def test_aucune_trace_d_ollama_dans_la_configuration():
    from slrresearch.core import config

    assert not any("ollama" in name.lower() for name in dir(config.Settings))
    assert "ollama" not in open(config.__file__, encoding="utf-8").read().lower()


def test_journal_d_evenements_et_ligne_tronquee(runs):
    from slrresearch.ui.events import EventLog, read_events

    log = EventLog(runs / "events.jsonl")
    log("agent_start", agent="search", detail="é")
    with (runs / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"kind": "tronqu')  # écriture en cours côté pipeline
    assert [e["kind"] for e in read_events(runs / "events.jsonl")] == ["agent_start"]
    assert read_events(runs / "absent.jsonl") == []


def test_une_erreur_d_analyse_est_tracee_dans_le_journal(runs, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("Connection refused")

    monkeypatch.setattr(rs, "run_slr", boom)
    workdir = rs.new_run_dir("offline")
    with pytest.raises(ConnectionError):
        rs.execute_run(mode="offline", topic="", workdir=workdir)
    assert vw.pipeline_state(rs.load_events(workdir))["error"] == "ConnectionError : Connection refused"


def test_le_suivi_en_direct_rapporte_les_appels_aux_bases_et_aux_documents(runs):
    workdir = rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline"))
    kinds = {e["kind"] for e in rs.load_events(workdir)}
    assert {"run_start", "agent_start", "agent_done", "tool", "fetch", "extract", "run_done"} <= kinds
    state = vw.pipeline_state(rs.load_events(workdir))
    assert next(a for a in state["agents"] if a["key"] == "search")["sources"]  # au moins une base interrogée
    assert next(a for a in state["agents"] if a["key"] == "documents")["documents"] >= 1


def test_embeddings_locaux_sans_service_externe():
    from slrresearch.core.config import build_embeddings

    emb = build_embeddings()
    q = emb.embed_query("large language model screening")
    docs = emb.embed_documents(["large language model for abstract screening", "protein folding in yeast"])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(q, docs[0]) > dot(q, docs[1]) and abs(dot(q, q) - 1) < 1e-9
    assert emb.embed_query("") == [0.0] * emb.dim  # texte vide : vecteur nul, pas d'exception


def test_exports_et_prisma_du_module_reporting_sont_exposes(runs):
    run = rs.load_run(rs.execute_run(mode="offline", topic="", workdir=rs.new_run_dir("offline")))
    assert {"references_all.bib", "references_included.ris", "references_included.csv"} <= set(run.exports)
    assert run.prisma_svg.startswith("<svg") and "PRISMA 2020" in run.prisma_svg
    assert "ab_kappa" in next(s for s in run.stages if s["stage"] == "TD04 screening")  # calculé, mais plus affiché


def test_run_sans_exports(runs):
    assert rs.RunData(path=runs / "vide").exports == {} and rs.RunData(path=runs / "vide").prisma_svg == ""
