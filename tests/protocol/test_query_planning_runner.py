"""Tests du runner isolé : aucun test n'appelle Groq ; le « live » est simulé par un faux modèle de chat."""

import importlib.util
import json
import socket
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from slrresearch.protocol.query_planning import runner
from slrresearch.protocol.query_planning.runner import (
    CallBudgetExceeded, MeteredModel, SavedResponseModel, build_live_model, load_decomposition,
    questions_from_texts, render_report, run_isolated, run_to_dict, write_outputs,
)

FIXTURE = runner.MOCK_FIXTURE
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_query_planning.py"
RQS = [r["question"] for r in json.loads(FIXTURE.read_text(encoding="utf-8"))["rqs"]]
TOPIC = runner.DEFAULT_TOPIC


@pytest.fixture
def no_network(monkeypatch):
    """Toute tentative de connexion ou de construction du vrai modèle Groq fait échouer le test."""
    def boom(*a, **k):
        raise AssertionError("accès réseau / modèle Groq interdit dans ce test")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr("slrresearch.core.config.build_model", boom)


class FakeChat:
    """Imite ChatGroq : `with_structured_output(schema, include_raw=True)` et `invoke`, avec usage_metadata."""

    def __init__(self, payload, *, structured_ok=True, usage=True, raw_text=None):
        self.payload, self.structured_ok, self.usage, self.raw_text = payload, structured_ok, usage, raw_text
        self.requests = 0

    def _msg(self, content=""):
        meta = {"input_tokens": 700, "output_tokens": 300, "total_tokens": 1000} if self.usage else None
        return NS(content=content, usage_metadata=meta)

    def with_structured_output(self, schema, include_raw=False):
        outer = self
        assert include_raw, "le runner doit demander le message brut pour mesurer les jetons"

        class _S:
            def invoke(self, prompt):
                outer.requests += 1
                if not outer.structured_ok:
                    return {"raw": outer._msg(), "parsed": None, "parsing_error": ValueError("tool_use_failed")}
                return {"raw": outer._msg(), "parsed": schema.model_validate(outer.payload), "parsing_error": None}

        return _S()

    def invoke(self, prompt):
        self.requests += 1
        return self._msg(self.raw_text if self.raw_text is not None else json.dumps(self.payload))


PAYLOAD = json.loads(FIXTURE.read_text(encoding="utf-8"))


# --- mock / saved : zéro appel ------------------------------------------------


def test_mode_mock_zero_appel_et_plan_complet(no_network):
    run = run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(load_decomposition(FIXTURE)), "mock")
    assert run.error is None and run.usage.calls == 0 and not run.usage.reports_usage
    assert len(run.plan.rq_plans) == 3 and len(run.plan.all_queries()) == 18


def test_mode_saved_rejoue_une_reponse_sauvegardee_sans_reseau(no_network, tmp_path):
    saved = tmp_path / "llm_response.json"
    saved.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    run = run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(load_decomposition(saved)), "saved")
    assert run.error is None and run.usage.calls == 0


def test_construction_et_validation_sans_groq(no_network):
    """Construction booléenne + validateurs = Python pur : le plan est identique à chaque rejeu."""
    first = run_to_dict(run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(PAYLOAD), "mock"))
    second = run_to_dict(run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(PAYLOAD), "mock"))
    for d in (first, second):
        d["run"].pop("created_at")
    assert first == second


def test_decomposition_invalide_refusee_avant_toute_execution(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a decomposition"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_decomposition(bad)


def test_rq_differentes_de_la_fixture_donnent_un_echec_propre_sans_exception(no_network):
    run = run_isolated("Autre sujet", questions_from_texts(["Une question jamais décomposée ?", "Une seconde question ?", "Troisième question ?", "Quatrième ?"]),
                       SavedResponseModel(PAYLOAD), "saved")
    assert run.plan is None and "RQ4" in run.error
    assert "FAILED" in render_report(run) and run_to_dict(run)["query_plan"] is None


# --- live (simulé) : un seul appel nécessaire -------------------------------------


def test_live_fait_un_seul_appel_et_releve_les_jetons():
    fake = FakeChat(PAYLOAD)
    model = MeteredModel(fake, max_calls=2)
    run = run_isolated(TOPIC, questions_from_texts(RQS), model, "live")
    assert run.error is None and fake.requests == 1 and run.usage.calls == 1
    assert run.usage.reports_usage and (run.usage.input_tokens, run.usage.output_tokens, run.usage.total_tokens) == (700, 300, 1000)
    assert run.captured_response == Decomposition_dump()


def Decomposition_dump():
    from slrresearch.protocol.query_planning.decomposition import Decomposition
    return Decomposition.model_validate(PAYLOAD).model_dump(mode="json")


def test_live_jetons_non_disponibles_ne_sont_jamais_estimes():
    run = run_isolated(TOPIC, questions_from_texts(RQS), MeteredModel(FakeChat(PAYLOAD, usage=False)), "live")
    data = run_to_dict(run)
    assert run.usage.calls == 1 and data["run"]["llm"]["total_tokens"] is None and data["run"]["llm"]["token_usage_available"] is False
    assert "not available" in render_report(run)


def test_live_repli_json_compte_deux_appels_puis_plafond_respecte():
    fake = FakeChat(PAYLOAD, structured_ok=False)
    run = run_isolated(TOPIC, questions_from_texts(RQS), MeteredModel(fake, max_calls=2), "live")
    assert run.error is None and fake.requests == 2 and run.usage.calls == 2 and run.usage.total_tokens == 2000
    capped = FakeChat(PAYLOAD, structured_ok=False)
    run = run_isolated(TOPIC, questions_from_texts(RQS), MeteredModel(capped, max_calls=1), "live")
    assert capped.requests == 1 and run.usage.calls == 1 and run.plan is None
    assert run.error.startswith("CallBudgetExceeded")  # le 2e appel n'est jamais envoyé


def test_plafond_d_appels_leve_une_erreur_explicite():
    model = MeteredModel(FakeChat(PAYLOAD), max_calls=1)
    model.with_structured_output(runner.Decomposition).invoke("p")
    with pytest.raises(CallBudgetExceeded):
        model.with_structured_output(runner.Decomposition).invoke("p")


def test_reponse_live_sauvegardee_meme_si_la_validation_echoue(tmp_path):
    out = tmp_path / "llm_response.json"
    questions = questions_from_texts(RQS + ["Une RQ supplémentaire absente de la réponse du modèle ?"])
    run = run_isolated(TOPIC, questions, MeteredModel(FakeChat(PAYLOAD)), "live", save_response=out)
    assert run.plan is None and out.exists()  # le quota dépensé n'est pas perdu : rejouable avec --saved
    assert json.loads(out.read_text(encoding="utf-8"))["rqs"][0]["rq_id"] == "RQ1"


def test_live_sans_cle_ne_tente_aucun_appel(monkeypatch):
    monkeypatch.setattr("slrresearch.core.config.Settings", lambda: NS(groq_api_key="", groq_model="m"))
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_live_model()


def test_live_desactive_les_relances_silencieuses_du_client(monkeypatch):
    raw = NS(max_retries=2)
    monkeypatch.setattr("slrresearch.core.config.build_model", lambda settings: raw)
    monkeypatch.setattr("slrresearch.core.config.Settings", lambda: NS(groq_api_key="k", groq_model="m"))
    assert build_live_model().model.max_retries == 0


# --- rapport et JSON ---------------------------------------------------------------


def test_rapport_contient_toutes_les_sections_demandees(no_network):
    run = run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(PAYLOAD), "mock")
    report = render_report(run)
    for needle in ["## Topic", "## Research questions", "## Extracted concepts per RQ", "essential terms", "complementary terms", "contextual terms",
                   "## Generated queries by RQ and type", "RQ3-technical", "## Validation", "Warnings:", "Errors:", "## Redundancy",
                   "Groq/LLM API calls: 0", "Token consumption: not available", TOPIC]:
        assert needle in report, needle


def test_sortie_json_structuree_et_ecriture_des_fichiers(no_network, tmp_path):
    run = run_isolated(TOPIC, questions_from_texts(RQS), SavedResponseModel(PAYLOAD), "mock")
    paths = write_outputs(run, tmp_path / "out")
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert set(data) == {"run", "topic", "questions", "query_plan", "legacy_queries", "redundancy"}
    assert data["run"]["llm"]["calls"] == 0 and data["run"]["status"] == "ok"
    assert {q["query_id"] for rq in data["query_plan"]["rq_plans"] for q in rq["queries"]} >= {"RQ1-core", "RQ3-methodological"}
    assert paths["report"].read_text(encoding="utf-8").startswith("# Query-planning report")


# --- script en ligne de commande ----------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("run_query_planning", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_mock_et_saved_sans_reseau(no_network, tmp_path, capsys):
    cli = _load_script()
    assert cli.main(["--mock", "--out", str(tmp_path / "m")]) == 0
    assert (tmp_path / "m" / "report.md").exists() and (tmp_path / "m" / "query_plan.json").exists()
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    assert cli.main(["--saved", str(saved), "--out", str(tmp_path / "s")]) == 0
    assert "Appels LLM : 0" in capsys.readouterr().out
    assert not (tmp_path / "m" / "llm_response.json").exists()


def test_cli_erreurs_propres(no_network, tmp_path):
    cli = _load_script()
    assert cli.main(["--saved", str(tmp_path / "absent.json"), "--out", str(tmp_path / "x")]) == 2
    with pytest.raises(SystemExit):  # un mode est obligatoire : jamais de live implicite
        cli.main([])


def test_cli_live_sans_cle_retourne_2_sans_appel(monkeypatch, tmp_path):
    monkeypatch.setattr("slrresearch.core.config.Settings", lambda: NS(groq_api_key="", groq_model="m"))
    assert _load_script().main(["--live", "--out", str(tmp_path / "l")]) == 2


def test_runner_n_importe_ni_pipeline_ni_clients_de_recherche():
    source = Path(runner.__file__).read_text(encoding="utf-8") + SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("slr_pipeline", "slrresearch.search", "slrresearch.screening", "slrresearch.rag", "slrresearch.synthesis", "run_slr"):
        assert forbidden not in source, forbidden
