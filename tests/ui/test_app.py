from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from slrresearch.core import config  # noqa: E402
from slrresearch.pipeline.slr_components import build_offline_components  # noqa: E402
from slrresearch.ui import auth  # noqa: E402
from slrresearch.ui import run_service as rs  # noqa: E402

PID = "W4410813691"
ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app.py")
TOPIC = "Impact de l'IA générative sur la maintenance prédictive"
ACADEMIC = ("ollama", "td0", "kappa", "pédagog", "améliorations", "démo hors ligne", "course")


class Ready:
    def __init__(self, ok=True):
        self.name, self.ok, self.hint = "Clé API Groq", ok, "Renseignez votre clé Groq pour lancer une analyse."


@pytest.fixture()
def app(tmp_path, monkeypatch):
    """Application complète ; Groq et le réseau sont remplacés par le jeu de données de test."""
    monkeypatch.setenv("SLR_RUNS_DIR", str(tmp_path))
    real = config.Settings
    monkeypatch.setattr(config, "Settings", lambda **kw: real(groq_api_key="", groq_model="modele-test", **kw))
    monkeypatch.setattr(rs, "live_readiness", lambda settings=None, timeout=4.0: [Ready(True)])
    monkeypatch.setattr(rs, "build_live_components", lambda settings=None, **kw: build_offline_components(ROOT / "data" / "course_artifacts"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state[auth.SESSION_KEY] = "admin"  # connexion déjà faite (l'écran de connexion est testé à part)
    return at.run()


def launch(at, topic=TOPIC):
    at.text_area(key="topic").set_value(topic).run()
    next(b for b in at.button if b.key == "run_btn").click()
    return at.run()


def kpis(at):
    return {m.label: m.value for m in at.metric}


def visible_text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [b.label for b in at.button]
    parts += [t.label for t in at.tabs] + [w.label for w in at.text_input] + [w.label for w in at.expander]
    return " ".join(parts).lower()


def test_accueil_une_saisie_de_sujet_et_les_sept_agents(app):
    assert not app.exception and not app.tabs
    assert app.text_area(key="topic").value == ""
    assert next(b for b in app.button if b.key == "run_btn").disabled  # pas de sujet, pas de lancement
    assert sum("class=\"agent waiting\"" in m.value for m in app.markdown) == 1  # un bloc HTML contenant les 7 cartes
    html = next(m.value for m in app.markdown if "Agent Cadrage" in m.value)
    assert all(name in html for name in ("Agent Recherche", "Agent Sélection", "Agent Documents", "Agent Preuves", "Agent Synthèse", "Agent Qualité"))
    assert any(t.label == "Clé API Groq" for t in app.text_input)  # pas de clé dans .env : saisie proposée
    assert not any(r.key == "mode_radio" for r in app.sidebar.radio)  # plus de mode démo


def test_un_sujet_trop_court_ne_lance_rien(app):
    app.text_area(key="topic").set_value("IA").run()
    assert next(b for b in app.button if b.key == "run_btn").disabled
    assert any("8 caractères minimum" in c.value for c in app.caption)
    app.text_area(key="topic").set_value("IA générative et maintenance").run()
    assert not next(b for b in app.button if b.key == "run_btn").disabled


def test_aucun_vocabulaire_academique_ni_ollama(app):
    assert not [w for w in ACADEMIC if w in visible_text(app)]
    app = launch(app)
    assert not app.exception and not app.error
    assert not [w for w in ACADEMIC if w in visible_text(app)]


def test_lancement_complet_affiche_les_resultats(app):
    app = launch(app)
    assert not app.exception and not app.error
    assert [t.label for t in app.tabs] == ["📄 Synthèse", "🔎 Sources", "✅ Sélection", "📚 Preuves", "🛡️ Fiabilité", "🤖 Agents", "⚙️ Technique"]
    k = kpis(app)
    assert k["Études retenues"] == "2" and k["Questions couvertes"] == "3/3" and k["Fiabilité"].endswith("%")
    downloads = {el.proto.label for el in app.get("download_button")}
    assert {"⬇ Rapport (.md)", "⬇ Analyse complète (.zip)", "⬇ BIB — retenus", "⬇ RIS — tous", "⬇ CSV — retenus", "⬇ Diagramme (.svg)"} <= downloads
    assert any("data:image/svg+xml" in m.value for m in app.markdown)  # diagramme PRISMA 2020
    assert any("Agent Qualité" in m.value and 'class="agent done"' in m.value for m in app.markdown)  # onglet Agents : bilan


def test_sans_cle_valide_le_lancement_est_bloque(app, monkeypatch):
    monkeypatch.setattr(rs, "live_readiness", lambda settings=None, timeout=4.0: [Ready(False)])
    app.session_state["api_key"] = "gsk_refusee"  # change la clé de cache de la vérification
    app.text_area(key="topic").set_value(TOPIC).run()
    assert not app.exception
    assert next(b for b in app.button if b.key == "run_btn").disabled
    assert any("Renseignez votre clé Groq" in w.value for w in app.warning)


def test_validation_humaine_puis_relance_cree_une_nouvelle_analyse(app):
    app = launch(app)
    first = rs.list_runs()[0]
    app.radio(key=f"choice_{PID}").set_value("include")
    app.text_area(key=f"reason_{PID}").set_value("Pertinent après relecture")
    next(b for b in app.button if "Enregistrer ma décision" in b.label).click()
    app.run()
    assert app.session_state["human_draft"] == {PID: ("include", "Pertinent après relecture")}
    next(b for b in app.button if b.key == "rerun").click()
    app.run()
    assert not app.exception and not app.error
    assert len(rs.list_runs()) == 2 and app.session_state["human_draft"] == {}
    new = rs.load_run(app.session_state["current_run"])
    assert new.meta["parent"] == first.name and new.human_decisions[PID][0] == "include"


def test_decision_sans_justification_refusee(app):
    app = launch(app)
    app.radio(key=f"choice_{PID}").set_value("include")
    next(b for b in app.button if "Enregistrer ma décision" in b.label).click()
    app.run()
    assert any("justifiez" in e.value for e in app.error)
    assert not app.session_state["human_draft"]


def test_historique_et_nouvelle_analyse(app):
    app = launch(app)
    history = app.sidebar.selectbox(key="history_pick")
    assert not history.disabled and history.value is None and "terminée" in history.options[0]
    for _ in range(2):  # on peut rouvrir plusieurs fois la même analyse
        next(b for b in app.sidebar.button if b.key == "new_btn").click()
        app.run()
        assert not app.exception and not app.tabs and app.text_area(key="topic")  # retour à la saisie
        app.sidebar.selectbox(key="history_pick").select_index(0).run()
        assert not app.exception and len(app.tabs) == 7
        assert app.sidebar.selectbox(key="history_pick").value is None


def test_echec_d_une_analyse_est_explique_sans_planter(app, monkeypatch):
    def boom(**kwargs):
        raise ConnectionError("Connection refused")

    monkeypatch.setattr(rs, "execute_run", boom)
    app = launch(app)
    assert not app.exception
    assert any("Connexion impossible" in e.value for e in app.error)
    assert not [w for w in ACADEMIC if w in visible_text(app)]
    assert rs.list_runs() == []
    next(b for b in app.button if b.key == "failed_back").click()
    app.run()
    assert app.text_area(key="topic") is not None and not app.tabs


def test_onglet_preuves_montre_le_comportement_du_rag(app):
    app = launch(app)
    text = visible_text(app)
    assert "comportement du rag" in text and "suivi par couple" in text
    labels = {m.label for m in app.metric}
    assert {"Sélection", "Rejet", "Abstention", "Couples couverts"} <= labels
    assert kpis(app)["Rejet"] == "0%" and "propositions du llm" in text
    assert any(s.label == "Résultat" for s in app.selectbox)  # filtre du suivi par couple


def test_humain_dans_la_boucle_du_rag_decision_memorisee_a_la_relance(app, monkeypatch, tmp_path):
    """Un cas douteux du RAG est affiché ; la décision justifiée est mémorisée à la relance."""
    import json
    from types import SimpleNamespace
    from slrresearch.pipeline.human_feedback import build_review_queue

    question = SimpleNamespace(identifier="RQ1", question="Quel impact sur le temps de réparation ?")
    case = build_review_queue([{"rq_id": "RQ1", "paper_id": PID, "status": "human_review", "reason": "proche",
                                "quote": "The chatbot reduced the time to repair by 25%.",
                                "source_sentence": "The chatbot reduced the mean time to repair by 25%.",
                                "similarity": 0.92, "page": 3}], [], {}, [question])[0].model_dump()
    real = rs.load_run

    def with_case(path):
        data = real(path)
        if not data.meta.get("evidence_decisions"):  # la relance n'a plus le cas : il est tranché
            data.review = {"cases": [case], "applied": [], "self_evaluation": None}
        return data

    monkeypatch.setattr(rs, "load_run", with_case)
    app = launch(app)
    assert "cas où le rag se trompe probablement" in visible_text(app)
    next(r for r in app.radio if r.key == f"ev_choice_{case['key']}").set_value("accept")
    next(t for t in app.text_input if t.key == f"ev_reason_{case['key']}").set_value("Même résultat, phrase exacte")
    next(b for b in app.button if f"evidence_{case['key']}" in str(b.key)).click()
    app = app.run()
    next(b for b in app.button if b.key == "rerun_evidence").click()
    app = app.run()
    for _ in range(30):
        if not any(b.key == "rerun_evidence" for b in app.button) and (tmp_path / "rag_feedback.jsonl").exists():
            break
        app = app.run()
    saved = [json.loads(line) for line in (tmp_path / "rag_feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    assert saved[0]["key"] == case["key"] and saved[0]["decision"] == "accept" and saved[0]["rag_decision"] == "reject"
    assert saved[0]["justification"] == "Même résultat, phrase exacte"
