from pathlib import Path

import pytest

from slrresearch.ui import auth


def test_identifiants_par_defaut_admin_admin(monkeypatch):
    monkeypatch.delenv("SLR_UI_USER", raising=False)
    monkeypatch.delenv("SLR_UI_PASSWORD", raising=False)
    assert auth.check_credentials("admin", "admin")
    assert auth.check_credentials(" admin ", "admin")  # espaces autour de l'identifiant tolérés
    assert not auth.check_credentials("admin", "Admin")
    assert not auth.check_credentials("", "")


def test_identifiants_surcharges_par_l_environnement(monkeypatch):
    monkeypatch.setenv("SLR_UI_USER", "zay")
    monkeypatch.setenv("SLR_UI_PASSWORD", "s3cret")
    assert auth.check_credentials("zay", "s3cret")
    assert not auth.check_credentials("admin", "admin")


pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app.py")


@pytest.fixture()
def login(tmp_path, monkeypatch):
    monkeypatch.setenv("SLR_RUNS_DIR", str(tmp_path))
    monkeypatch.delenv("SLR_UI_USER", raising=False)
    monkeypatch.delenv("SLR_UI_PASSWORD", raising=False)
    return AppTest.from_file(APP, default_timeout=60).run()


def submit(at, user, password):
    at.text_input(key="login_user").set_value(user)
    at.text_input(key="login_password").set_value(password)
    at.button[0].click()
    return at.run()


def test_sans_connexion_seul_l_ecran_de_connexion_est_affiche(login):
    assert not login.exception
    assert login.text_input(key="login_user") is not None
    assert not any(t.key == "topic" for t in login.text_area)


def test_mauvais_mot_de_passe_refuse(login):
    at = submit(login, "admin", "faux")
    assert any("incorrect" in e.value for e in at.error)
    assert auth.SESSION_KEY not in at.session_state


def test_admin_admin_ouvre_l_application_puis_deconnexion(login):
    at = submit(login, "admin", "admin")
    assert not at.exception
    assert at.text_area(key="topic").value == ""
    next(b for b in at.sidebar.button if b.key == "logout_btn").click()
    at = at.run()
    assert at.text_input(key="login_user") is not None
    assert not any(t.key == "topic" for t in at.text_area)
