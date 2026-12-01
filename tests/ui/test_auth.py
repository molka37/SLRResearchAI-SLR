from pathlib import Path

import pytest

from slrresearch.ui import auth

STRONG = "corpus-verifie-2026"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("SLR_UI_USER", "SLR_UI_PASSWORD", "SLR_UI_PASSWORD_HASH"):
        monkeypatch.delenv(name, raising=False)
    auth.reset_failures()
    yield
    auth.reset_failures()


def test_plus_de_compte_admin_admin_par_defaut():
    assert auth.configuration_problem()
    assert not auth.check_credentials("admin", "admin")
    assert not auth.check_credentials("admin", "")


@pytest.mark.parametrize("weak", ["admin", "court", "password123", "Administrator"])
def test_mot_de_passe_faible_refuse(monkeypatch, weak):
    monkeypatch.setenv("SLR_UI_USER", "administrator")
    monkeypatch.setenv("SLR_UI_PASSWORD", weak)
    assert "refusé" in auth.configuration_problem()
    assert not auth.check_credentials("administrator", weak)


def test_mot_de_passe_en_clair_robuste(monkeypatch):
    monkeypatch.setenv("SLR_UI_USER", "zay")
    monkeypatch.setenv("SLR_UI_PASSWORD", STRONG)
    assert auth.configuration_problem() is None
    assert auth.check_credentials(" zay ", STRONG)  # espaces autour de l'identifiant tolérés
    assert not auth.check_credentials("zay", STRONG.upper())
    assert not auth.check_credentials("admin", STRONG)


def test_empreinte_pbkdf2(monkeypatch):
    encoded = auth.hash_password(STRONG, iterations=1000)
    assert encoded.startswith("pbkdf2_sha256$1000$") and STRONG not in encoded
    assert auth.hash_password(STRONG, iterations=1000) != encoded  # sel aléatoire
    monkeypatch.setenv("SLR_UI_PASSWORD_HASH", encoded)
    monkeypatch.setenv("SLR_UI_PASSWORD", "ignoré quand l'empreinte existe")
    assert auth.configuration_problem() is None
    assert auth.check_credentials("admin", STRONG)
    assert not auth.check_credentials("admin", "ignoré quand l'empreinte existe")
    assert not auth.verify_password(STRONG, "n'importe quoi")


def test_empreinte_invalide_signalee(monkeypatch):
    monkeypatch.setenv("SLR_UI_PASSWORD_HASH", "md5$abc")
    assert "empreinte" in auth.configuration_problem()
    assert not auth.check_credentials("admin", "md5$abc")


def test_blocage_apres_echecs_repetes(monkeypatch):
    monkeypatch.setenv("SLR_UI_PASSWORD", STRONG)
    for _ in range(auth.MAX_FAILURES):
        assert not auth.check_credentials("admin", "mauvais-mot-de-passe")
    assert auth.lock_remaining("admin") > 0
    assert not auth.check_credentials("admin", STRONG)  # même le bon mot de passe est refusé pendant le blocage
    assert auth.lock_remaining("admin", now=10**9) == 0  # levé une fois le délai écoulé


def test_reussite_remet_le_compteur_a_zero(monkeypatch):
    monkeypatch.setenv("SLR_UI_PASSWORD", STRONG)
    for _ in range(auth.MAX_FAILURES - 1):
        auth.check_credentials("admin", "faux")
    assert auth.check_credentials("admin", STRONG)
    for _ in range(auth.MAX_FAILURES - 1):
        auth.check_credentials("admin", "faux")
    assert auth.lock_remaining("admin") == 0


pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app.py")


@pytest.fixture()
def login(tmp_path, monkeypatch):
    monkeypatch.setenv("SLR_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("SLR_UI_PASSWORD", STRONG)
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
    assert not login.warning  # configuration correcte : pas d'avertissement


def test_sans_mot_de_passe_configure_l_ecran_l_explique(tmp_path, monkeypatch):
    monkeypatch.setenv("SLR_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Aucun mot de passe" in w.value for w in at.warning)
    at = submit(at, "admin", "admin")
    assert auth.SESSION_KEY not in at.session_state


def test_mauvais_mot_de_passe_refuse(login):
    at = submit(login, "admin", "faux")
    assert any("incorrect" in e.value for e in at.error)
    assert auth.SESSION_KEY not in at.session_state


def test_connexion_puis_deconnexion(login):
    at = submit(login, "admin", STRONG)
    assert not at.exception
    assert at.text_area(key="topic").value == ""
    next(b for b in at.sidebar.button if b.key == "logout_btn").click()
    at = at.run()
    assert at.text_input(key="login_user") is not None
    assert not any(t.key == "topic" for t in at.text_area)
