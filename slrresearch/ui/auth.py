"""Authentification simple de l'interface.

Un seul compte, lu dans l'environnement (`SLR_UI_USER`, `SLR_UI_PASSWORD`), par défaut `admin` / `admin`.
C'est un verrou d'accès minimal pour l'interface locale, pas une gestion d'utilisateurs : pas de
hachage stocké, pas de session persistante (la connexion dure le temps de la session Streamlit).
"""

from __future__ import annotations

import hmac
import os

DEFAULT_USER = "admin"
DEFAULT_PASSWORD = "admin"
SESSION_KEY = "_auth_user"


def expected_credentials() -> tuple[str, str]:
    return (os.environ.get("SLR_UI_USER") or DEFAULT_USER,
            os.environ.get("SLR_UI_PASSWORD") or DEFAULT_PASSWORD)


def check_credentials(user: str, password: str) -> bool:
    """Compare en temps constant l'identifiant et le mot de passe saisis au compte attendu."""
    exp_user, exp_password = expected_credentials()
    ok_user = hmac.compare_digest((user or "").strip().encode(), exp_user.encode())
    ok_password = hmac.compare_digest((password or "").encode(), exp_password.encode())
    return ok_user and ok_password
