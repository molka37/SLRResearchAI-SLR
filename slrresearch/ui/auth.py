"""Authentification de l'interface.

Un seul compte, défini dans l'environnement (`.env`) :
- `SLR_UI_USER` : identifiant (défaut `admin`, l'identifiant n'est pas un secret) ;
- `SLR_UI_PASSWORD_HASH` (recommandé) : empreinte PBKDF2-SHA256 produite par `scripts/hash_password.py` ;
- ou `SLR_UI_PASSWORD` : mot de passe en clair, accepté s'il est assez robuste.

Il n'y a plus de mot de passe par défaut : sans configuration, ou avec un mot de passe faible (`admin`,
moins de `MIN_PASSWORD_LENGTH` caractères, égal à l'identifiant), la connexion est refusée et l'écran de
connexion explique quoi renseigner. Après `MAX_FAILURES` échecs pour un identifiant en `LOCK_SECONDS`
secondes, cet identifiant est bloqué pendant `LOCK_SECONDS` (compteur partagé par toutes les sessions du
processus : rafraîchir la page ne le remet pas à zéro). Comparaisons en temps constant.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import threading
import time

DEFAULT_USER = "admin"
SESSION_KEY = "_auth_user"
MIN_PASSWORD_LENGTH = 10
WEAK_PASSWORDS = {"admin", "password", "motdepasse", "123456", "12345678", "1234567890", "azerty", "qwerty",
                  "letmein", "changeme", "slrresearch", "administrator", "adminadmin", "password123"}
HASH_SCHEME = "pbkdf2_sha256"
HASH_ITERATIONS = 600_000
MAX_FAILURES = 5
LOCK_SECONDS = 300

_failures: dict[str, list[float]] = {}
_failures_lock = threading.Lock()


def hash_password(password: str, *, iterations: int = HASH_ITERATIONS, salt: bytes | None = None) -> str:
    """Empreinte `pbkdf2_sha256$<itérations>$<sel b64>$<empreinte b64>` à placer dans SLR_UI_PASSWORD_HASH."""
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    b64 = lambda raw: base64.b64encode(raw).decode()  # noqa: E731
    return f"{HASH_SCHEME}${iterations}${b64(salt)}${b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, iterations, salt, expected = encoded.split("$")
        if scheme != HASH_SCHEME:
            return False
        digest = hashlib.pbkdf2_hmac("sha256", (password or "").encode(), base64.b64decode(salt), int(iterations))
        return hmac.compare_digest(digest, base64.b64decode(expected))
    except (ValueError, TypeError):
        return False


def expected_user() -> str:
    return (os.environ.get("SLR_UI_USER") or DEFAULT_USER).strip()


def password_weakness(password: str, user: str = "") -> str | None:
    """Raison pour laquelle `password` est refusé, ou None s'il est acceptable."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"moins de {MIN_PASSWORD_LENGTH} caractères"
    if password.lower() in WEAK_PASSWORDS or (user and password.lower() == user.lower()):
        return "mot de passe trop courant ou égal à l'identifiant"
    return None


def configuration_problem() -> str | None:
    """Message à afficher si le compte n'est pas utilisable (None : configuration correcte)."""
    encoded = os.environ.get("SLR_UI_PASSWORD_HASH", "").strip()
    if encoded:
        if encoded.split("$")[0] != HASH_SCHEME or encoded.count("$") != 3:
            return "SLR_UI_PASSWORD_HASH n'est pas une empreinte valide : générez-la avec scripts/hash_password.py."
        return None
    password = os.environ.get("SLR_UI_PASSWORD", "")
    if not password:
        return ("Aucun mot de passe configuré. Renseignez SLR_UI_PASSWORD_HASH (python scripts/hash_password.py) "
                "ou SLR_UI_PASSWORD dans .env, puis relancez l'interface.")
    if reason := password_weakness(password, expected_user()):
        return f"Mot de passe SLR_UI_PASSWORD refusé ({reason}). Choisissez-en un plus robuste dans .env."
    return None


def _recent_failures(user: str, now: float) -> list[float]:
    recent = [t for t in _failures.get(user, []) if now - t < LOCK_SECONDS]
    _failures[user] = recent
    return recent


def lock_remaining(user: str, now: float | None = None) -> int:
    """Secondes de blocage restantes pour cet identifiant (0 : pas bloqué)."""
    now = time.monotonic() if now is None else now
    key = (user or "").strip().lower()
    with _failures_lock:
        recent = _recent_failures(key, now)
        if len(recent) < MAX_FAILURES:
            return 0
        return max(1, int(recent[-MAX_FAILURES] + LOCK_SECONDS - now))


def reset_failures() -> None:
    with _failures_lock:
        _failures.clear()


def check_credentials(user: str, password: str) -> bool:
    """Vrai si l'identifiant et le mot de passe correspondent au compte configuré et que l'identifiant n'est pas
    bloqué. Chaque échec est compté ; une réussite remet le compteur de l'identifiant à zéro."""
    if configuration_problem():
        return False
    user = (user or "").strip()
    if lock_remaining(user):
        return False
    ok_user = hmac.compare_digest(user.encode(), expected_user().encode())
    encoded = os.environ.get("SLR_UI_PASSWORD_HASH", "").strip()
    if encoded:
        ok_password = verify_password(password or "", encoded)
    else:
        ok_password = hmac.compare_digest((password or "").encode(), os.environ.get("SLR_UI_PASSWORD", "").encode())
    key = user.lower()
    with _failures_lock:
        if ok_user and ok_password:
            _failures.pop(key, None)
        else:
            _failures.setdefault(key, []).append(time.monotonic())
    return ok_user and ok_password
