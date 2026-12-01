"""Génère l'empreinte du mot de passe de l'interface, à copier dans .env (SLR_UI_PASSWORD_HASH).

Usage : python scripts/hash_password.py   (le mot de passe est saisi sans écho, jamais passé en argument)
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slrresearch.ui.auth import expected_user, hash_password, password_weakness  # noqa: E402


def main() -> int:
    password = getpass.getpass("Nouveau mot de passe de l'interface : ")
    if reason := password_weakness(password, expected_user()):
        print(f"Refusé : {reason}.", file=sys.stderr)
        return 1
    if getpass.getpass("Confirmez : ") != password:
        print("Les deux saisies diffèrent.", file=sys.stderr)
        return 1
    print("Ajoutez cette ligne à .env (et retirez SLR_UI_PASSWORD s'il y figure) :")
    print(f"SLR_UI_PASSWORD_HASH={hash_password(password)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
