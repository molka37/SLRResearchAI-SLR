"""Audit des dépendances : vulnérabilités connues (pip-audit, base PyPA/OSV) et fichier de versions exactes.

Usage :
    python scripts/audit_dependencies.py           # audite requirements-lock.txt (réseau : base OSV, pas de LLM)
    python scripts/audit_dependencies.py --lock    # régénère requirements-lock.txt depuis l'environnement courant

pip-audit n'est pas une dépendance d'exécution : `python -m pip install pip-audit` une fois, dans le .venv.
Code de sortie non nul si une vulnérabilité est trouvée (utilisable en CI).
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
from importlib import metadata
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"
HEADER = (
    "# Versions exactes de l'environnement testé (pytest vert), à auditer : pip-audit -r requirements-lock.txt\n"
    "# Régénérer après une mise à jour des paquets : python scripts/audit_dependencies.py --lock\n"
)


def _name(requirement: str) -> str:
    return re.split(r"[\s;<>=!~\[(]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def audit_tool_only() -> set[str]:
    """Paquets installés uniquement pour pip-audit (l'outil et ses dépendances que rien d'autre n'utilise)."""
    installed = {d.metadata["Name"].lower().replace("_", "-"): d for d in metadata.distributions()}
    requires = {name: {_name(r) for r in (d.requires or []) if "extra ==" not in r} for name, d in installed.items()}
    def closure(roots):
        seen, todo = set(), list(roots)
        while todo:
            name = todo.pop()
            if name in installed and name not in seen:
                seen.add(name)
                todo += requires[name]
        return seen
    tool = closure(["pip-audit"])
    others = closure(n for n in installed if n not in tool and n not in {"pip", "setuptools", "wheel"})
    return tool - others


def write_lock() -> int:
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
                            check=True, capture_output=True, text=True).stdout
    excluded = audit_tool_only()
    lines = [line for line in frozen.splitlines() if _name(line) not in excluded]
    LOCK.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"{LOCK.name} : {len(lines)} paquets ({len(excluded)} propres à pip-audit exclus)")
    return 0


def audit() -> int:
    if importlib.util.find_spec("pip_audit") is None:
        print("pip-audit absent : python -m pip install pip-audit", file=sys.stderr)
        return 2
    return subprocess.run([sys.executable, "-m", "pip_audit", "-r", str(LOCK), "--no-deps", "--desc", "on"]).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", action="store_true", help="régénère requirements-lock.txt")
    args = parser.parse_args()
    return write_lock() if args.lock else audit()


if __name__ == "__main__":
    raise SystemExit(main())
