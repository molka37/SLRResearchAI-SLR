"""Aucun secret dans les fichiers suivis par git (une clé Groq a déjà fuité dans l'historique : à révoquer)."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(
    r"gsk_[A-Za-z0-9]{20,}"                       # Groq
    r"|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}"      # OpenAI / Anthropic
    r"|AKIA[0-9A-Z]{16}"                          # AWS
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r"|^[ \t]*(?:GROQ_API_KEY|SLR_UI_PASSWORD)[ \t]*=[ \t]*\S+",  # valeur renseignée dans un fichier suivi
    re.M,
)


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git indisponible")
    return [ROOT / p for p in out.decode().split("\0") if p]


def test_aucun_secret_dans_les_fichiers_suivis():
    leaks = []
    for path in tracked_files():
        if path.suffix.lower() in {".docx", ".png", ".jpg", ".pdf", ".svg"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        leaks += [f"{path.relative_to(ROOT)}: {m.group(0)[:12]}…" for m in SECRET.finditer(text)]
    assert not leaks, f"Secret(s) suivi(s) par git : {leaks}"


def test_env_ignore_par_git():
    out = subprocess.run(["git", "check-ignore", ".env", ".env.local"], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.split() == [".env", ".env.local"]
