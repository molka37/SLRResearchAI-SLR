"""Cache disque des réponses LLM : un appel identique n'est jamais payé deux fois.

La clé est un hachage du modèle, du type d'appel et du prompt exact. Seules les réponses
réussies sont stockées. Un fichier illisible est traité comme une absence (jamais d'erreur).
Les écritures sont atomiques, donc sûres avec le screening parallèle. Sous Windows, remplacer un fichier
qu'un autre thread lit ou remplace lève `PermissionError` : un verrou sérialise les accès d'une même instance,
et le remplacement est retenté si le blocage vient d'ailleurs (autre processus, antivirus).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path


def prompt_to_text(prompt) -> str:
    """Représentation stable d'un prompt (chaîne, liste de messages LangChain ou tuples)."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple)):
        return "\n".join(prompt_to_text(item) for item in prompt)
    role = getattr(prompt, "type", None)
    content = getattr(prompt, "content", None)
    if role is not None and content is not None:
        return f"[{role}] {content}"
    return repr(prompt)


REPLACE_ATTEMPTS = 5
REPLACE_DELAY = 0.02  # secondes, multipliées par le numéro de l'essai


def _replace_with_retry(source: str, target: Path) -> None:
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_DELAY * attempt)


class DiskCache:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()  # compteurs
        self._io_lock = threading.Lock()  # fichiers : lecture, remplacement, suppression

    def key(self, *parts: str) -> str:
        payload = json.dumps(list(parts), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        try:
            with self._io_lock:
                text = self._path(key).read_text(encoding="utf-8")
            value = json.loads(text)["value"]
            found = value if isinstance(value, str) else None
        except (OSError, ValueError, KeyError, TypeError):
            found = None
        with self._lock:
            if found is None:
                self.misses += 1
            else:
                self.hits += 1
        return found

    def set(self, key: str, value: str) -> None:
        tmp = None
        try:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"value": value}, handle, ensure_ascii=False)
            with self._io_lock:
                _replace_with_retry(tmp, path)
            tmp = None
        except OSError:
            pass  # un cache indisponible ne doit jamais faire échouer le pipeline
        finally:
            if tmp is not None:  # écriture non aboutie : pas de fichier temporaire orphelin
                Path(tmp).unlink(missing_ok=True)

    def delete(self, key: str) -> None:
        try:
            with self._io_lock:
                self._path(key).unlink(missing_ok=True)
        except OSError:
            pass

    def summary(self) -> str:
        return f"{self.hits} réponse(s) relue(s) du cache, {self.misses} appel(s) au LLM"
