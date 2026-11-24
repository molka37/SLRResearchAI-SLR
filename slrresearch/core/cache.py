"""Cache disque des réponses LLM : un appel identique n'est jamais payé deux fois.

La clé est un hachage du modèle, du type d'appel et du prompt exact. Seules les réponses
réussies sont stockées. Un fichier illisible est traité comme une absence (jamais d'erreur).
Les écritures sont atomiques, donc sûres avec le screening parallèle.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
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


class DiskCache:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()

    def key(self, *parts: str) -> str:
        payload = json.dumps(list(parts), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        try:
            value = json.loads(self._path(key).read_text(encoding="utf-8"))["value"]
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
        tmp_path = None
        try:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)

            # Sérialiser les écritures concurrentes
            with self._write_lock:
                fd, tmp = tempfile.mkstemp(
                    dir=path.parent,
                    suffix=".tmp",
                )
                tmp_path = Path(tmp)

                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        {"value": value},
                        handle,
                        ensure_ascii=False,
                    )

                # Remplacement atomique du fichier cache
                os.replace(tmp_path, path)
                tmp_path = None

        except OSError:
            pass  # Un cache indisponible ne doit pas bloquer le pipeline

        finally:
            # Supprimer le fichier temporaire même en cas d'échec
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def summary(self) -> str:
        return f"{self.hits} réponse(s) relue(s) du cache, {self.misses} appel(s) au LLM"