"""Journal d'événements d'une analyse : écrit par le pipeline, lu par l'interface.

Un fichier JSON-lines par analyse (`events.jsonl`) : sûr entre threads (verrou), relisible après
un rechargement de page, et conservé avec l'analyse pour afficher la chronologie des agents.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class EventLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def __call__(self, kind: str, **data) -> None:
        line = json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, ensure_ascii=False, default=str)
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                pass  # un journal indisponible ne doit jamais interrompre une analyse


def read_events(path: str | Path) -> list[dict]:
    """Relit le journal ; une ligne tronquée (écriture en cours) est ignorée."""
    events: list[dict] = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return events
