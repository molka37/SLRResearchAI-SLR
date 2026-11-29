"""Isolation des erreurs par unité de travail (couple RQ × étude, réparation, contrôle LLM).

Un appel LLM ou réseau qui échoue encore après les nouvelles tentatives (`core/retry.py`) ne doit pas
annuler tout le travail déjà fait : l'unité concernée est marquée en erreur, l'erreur est tracée, et
l'étape continue. Après `max_consecutive` échecs d'affilée (quota journalier épuisé, panne de l'API),
le disjoncteur s'ouvre : les unités restantes ne sont plus tentées, ce qui évite d'enchaîner des
minutes d'attente pour rien. Le pipeline poursuit avec ce qu'il a déjà obtenu.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

MAX_CONSECUTIVE_FAILURES = 3


def error_text(exc: BaseException, limit: int = 300) -> str:
    """« TypeErreur: message » tronqué, lisible dans le rapport et les artefacts."""
    message = " ".join(str(exc).split())[:limit]
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


class FailureLog:
    """Journal des échecs d'une étape + disjoncteur sur échecs consécutifs."""

    def __init__(self, max_consecutive: int = MAX_CONSECUTIVE_FAILURES,
                 on_failure: Callable[[dict], None] | None = None):
        self.max_consecutive = max_consecutive
        self.on_failure = on_failure
        self.entries: list[dict] = []
        self._consecutive = 0
        self._lock = threading.Lock()  # partagé entre les threads de l'étape des preuves

    @property
    def tripped(self) -> bool:
        """Vrai quand les échecs consécutifs ont atteint le seuil : ne plus tenter d'appel."""
        return self.max_consecutive > 0 and self._consecutive >= self.max_consecutive

    def record(self, step: str, exc: BaseException, *, counts: bool = True, **context) -> dict:
        """Trace un échec. `counts=False` : échec avec repli local, qui n'ouvre pas le disjoncteur."""
        entry = {"step": step, **context, "error": error_text(exc), "error_type": type(exc).__name__}
        with self._lock:
            self.entries.append(entry)
            if counts:
                self._consecutive += 1
                if self.tripped:
                    entry["breaker_opened"] = True
        if self.on_failure is not None:
            try:
                self.on_failure(entry)
            except Exception:  # noqa: BLE001 - le suivi ne doit jamais faire échouer l'étape
                pass
        return entry

    def success(self) -> None:
        with self._lock:
            self._consecutive = 0
