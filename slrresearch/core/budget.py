"""Budget global d'appels LLM pour un run (quota Groq).

Un `CallBudget` partagé par tous les modèles d'un run (`JsonFallbackModel`) compte les vrais appels (les
réponses servies par le cache disque sont gratuites). Une fois le plafond atteint, chaque nouvel appel lève
`BudgetExceeded`, une erreur NON transitoire (jamais réessayée) : elle est absorbée par l'isolation des
erreurs des étapes (`core/failures.py`) — cas de screening laissés à l'humain, couples de preuves en erreur
puis disjoncteur, planificateur à règles, contrôle qualité déterministe — et le run se termine avec ce
qu'il a obtenu, au lieu de consommer tout le quota.
"""

from __future__ import annotations

import threading


class BudgetExceeded(RuntimeError):
    """Plafond d'appels LLM du run atteint."""


class CallBudget:
    def __init__(self, max_calls: int):
        if max_calls < 1:
            raise ValueError("Le budget doit autoriser au moins un appel")
        self.max_calls = max_calls
        self.used = 0
        self.refused = 0
        self._lock = threading.Lock()

    def spend(self) -> None:
        """Réserve un appel ; lève `BudgetExceeded` si le plafond est atteint."""
        with self._lock:
            if self.used >= self.max_calls:
                self.refused += 1
                raise BudgetExceeded(f"budget de {self.max_calls} appels LLM atteint pour ce run")
            self.used += 1

    def summary(self) -> dict:
        return {"max_calls": self.max_calls, "used": self.used, "refused": self.refused}
