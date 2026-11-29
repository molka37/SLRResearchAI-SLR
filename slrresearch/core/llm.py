"""Enrobage du modèle de chat : sortie structurée avec repli sur du JSON simple.

Certains modèles (ex. Groq `gpt-oss`) répondent parfois en texte au lieu d'appeler l'outil
imposé par `with_structured_output`. L'API renvoie alors `400 tool_use_failed`
(`BadRequestError`), qui n'est pas une `ValueError` : elle traversait les `except ValueError`
du pipeline et arrêtait toute la chaîne. Ici, toute erreur de l'appel structuré déclenche un
second appel « JSON seulement », validé par le même schéma Pydantic. Si ce second essai est
invalide, une `ValueError` (pydantic) est levée : les replis existants du pipeline
(facettes par défaut, décideur contrôlé…) prennent alors le relais.
"""

from __future__ import annotations

import json
import re
import sys

from types import SimpleNamespace

from slrresearch.core.cache import DiskCache, prompt_to_text
from slrresearch.core.retry import call_with_retry


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Aucun objet JSON dans la réponse du modèle")
    return json.loads(cleaned[start : end + 1])


def _model_id(model) -> str:
    return str(getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__)


class _StructuredWithFallback:
    def __init__(self, model, schema, cache: DiskCache | None = None, on_call=None, budget=None):
        self._model = model
        self._schema = schema
        self._cache = cache
        self._on_call = on_call
        self._budget = budget
        self._structured = model.with_structured_output(schema)

    def invoke(self, prompt, *args, **kwargs):
        if self._cache is None or args or kwargs:
            return self._compute(prompt, *args, **kwargs)
        key = self._cache.key(
            "structured", _model_id(self._model), self._schema.__name__,
            json.dumps(self._schema.model_json_schema(), sort_keys=True), prompt_to_text(prompt),
        )
        cached = self._cache.get(key)
        if cached is not None:
            try:
                return self._schema.model_validate_json(cached)
            except ValueError:
                pass  # entrée périmée (schéma modifié) : on recalcule
        result = self._compute(prompt)
        if hasattr(result, "model_dump_json"):
            self._cache.set(key, result.model_dump_json())
        return result

    def _compute(self, prompt, *args, **kwargs):
        if self._budget is not None:
            self._budget.spend()  # BudgetExceeded n'est pas rattrapé par le repli JSON ci-dessous
        if self._on_call:
            self._on_call()
        try:
            return call_with_retry(lambda: self._structured.invoke(prompt, *args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - tool_use_failed, 400, sortie invalide…
            print(
                f"[llm] sortie structurée refusée pour {self._schema.__name__} "
                f"({type(exc).__name__}) : repli sur du JSON simple",
                file=sys.stderr,
            )
            hint = (
                "\n\nRéponds UNIQUEMENT par un objet JSON valide, sans texte autour, "
                f"conforme à ce schéma :\n{json.dumps(self._schema.model_json_schema(), ensure_ascii=False)}"
            )
            fallback = prompt + hint if isinstance(prompt, str) else [*prompt, ("human", hint)]
            raw = call_with_retry(lambda: self._model.invoke(fallback))
            return self._schema.model_validate(_extract_json(str(raw.content)))


class JsonFallbackModel:
    """Délègue tout au modèle d'origine, sauf `with_structured_output` (repli JSON) et `invoke`
    (retry + cache disque optionnel)."""

    def __init__(self, model, cache: DiskCache | None = None, budget=None):
        self._model = model
        self.cache = cache
        self.budget = budget  # core/budget.CallBudget partagé par les modèles du run ; None = illimité
        self.on_call = None  # callback sans argument, appelé à chaque vrai appel au LLM (hors cache)

    def with_structured_output(self, schema):
        return _StructuredWithFallback(self._model, schema, self.cache, on_call=lambda: self.on_call and self.on_call(),
                                       budget=self.budget)

    def invoke(self, *args, **kwargs):
        if self.cache is None or len(args) != 1 or kwargs:
            if self.budget is not None:
                self.budget.spend()
            return call_with_retry(lambda: self._model.invoke(*args, **kwargs))
        key = self.cache.key("invoke", _model_id(self._model), prompt_to_text(args[0]))
        cached = self.cache.get(key)
        if cached is not None:
            return SimpleNamespace(content=cached)
        if self.budget is not None:
            self.budget.spend()
        if self.on_call:
            self.on_call()
        response = call_with_retry(lambda: self._model.invoke(*args))
        if isinstance(getattr(response, "content", None), str):
            self.cache.set(key, response.content)
        return response

    def forget(self, prompt) -> None:
        """Retire du cache la réponse d'`invoke` à ce prompt (réponse jugée inexploitable par l'appelant)."""
        if self.cache is not None:
            self.cache.delete(self.cache.key("invoke", _model_id(self._model), prompt_to_text(prompt)))

    def __getattr__(self, name):
        if name in ("_model", "cache", "on_call", "budget"):  # évite une récursion si l'objet n'est pas initialisé
            raise AttributeError(name)
        return getattr(self._model, name)
