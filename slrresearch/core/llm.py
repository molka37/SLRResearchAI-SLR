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

from slrresearch.core.retry import call_with_retry


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Aucun objet JSON dans la réponse du modèle")
    return json.loads(cleaned[start : end + 1])


class _StructuredWithFallback:
    def __init__(self, model, schema):
        self._model = model
        self._schema = schema
        self._structured = model.with_structured_output(schema)

    def invoke(self, prompt, *args, **kwargs):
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
    """Délègue tout au modèle d'origine, sauf `with_structured_output`."""

    def __init__(self, model):
        self._model = model

    def with_structured_output(self, schema):
        return _StructuredWithFallback(self._model, schema)

    def invoke(self, *args, **kwargs):
        return call_with_retry(lambda: self._model.invoke(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._model, name)
