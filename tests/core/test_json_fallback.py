from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from slrresearch.core.llm import JsonFallbackModel


class Facets(BaseModel):
    facets: list[str]


class ToolRefusedError(Exception):
    """Simule groq.BadRequestError (400 tool_use_failed), qui n'est pas une ValueError."""


class FakeModel:
    def __init__(self, refuse_structured: bool, text: str = '```json\n{"facets": ["a", "b"]}\n```'):
        self.refuse_structured, self.text, self.prompts = refuse_structured, text, []

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, prompt):
                if outer.refuse_structured:
                    raise ToolRefusedError("tool_use_failed")
                return schema(facets=["direct"])

        return _S()

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.text)


def test_structured_ok_pas_de_repli():
    model = FakeModel(refuse_structured=False)
    assert JsonFallbackModel(model).with_structured_output(Facets).invoke("p").facets == ["direct"]
    assert model.prompts == []


def test_repli_json_quand_l_outil_est_refuse():
    model = FakeModel(refuse_structured=True)
    result = JsonFallbackModel(model).with_structured_output(Facets).invoke("question")
    assert result.facets == ["a", "b"]
    assert "JSON" in model.prompts[0]


def test_repli_accepte_une_liste_de_messages():
    model = FakeModel(refuse_structured=True)
    JsonFallbackModel(model).with_structured_output(Facets).invoke([("system", "s"), ("human", "h")])
    assert model.prompts[0][-1][0] == "human" and len(model.prompts[0]) == 3


def test_repli_invalide_leve_value_error_pour_les_replis_du_pipeline():
    model = FakeModel(refuse_structured=True, text="du texte sans json")
    with pytest.raises(ValueError):
        JsonFallbackModel(model).with_structured_output(Facets).invoke("p")
