from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from slrresearch.core.budget import BudgetExceeded, CallBudget
from slrresearch.core.cache import DiskCache
from slrresearch.core.llm import JsonFallbackModel
from slrresearch.core.retry import is_transient


class Echo:
    model_name = "echo"

    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content='{"value": "ok"}')

    def with_structured_output(self, schema):
        class Refuse:  # le modèle répond en texte au lieu d'appeler l'outil : repli JSON
            def invoke(self, prompt):
                raise ValueError("pas d'outil")
        return Refuse()


class Value(BaseModel):
    value: str


def test_budget_partage_plafonne_les_vrais_appels_et_pas_le_cache(tmp_path):
    budget = CallBudget(2)
    model = JsonFallbackModel(Echo(), cache=DiskCache(tmp_path), budget=budget)
    model.invoke("a")
    model.invoke("a")  # servi par le cache : gratuit
    model.with_structured_output(Value).invoke("b")  # un appel logique, même avec le repli JSON
    assert budget.used == 2
    with pytest.raises(BudgetExceeded):
        model.invoke("c")
    assert budget.summary() == {"max_calls": 2, "used": 2, "refused": 1}


def test_depassement_n_est_jamais_reessaye():
    assert not is_transient(BudgetExceeded("x"))
    with pytest.raises(ValueError):
        CallBudget(0)
