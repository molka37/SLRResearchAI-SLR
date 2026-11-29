import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from types import SimpleNamespace

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from slrresearch.core.cache import DiskCache, prompt_to_text
from slrresearch.core.llm import JsonFallbackModel


class Verdict(BaseModel):
    label: str
    score: float = 0.5


class FakeModel:
    model_name = "fake-model"

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def _bump(self):
        with self.lock:
            self.calls += 1

    def invoke(self, prompt, *args, **kwargs):
        self._bump()
        return SimpleNamespace(content=f"réponse {self.calls}")

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, prompt):
                outer._bump()
                return schema(label=f"label-{outer.calls}", score=0.9)

        return _S()


def test_invoke_second_appel_vient_du_cache(tmp_path):
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    first = llm.invoke("bonjour").content
    assert llm.invoke("bonjour").content == first
    assert model.calls == 1
    assert (llm.cache.hits, llm.cache.misses) == (1, 1)


def test_prompt_different_ne_partage_pas_le_cache(tmp_path):
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    llm.invoke("a")
    llm.invoke("b")
    assert model.calls == 2


def test_cache_persistant_entre_deux_executions(tmp_path):
    JsonFallbackModel(FakeModel(), cache=DiskCache(tmp_path)).invoke("question")
    second_model = FakeModel()
    answer = JsonFallbackModel(second_model, cache=DiskCache(tmp_path)).invoke("question")
    assert answer.content == "réponse 1" and second_model.calls == 0


def test_sortie_structuree_mise_en_cache(tmp_path):
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    structured = llm.with_structured_output(Verdict)
    first = structured.invoke("juge ceci")
    again = structured.invoke("juge ceci")
    assert isinstance(again, Verdict) and again == first
    assert model.calls == 1


def test_modele_different_ou_schema_different_invalident(tmp_path):
    cache = DiskCache(tmp_path)
    a, b = FakeModel(), FakeModel()
    b.model_name = "autre-modele"
    JsonFallbackModel(a, cache=cache).invoke("p")
    JsonFallbackModel(b, cache=cache).invoke("p")
    assert (a.calls, b.calls) == (1, 1)

    class Autre(BaseModel):
        label: str

    llm = JsonFallbackModel(a, cache=cache)
    llm.with_structured_output(Verdict).invoke("p")
    llm.with_structured_output(Autre).invoke("p")
    assert a.calls == 3


def test_les_echecs_ne_sont_pas_mis_en_cache(tmp_path):
    class Flaky(FakeModel):
        def invoke(self, prompt, *args, **kwargs):
            self._bump()
            if self.calls == 1:
                raise ValueError("panne")
            return SimpleNamespace(content="ok")

    model = Flaky()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    try:
        llm.invoke("p")
    except ValueError:
        pass
    assert llm.invoke("p").content == "ok"
    assert model.calls == 2


def test_fichier_corrompu_traite_comme_absent(tmp_path):
    cache = DiskCache(tmp_path)
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=cache)
    llm.invoke("p")
    for file in tmp_path.rglob("*.json"):
        file.write_text("{pas du json", encoding="utf-8")
    assert llm.invoke("p").content == "réponse 2"  # recalculé, sans exception


def test_sans_cache_comportement_inchange():
    model = FakeModel()
    llm = JsonFallbackModel(model)
    llm.invoke("p")
    llm.invoke("p")
    assert model.calls == 2 and llm.cache is None


def test_messages_langchain_pris_en_charge(tmp_path):
    messages = [SystemMessage(content="règles"), HumanMessage(content="article 1")]
    assert "règles" in prompt_to_text(messages) and "article 1" in prompt_to_text(messages)
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    llm.with_structured_output(Verdict).invoke(messages)
    llm.with_structured_output(Verdict).invoke(messages)
    assert model.calls == 1


def test_ecritures_concurrentes_sures(tmp_path):
    model = FakeModel()
    llm = JsonFallbackModel(model, cache=DiskCache(tmp_path))
    prompts = [f"p{i % 5}" for i in range(40)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda p: llm.invoke(p).content, prompts))
    assert len(results) == 40
    for file in tmp_path.rglob("*.json"):
        assert "value" in json.loads(file.read_text(encoding="utf-8"))
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("failures, stored", [(2, True), (99, False)])
def test_remplacement_refuse_est_retente_sans_laisser_de_tmp(tmp_path, monkeypatch, failures, stored):
    """Simule le refus d'accès de Windows, sur toutes les plateformes."""
    real_replace, calls = os.replace, []

    def flaky(source, target):
        calls.append(1)
        if len(calls) <= failures:
            raise PermissionError(13, "Accès refusé")
        real_replace(source, target)

    monkeypatch.setattr("slrresearch.core.cache.os.replace", flaky)
    monkeypatch.setattr("slrresearch.core.cache.time.sleep", lambda seconds: None)
    cache = DiskCache(tmp_path)
    cache.set(cache.key("p"), "réponse")  # ne lève jamais
    assert cache.get(cache.key("p")) == ("réponse" if stored else None)
    assert not list(tmp_path.rglob("*.tmp"))


def test_composants_live_branchent_le_cache(tmp_path, monkeypatch):
    from slrresearch.pipeline import slr_components as sc

    monkeypatch.setattr(sc, "build_model", lambda settings: FakeModel())
    monkeypatch.setattr(sc, "build_live_retrieval", lambda dense=True, rerank=True: (object(), None))
    with_cache = sc.build_live_components(cache_dir=tmp_path / "llm")
    without = sc.build_live_components()
    assert isinstance(with_cache.model.cache, DiskCache)
    assert with_cache.chunk_size == sc.LIVE_CHUNK_SIZE == 2000 and with_cache.evidence_memory == 6
    assert without.model.cache is None
