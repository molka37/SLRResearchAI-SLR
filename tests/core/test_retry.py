from types import SimpleNamespace

import pytest

from slrresearch.core.llm import JsonFallbackModel
from slrresearch.core.retry import call_with_retry, is_transient


class HttpError(Exception):
    def __init__(self, status_code, headers=None):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.response = SimpleNamespace(headers=headers or {})


def flaky(failures, error):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= failures:
            raise error
        return "ok"

    return fn, calls


def test_reessaie_sur_429_puis_reussit():
    fn, calls = flaky(2, HttpError(429))
    sleeps = []
    assert call_with_retry(fn, sleep=sleeps.append) == "ok"
    assert calls["n"] == 3 and len(sleeps) == 2


def test_respecte_retry_after():
    fn, _ = flaky(1, HttpError(429, {"retry-after": "7"}))
    sleeps = []
    call_with_retry(fn, sleep=sleeps.append)
    assert sleeps == [7.0]


def test_backoff_croissant_et_plafonne():
    fn, _ = flaky(4, HttpError(503))
    sleeps = []
    call_with_retry(fn, max_attempts=5, base_delay=1, max_delay=3, sleep=sleeps.append)
    assert len(sleeps) == 4 and max(sleeps) <= 3 and sleeps[1] > sleeps[0] * 0.9


def test_abandonne_apres_max_attempts():
    fn, calls = flaky(99, HttpError(500))
    with pytest.raises(HttpError):
        call_with_retry(fn, max_attempts=3, sleep=lambda _: None)
    assert calls["n"] == 3


def test_ne_reessaie_pas_une_400():
    fn, calls = flaky(99, HttpError(400))
    with pytest.raises(HttpError):
        call_with_retry(fn, sleep=lambda _: None)
    assert calls["n"] == 1
    assert not is_transient(ValueError("x"))


def test_le_modele_enrobe_reessaie_sur_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = {"n": 0}

    class Model:
        def invoke(self, prompt):
            calls["n"] += 1
            if calls["n"] < 3:
                raise HttpError(429)
            return SimpleNamespace(content="réponse")

    assert JsonFallbackModel(Model()).invoke("p").content == "réponse"
    assert calls["n"] == 3


class RateLimitError(Exception):
    """Même nom et même message que l'erreur Groq."""

    status_code = 429


def test_quota_du_jour_epuise_arrete_sans_reessayer():
    from slrresearch.core.retry import QuotaExhausted

    error = RateLimitError("Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): "
                           "Limit 200000, Used 198322. Please try again in 10m26.4s.")
    fn, calls = flaky(5, error)
    sleeps = []
    with pytest.raises(QuotaExhausted) as raised:
        call_with_retry(fn, sleep=sleeps.append)
    assert calls["n"] == 1 and sleeps == []  # aucune attente inutile
    assert "tokens per day" in raised.value.message
    assert not isinstance(raised.value, Exception)  # traverse les `except Exception` d'isolation des étapes


def test_quota_par_minute_reste_reessaye():
    fn, calls = flaky(1, RateLimitError("Rate limit reached on tokens per minute (TPM): Limit 8000"))
    sleeps = []
    assert call_with_retry(fn, sleep=sleeps.append) == "ok"
    assert calls["n"] == 2 and len(sleeps) == 1
