"""Nouvelles tentatives avec backoff exponentiel pour les appels LLM (Groq : 429, 5xx, timeouts)."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")

_TRANSIENT_NAMES = {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError",
                    "TimeoutException", "ConnectError", "ReadTimeout", "ConnectTimeout"}


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def is_transient(exc: BaseException) -> bool:
    """Vrai pour une erreur qui a une chance de passer au 2e essai (quota, panne, réseau).

    Une 400 (ex. tool_use_failed) n'est PAS transitoire : elle est gérée par le repli JSON.
    """
    code = _status_code(exc)
    if code is not None:
        return code in (408, 409, 429) or code >= 500
    return type(exc).__name__ in _TRANSIENT_NAMES


def _retry_after(exc: BaseException) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        return float(headers["retry-after"]) if headers and "retry-after" in headers else None
    except (TypeError, ValueError):
        return None


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Appelle `fn` ; réessaie sur erreur transitoire (backoff exponentiel + jitter, Retry-After respecté)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - on re-lève tout ce qui n'est pas transitoire
            if not is_transient(exc) or attempt == max_attempts:
                raise
            delay = _retry_after(exc)
            if delay is None:
                delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * random.uniform(0.75, 1.25)
            delay = min(delay, max_delay)
            logger.warning("LLM %s (essai %d/%d) : nouvel essai dans %.1fs", type(exc).__name__, attempt, max_attempts, delay)
            sleep(delay)
    raise RuntimeError("inatteignable")  # pragma: no cover
