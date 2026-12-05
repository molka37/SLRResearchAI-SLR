"""Reranking par cross-encoder : la requête et le passage sont lus ENSEMBLE par le modèle.

Un bi-encodeur (embeddings) compare deux vecteurs calculés séparément ; un cross-encoder juge la paire
(requête, passage) et classe bien mieux les quelques meilleurs candidats, mais coûte un passage du modèle
par paire. On ne l'applique donc qu'aux N meilleurs chunks du retrieval. Modèle par défaut :
`BAAI/bge-reranker-v2-m3` (multilingue : RQ française, passage anglais). Scores mis en cache sur disque.
"""

from __future__ import annotations

import sys

import threading

from slrresearch.core.embeddings import INFERENCE_LOCK, load_sentence_model, unique_missing

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, cache=None, model=None, batch_size: int = 8,
                 max_length: int = 512):
        self.model_name = model_name
        self.cache = cache
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = model
        self._lock = threading.Lock()  # preuves en parallèle : un seul chargement (inférence : INFERENCE_LOCK)

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = load_sentence_model(self.model_name, cross_encoder=True)
                self._model.max_length = self.max_length
        return self._model

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        """Score de pertinence de chaque texte pour la requête (logit brut : plus grand = plus pertinent)."""
        if not texts:
            return []
        keys = [f"{self.model_name}\x1f{query}\x1f{t}" for t in texts]
        keys = [self.cache.key(k) for k in keys] if self.cache else keys
        found = {k: v[0] for k, v in self.cache.get_many(keys).items()} if self.cache else {}
        missing = unique_missing(keys, found)
        if missing:
            try:  # logit brut (sans sigmoïde) : mieux étalé pour départager les candidats
                import torch
                options = {"activation_fn": torch.nn.Identity()}
            except ImportError:
                options = {}
            model = self.model
            with INFERENCE_LOCK:
                scores = model.predict([(query, texts[i]) for i in missing], batch_size=self.batch_size,
                                       show_progress_bar=False, **options)
            fresh = {keys[i]: float(score) for i, score in zip(missing, scores)}
            if self.cache:
                self.cache.set_many({k: [v] for k, v in fresh.items()})
            found.update(fresh)
        return [found[key] for key in keys]


def build_reranker(model_name: str = DEFAULT_RERANKER_MODEL, cache_dir=None):
    """Reranker si le modèle est disponible localement, sinon None (le retrieval reste sans reranking)."""
    from slrresearch.core.embeddings import model_available
    from slrresearch.core.vector_cache import VectorCache

    if (reason := model_available(model_name)) is not None:
        print(f"[reranker] modèle {model_name} indisponible ({reason}) : pas de reranking", file=sys.stderr)
        return None
    cache = VectorCache(cache_dir, model_name) if cache_dir else None
    return CrossEncoderReranker(model_name, cache=cache)
