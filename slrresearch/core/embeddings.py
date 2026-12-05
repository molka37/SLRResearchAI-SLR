"""Embeddings locaux, en mémoire : aucun service externe, aucune clé, aucun modèle à télécharger.

Sac de mots haché (« hashing trick ») normalisé. Avec `bigrams=True`, les paires de mots voisins
sont aussi indexées, ce qui départage mieux des passages qui partagent le même vocabulaire.

Limite assumée : c'est une similarité *lexicale*. Elle retrouve les passages qui emploient les
mêmes mots que la question, pas ceux qui disent la même chose avec d'autres mots. Chaque preuve est
de toute façon vérifiée mot pour mot dans la source avant d'être acceptée.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from functools import lru_cache

_TOKEN = re.compile(r"[a-zA-ZÀ-ÿ0-9]{2,}")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


@lru_cache(maxsize=200_000)
def _bucket(token: str, dim: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % dim


class HashingEmbeddings:
    def __init__(self, dim: int = 128, *, bigrams: bool = False):
        self.dim = dim
        self.bigrams = bigrams

    def _vector(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = list(tokens)
        if self.bigrams:
            features += [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dim
        for feature in features:
            vector[_bucket(feature, self.dim)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


def build_local_embeddings() -> HashingEmbeddings:
    return HashingEmbeddings(dim=2048, bigrams=True)


# ---------------------------------------------------------------------------
# Embeddings denses multilingues (lot 2)
# ---------------------------------------------------------------------------

DEFAULT_DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def load_sentence_model(model_name: str, *, cross_encoder: bool = False, allow_download: bool = False):
    """Charge un modèle sentence-transformers depuis le cache Hugging Face local.

    Par défaut, AUCUN téléchargement (`local_files_only`) : un modèle de plusieurs centaines de Mo ne doit
    pas être récupéré en silence pendant un run. `allow_download=True` (ou SLR_ALLOW_MODEL_DOWNLOAD=1) l'autorise.
    Lève ImportError si sentence-transformers n'est pas installé, OSError si le modèle est absent du cache.
    """
    import os

    from sentence_transformers import CrossEncoder, SentenceTransformer

    allow_download = allow_download or os.getenv("SLR_ALLOW_MODEL_DOWNLOAD") == "1"
    cls = CrossEncoder if cross_encoder else SentenceTransformer
    model = cls(model_name, device="cpu", local_files_only=not allow_download)
    use_all_cores()
    return model


# Un SEUL verrou d'inférence pour tous les modèles locaux (encodeur dense ET cross-encoder). Avec un verrou
# par modèle, les deux tournaient en même temps (preuves en parallèle) et se disputaient les cœurs : sur le
# run live du 05/12/2026, 340 s à froid contre ~290 s estimées en séquentiel. Chaque inférence prend
# désormais tout le CPU, l'une après l'autre (`scripts/profile_rag.py`, docs/AMELIORATION_RAG.md).
INFERENCE_LOCK = threading.Lock()


def use_all_cores() -> None:
    """PyTorch n'utilise par défaut que les cœurs physiques (4 sur 8 ici) ; les threads logiques font gagner
    ~1,4× au reranker et ~1,25× à l'encodeur, pour des sorties identiques à 1e-6 près (`SLR_TORCH_THREADS`)."""
    import os

    try:
        import torch
    except ImportError:
        return
    wanted = int(os.getenv("SLR_TORCH_THREADS") or os.cpu_count() or 1)
    if torch.get_num_threads() != wanted:
        torch.set_num_threads(wanted)


def unique_missing(keys: list[str], found: dict) -> list[int]:
    """Indices des clés absentes du cache, chacune UNE fois : les chunks se chevauchent, une même phrase
    revient dans deux chunks voisins (1 594 phrases à encoder pour 1 404 distinctes sur le run du 05/12)."""
    first: dict[str, int] = {}
    for i, key in enumerate(keys):
        if key not in found:
            first.setdefault(key, i)
    return list(first.values())


class DenseEmbeddings:
    """Embeddings denses (sentence-transformers) : rapprochent une RQ française d'un passage anglais.

    Même interface que `HashingEmbeddings` (`embed_query`, `embed_documents`). Vecteurs normalisés (le
    cosinus est un produit scalaire) et mis en cache sur disque (`VectorCache`) : un texte n'est encodé
    qu'une fois, toutes RQ et tous runs confondus. Le modèle n'est chargé qu'au premier encodage.
    """

    dense = True

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL, cache=None, batch_size: int = 16, model=None):
        self.model_name = model_name
        self.cache = cache
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()  # preuves en parallèle : un seul chargement (inférence : INFERENCE_LOCK)

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = load_sentence_model(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        keys = [f"{self.model_name}\x1f{t}" for t in texts]
        keys = [self.cache.key(k) for k in keys] if self.cache else keys
        found = self.cache.get_many(keys) if self.cache else {}
        missing = unique_missing(keys, found)
        if missing:
            model = self.model
            with INFERENCE_LOCK:
                vectors = model.encode([texts[i] for i in missing], batch_size=self.batch_size,
                                       normalize_embeddings=True, show_progress_bar=False)
            fresh = {keys[i]: [float(x) for x in vector] for i, vector in zip(missing, vectors)}
            if self.cache:
                self.cache.set_many(fresh)
            found.update(fresh)
        return [found[key] for key in keys]

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts)) if texts else []


def model_available(model_name: str) -> str | None:
    """None si sentence-transformers est installé et le modèle présent dans le cache local, sinon la raison.

    Vérification sans charger le modèle (quelques ms) : le chargement réel n'a lieu qu'au premier encodage."""
    import importlib.util
    import os

    if importlib.util.find_spec("sentence_transformers") is None:
        return "sentence-transformers non installé (pip install -r requirements-dense.txt)"
    if os.getenv("SLR_ALLOW_MODEL_DOWNLOAD") == "1":
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    if not isinstance(try_to_load_from_cache(model_name, "config.json"), str):
        return f"modèle absent du cache Hugging Face local (SLR_ALLOW_MODEL_DOWNLOAD=1 pour le télécharger)"
    return None


def build_dense_embeddings(model_name: str = DEFAULT_DENSE_MODEL, cache_dir=None):
    """Embeddings denses si le modèle est disponible localement, sinon le hachage lexical (avec un message)."""
    import sys

    from slrresearch.core.vector_cache import VectorCache

    if (reason := model_available(model_name)) is not None:
        print(f"[embeddings] modèle dense {model_name} indisponible ({reason}) : hachage lexical utilisé", file=sys.stderr)
        return build_local_embeddings()
    cache = VectorCache(cache_dir, model_name) if cache_dir else None
    return DenseEmbeddings(model_name, cache=cache)
