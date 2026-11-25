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
