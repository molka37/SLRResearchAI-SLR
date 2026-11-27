"""Retrieval lexical du RAG : BM25 + fusion de plusieurs requêtes (Reciprocal Rank Fusion).

Pourquoi pas le TF-IDF du TD05 :
- les mots vides (« the », « of », « de », « la ») n'étaient pas retirés et pesaient dans le cosinus ;
- aucune racinisation : « failures » ne retrouvait pas « failure » ;
- une seule requête : la RQ, souvent en français face à un corpus anglais (0 réponse retrouvée dans les
  textes intégraux sur le run live du 25/11/2026).

Ici : accents neutralisés (« prédictive » → « predictive », les mots apparentés FR/EN se retrouvent),
mots vides français ET anglais retirés, racinisation légère identique pour la requête et le texte, BM25
(meilleure pondération que le cosinus TF-IDF sur des passages de longueurs inégales), puis fusion des
classements de plusieurs requêtes (RQ dans sa langue, termes anglais du plan, requêtes des facettes) par
RRF, qui ne dépend que des rangs : pas besoin de rendre les scores comparables.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

RRF_K = 60  # constante usuelle de la Reciprocal Rank Fusion
BM25_K1 = 1.5
BM25_B = 0.75

_TOKEN = re.compile(r"[a-z0-9]{2,}")

STOPWORDS = frozenset(
    # anglais
    "a an and are as at be been being both but by can could did do does doing done each for from had has have "
    "having how however i if in into is it its itself may might more most much must no nor not of on or other "
    "our ours out over own same shall should so some such than that the their theirs them then there these they "
    "this those through thus to too under until up upon very via was we were what when where whether which while "
    "who whom why will with within without would yet also using used use based between among across about "
    # français
    "au aux avec ce ces cet cette comme comment dans de des du elle elles en est et eux il ils je la le les leur "
    "leurs lui mais me meme mes moi mon ne nos notre nous ou par pas peut peuvent plus pour quel quelle quelles "
    "quels qu que qui quoi sa sans se ses son sont sur ta te tes toi ton tu un une vos votre vous mesure dans "
    "dont lors afin ainsi entre etre ont sont fait".split()
)

_SUFFIXES = ("ational", "ization", "ations", "ation", "ments", "ment", "ities", "ity", "ings", "ing", "ies", "ied",
             "ers", "er", "ed", "s")


def fold(text: str) -> str:
    """Minuscules sans accents : « Prédictive » → « predictive »."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@lru_cache(maxsize=100_000)
def stem(token: str) -> str:
    """Racinisation légère et déterministe (la même pour la requête et les passages).

    Elle n'a pas besoin d'être linguistiquement juste, seulement cohérente : « failures », « failure »
    et « failed » donnent la même racine. Les mots courts et les nombres sont laissés tels quels.
    """
    if len(token) <= 4 or token.isdigit():
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            if suffix in {"ies", "ied"}:
                token = token[: -len(suffix)] + "y"
            elif not (suffix == "s" and token.endswith(("ss", "us", "is"))):
                token = token[: -len(suffix)]
            break
    # « reduce » / « reduced », « failure » / « failures » : le « e » final est retiré après le suffixe.
    return token[:-1] if token.endswith("e") and len(token) > 4 else token


def analyze(text: str) -> list[str]:
    """Texte → termes indexés : accents neutralisés, mots vides retirés, racinisation."""
    return [stem(token) for token in _TOKEN.findall(fold(text)) if token not in STOPWORDS]


class BM25Index:
    """Index BM25 d'une liste de passages (un document, quelques dizaines de chunks)."""

    def __init__(self, texts: list[str], k1: float = BM25_K1, b: float = BM25_B):
        self.terms = [Counter(analyze(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.terms]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        frequency = Counter(term for counts in self.terms for term in counts)
        n = len(texts)
        # IDF « + 1 » (variante Lucene) : jamais négatif, même pour un terme présent partout.
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        query_terms = set(analyze(query))
        results = []
        for counts, length in zip(self.terms, self.lengths):
            score = 0.0
            for term in query_terms & counts.keys():
                tf = counts[term]
                norm = self.k1 * (1 - self.b + self.b * length / (self.average or 1))
                score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            results.append(score)
        return results


def ranking(scores: list[float]) -> list[int]:
    """Indices des passages par score décroissant ; les passages à score nul sont exclus."""
    return [i for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)) if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion : score(d) = Σ 1 / (k + rang de d dans chaque classement)."""
    fused: dict[int, float] = {}
    for order in rankings:
        for rank, index in enumerate(order, 1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank)
    return fused


def top_results(chunks: list, scores: dict[int, float], k: int, weights: list[float] | None = None) -> list[dict]:
    """Top-k au format des retrievers du TD05 (`retrieval_score` ramené à [0, 1], 1 = meilleur passage).

    La normalisation rend comparables les sorties de deux outils différents quand l'agent les fusionne
    (`merge_candidates` trie sur ce score)."""
    if weights is not None:
        scores = {i: s * weights[i] for i, s in scores.items()}
    best = max(scores.values(), default=0.0)
    if best <= 0:
        return []
    order = sorted(scores, key=lambda i: (-scores[i], i))[:k]
    return [{**chunks[i].model_dump(), "retrieval_score": round(scores[i] / best, 6)} for i in order]


def bm25_retrieve(chunks: list, queries: list[str], k: int = 3, weights: list[float] | None = None) -> list[dict]:
    """BM25 sur chaque requête non vide, classements fusionnés par RRF (une seule requête : son classement)."""
    queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
    if not chunks or not queries:
        return []
    index = BM25Index([chunk.text for chunk in chunks])
    return top_results(chunks, rrf([ranking(index.scores(q)) for q in queries]), k, weights)


def embedding_retrieve(chunks: list, query: str, embeddings, k: int = 3, weights: list[float] | None = None) -> list[dict]:
    """Similarité cosinus avec les embeddings injectés, au même format normalisé que `bm25_retrieve`."""
    if not chunks or not query.strip():
        return []
    query_vector = embeddings.embed_query(query)
    vectors = embeddings.embed_documents([chunk.text for chunk in chunks])

    def cosine(left, right):
        dot = sum(a * b for a, b in zip(left, right))
        norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
        return dot / norm if norm else 0.0

    return top_results(chunks, {i: cosine(query_vector, v) for i, v in enumerate(vectors)}, k, weights)
