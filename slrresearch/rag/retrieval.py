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


# ---------------------------------------------------------------------------
# Lot 2 : recherche dense, hybride, reranking, diversité
# ---------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402
from typing import Callable  # noqa: E402

Reranker = Callable[[str, list[str]], list[float]]


@dataclass(frozen=True)
class RetrievalConfig:
    """Stratégie de retrieval du RAG (injectée ; tout désactivé = comportement du lot 1).

    - `hybrid` : la 1re recherche fusionne (RRF) les classements BM25 ET denses de toutes les requêtes ;
    - `reranker` : cross-encoder appliqué aux `rerank_pool` meilleurs candidats ;
    - `mmr_lambda` : sélection finale par Maximal Marginal Relevance (pertinence vs redondance, car des
      fenêtres de phrases qui se chevauchent sont presque identiques). None = pas de MMR.
    """

    hybrid: bool = False
    # Requêtes données au modèle dense : « question » = la seule requête de l'agent (phrase en langage naturel),
    # « all » = aussi les requêtes complémentaires (listes de termes du plan, que BM25 exploite mieux).
    dense_queries: str = "question"
    reranker: Reranker | None = None
    rerank_pool: int = 12
    mmr_lambda: float | None = None
    # Force du poids de section : poids ** section_strength. Les scores RRF sont très resserrés (1/61 au rang 1,
    # 1/80 au rang 20) : à pleine force (1.0, lot 1), un poids de 1,3 contre 0,75 écrase le classement lui-même.
    section_strength: float = 1.0
    dense_sentence_level: bool = True  # max-sim sur les phrases du chunk (le modèle tronque à 128 tokens)

    @property
    def label(self) -> str:
        parts = [("hybride" + ("" if self.dense_queries == "question" else "-toutes-requêtes")) if self.hybrid else "bm25"]
        if self.reranker is not None:
            parts.append(f"rerank@{self.rerank_pool}")
        if self.mmr_lambda is not None:
            parts.append(f"mmr{self.mmr_lambda}")
        if self.hybrid and not self.dense_sentence_level:
            parts.append("dense-par-chunk")
        if self.section_strength != 1.0:
            parts.append(f"sections×{self.section_strength}")
        return "+".join(parts)


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def chunk_sentence_groups(chunks: list) -> list[list[str]]:
    """Phrases de chaque chunk telles que le modèle dense les encode (max-sim). Partagé avec le préchauffage
    du cache (`prewarm_dense_cache`) : mêmes textes, donc mêmes clés de cache."""
    from slrresearch.rag.sentence_extractor import split_sentences

    return [split_sentences(chunk.text) or [chunk.text] for chunk in chunks]


def dense_rankings(chunks: list, queries: list[str], embeddings,
                   sentence_level: bool = True) -> tuple[list[list[int]], list[list[float]]]:
    """Classement dense pour chaque requête, et vecteurs des chunks (réutilisés par la MMR).

    `sentence_level` (défaut) : chaque PHRASE du chunk est encodée et le chunk reçoit la meilleure similarité
    (max-sim). Un modèle de phrases comme paraphrase-multilingual-mpnet tronque à 128 tokens : un chunk de
    ~250 tokens encodé d'un bloc n'était lu qu'à moitié. Le vecteur du chunk (MMR) est la moyenne de ses phrases.
    """
    if sentence_level:
        sentences = chunk_sentence_groups(chunks)
        flat = [s for group in sentences for s in group]
        encoded = embeddings.embed_documents(flat)
        groups, start = [], 0
        for group in sentences:
            groups.append(encoded[start:start + len(group)])
            start += len(group)
        vectors = [[sum(values) / len(group) for values in zip(*group)] for group in groups]
    else:
        vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
        groups = [[v] for v in vectors]
    rankings = []
    for query in queries:
        q = embeddings.embed_query(query)
        scores = [max(_cosine(q, v) for v in group) for group in groups]
        rankings.append(sorted(range(len(chunks)), key=lambda i: (-scores[i], i)))
    return rankings, vectors


def mmr_select(order: list[int], relevance: dict[int, float], vectors: list[list[float]], k: int,
               lam: float) -> list[int]:
    """Maximal Marginal Relevance : à chaque pas, le candidat qui maximise
    λ·pertinence − (1−λ)·similarité maximale avec ceux déjà choisis (pertinence ramenée à [0, 1])."""
    if not order:
        return []
    best = max(relevance[i] for i in order) or 1.0
    low = min(relevance[i] for i in order)
    span = (best - low) or 1.0
    norm = {i: (relevance[i] - low) / span for i in order}
    chosen = [order[0]]
    pool = list(order[1:])
    while pool and len(chosen) < k:
        pick = max(pool, key=lambda i: lam * norm[i] - (1 - lam) * max(_cosine(vectors[i], vectors[j]) for j in chosen))
        chosen.append(pick)
        pool.remove(pick)
    return chosen


def configured_retrieve(chunks: list, queries: list[str], k: int, *, embeddings, config: RetrievalConfig,
                        weights: list[float] | None = None, rerank_query: str | None = None,
                        use_bm25: bool = True, use_dense: bool | None = None) -> list[dict]:
    """Retrieval complet : classements (BM25 et/ou denses) → RRF × poids de section → reranking → MMR → top-k.

    `use_dense` vaut par défaut `config.hybrid`. Le score renvoyé reste dans [0, 1] (1 = premier).
    """
    queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
    if not chunks or not queries:
        return []
    use_dense = config.hybrid if use_dense is None else use_dense
    rankings: list[list[int]] = []
    vectors = None
    if use_bm25:
        index = BM25Index([chunk.text for chunk in chunks])
        rankings += [ranking(index.scores(q)) for q in queries]
    if use_dense:
        dense_queries = queries if config.dense_queries == "all" else queries[:1]
        dense, vectors = dense_rankings(chunks, dense_queries, embeddings, config.dense_sentence_level)
        rankings += dense
    fused = rrf(rankings)
    if weights is not None:
        weights = [w ** config.section_strength for w in weights]
        fused = {i: s * weights[i] for i, s in fused.items()}
    order = sorted(fused, key=lambda i: (-fused[i], i))
    if not order:
        return []
    if config.reranker is not None and len(order) > 1:
        # Un seul candidat (résumé seul : 1 chunk) : rien à reclasser, le score normalisé vaut 1 dans les deux cas.
        # Jamais plus de `rerank_pool` paires, même si l'appelant demande plus de résultats (k = tout le
        # document dans le banc) : les suivants gardent l'ordre de la fusion, sous les candidats rerankés.
        pool = order[: config.rerank_pool]
        scores = config.reranker(rerank_query or queries[0], [chunks[i].text for i in pool])
        # Le cross-encoder décide de l'ordre ; le poids de section reste un départage multiplicatif doux.
        rerank = {i: 1 / (1 + math.exp(-s)) * (weights[i] if weights else 1.0) for i, s in zip(pool, scores)}
        order = sorted(pool, key=lambda i: (-rerank[i], i)) + order[len(pool):]
        fused = {**fused, **{i: 1.0 + rerank[i] for i in pool}}  # les candidats rerankés passent devant
    if config.mmr_lambda is not None and len(order) > k:
        if vectors is None:
            vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
        pool = order[: max(3 * k, k + 2)]
        chosen = mmr_select(pool, fused, vectors, k, config.mmr_lambda)
        order = chosen + [i for i in order if i not in chosen]
    top = order[:k]
    best = max(fused[i] for i in top) or 1.0
    return [{**chunks[i].model_dump(), "retrieval_score": round(max(fused[i], 0.0) / best, 6)} for i in top]
