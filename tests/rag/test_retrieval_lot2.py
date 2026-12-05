"""Lot 2 : recherche hybride, reranking, MMR et cache des vecteurs (faux modèles : aucun téléchargement)."""

from slrresearch.core.embeddings import DenseEmbeddings
from slrresearch.core.reranker import CrossEncoderReranker
from slrresearch.core.vector_cache import VectorCache
from slrresearch.rag.rag_models import Chunk
from slrresearch.rag.retrieval import RetrievalConfig, configured_retrieve, mmr_select

TOPICS = {"repair": [1.0, 0.0, 0.0], "cost": [0.0, 1.0, 0.0], "weather": [0.0, 0.0, 1.0]}


class FakeEncoder:
    """Vecteur = sujet détecté par mot-clé ; compte les textes encodés."""

    def __init__(self):
        self.encoded = []

    def encode(self, texts, **_):
        self.encoded += list(texts)
        out = []
        for text in texts:
            low = text.lower()
            key = ("repair" if any(w in low for w in ("repair", "réparation", "mttr")) else
                   "cost" if any(w in low for w in ("cost", "coût")) else "weather")
            out.append(TOPICS[key])
        return out


def chunk(i, text, section=""):
    return Chunk(paper_id="P", chunk_id=f"P_p1_s{i}", page=1, text=text, section=section)


CHUNKS = [
    chunk(1, "The weather in Vienna was mild during the study period."),
    chunk(2, "The chatbot reduced MTTR by 25% compared with the control group."),
    chunk(3, "Maintenance costs fell by 8.6% with the optimised plan."),
]


def test_hybride_retrouve_par_le_sens_ce_que_bm25_rate():
    embeddings = DenseEmbeddings("fake", model=FakeEncoder())
    question = "Quel effet sur le temps de réparation ?"  # aucun mot commun avec le passage anglais
    lexical = configured_retrieve(CHUNKS, [question], 1, embeddings=embeddings, config=RetrievalConfig())
    hybrid = configured_retrieve(CHUNKS, [question], 1, embeddings=embeddings, config=RetrievalConfig(hybrid=True))
    assert not lexical or lexical[0]["chunk_id"] != "P_p1_s2"
    assert hybrid[0]["chunk_id"] == "P_p1_s2" and hybrid[0]["retrieval_score"] == 1.0


def test_poids_de_section_a_force_reglable():
    same = [chunk(1, "maintenance cost reduction plan", "introduction"), chunk(2, "maintenance cost reduction", "results")]
    weights = [0.75, 1.3]
    strong = configured_retrieve(same, ["maintenance cost reduction plan"], 2, embeddings=None,
                                 config=RetrievalConfig(), weights=weights)
    off = configured_retrieve(same, ["maintenance cost reduction plan"], 2, embeddings=None,
                              config=RetrievalConfig(section_strength=0.0), weights=weights)
    assert strong[0]["chunk_id"] == "P_p1_s2" and off[0]["chunk_id"] == "P_p1_s1"


def test_reranker_decide_de_l_ordre_des_meilleurs_candidats():
    calls = []

    def reranker(query, texts):
        calls.append((query, len(texts)))
        return [5.0 if "8.6%" in t else -5.0 for t in texts]

    config = RetrievalConfig(reranker=reranker, rerank_pool=3)
    result = configured_retrieve(CHUNKS, ["chatbot MTTR maintenance costs"], 2, embeddings=None, config=config,
                                 rerank_query="Quel impact économique ?")
    assert result[0]["chunk_id"] == "P_p1_s3" and calls == [("Quel impact économique ?", 2)]


def test_mmr_evite_les_doublons():
    vectors = [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]
    relevance = {0: 1.0, 1: 0.95, 2: 0.6}
    assert mmr_select([0, 1, 2], relevance, vectors, 2, lam=1.0) == [0, 1]  # pertinence seule
    assert mmr_select([0, 1, 2], relevance, vectors, 2, lam=0.5) == [0, 2]  # le quasi-doublon cède la place


def test_cache_des_vecteurs_un_texte_encode_une_seule_fois(tmp_path):
    encoder = FakeEncoder()
    embeddings = DenseEmbeddings("fake", cache=VectorCache(tmp_path, "fake"), model=encoder)
    first = embeddings.embed_documents(["cost of repair", "sunny weather"])
    again = DenseEmbeddings("fake", cache=VectorCache(tmp_path, "fake"), model=encoder).embed_documents(["sunny weather"])
    assert again == [first[1]] and encoder.encoded == ["cost of repair", "sunny weather"]


def test_reranker_met_les_scores_en_cache(tmp_path):
    class FakeCross:
        def __init__(self):
            self.pairs = []

        def predict(self, pairs, **_):
            self.pairs += pairs
            return [float(len(text)) for _, text in pairs]

    model = FakeCross()
    reranker = CrossEncoderReranker("fake", cache=VectorCache(tmp_path, "fake-rr"), model=model)
    assert reranker("q", ["ab", "abcd"]) == [2.0, 4.0]
    assert reranker("q", ["abcd"]) == [4.0] and len(model.pairs) == 2


def test_configuration_live_repli_sans_modele(monkeypatch):
    """Sans modèle dense local, le live revient au BM25 (hachage), sans MMR, poids de section adouci."""
    from slrresearch.core import embeddings as emb
    from slrresearch.pipeline.slr_components import LIVE_SECTION_STRENGTH, build_live_retrieval

    monkeypatch.setattr(emb, "model_available", lambda name: "absent (test)")
    vectors, config = build_live_retrieval(dense=True, rerank=True, cache_dir=None)
    assert not getattr(vectors, "dense", False)
    assert not config.hybrid and config.mmr_lambda is None and config.section_strength == LIVE_SECTION_STRENGTH
    assert config.reranker is None  # reranking demandé, mais modèle absent : la chaîne s'en passe


def test_cache_sqlite_ouvert_seulement_au_premier_acces(tmp_path):
    cache = VectorCache(tmp_path / "sub", "m")
    assert not (tmp_path / "sub").exists()
    cache.set_many({"k": [1.0, 2.0]})
    assert cache.get_many(["k", "absent"]) == {"k": [1.0, 2.0]} and cache.path.exists()
    cache.close()


def test_reranker_ne_note_jamais_plus_que_son_pool():
    """Corrige la lenteur du banc : demander tout le document (k = 40) ne doit pas reranker 40 chunks."""
    many = [chunk(i, f"maintenance plan number {i} with cost data") for i in range(1, 41)]
    seen = []

    def reranker(query, texts):
        seen.append(len(texts))
        return [0.0] * len(texts)

    result = configured_retrieve(many, ["maintenance cost"], 40, embeddings=None,
                                 config=RetrievalConfig(reranker=reranker, rerank_pool=5))
    assert seen == [5] and len(result) == 40


# ---------------------------------------------------------------------------
# Temps d'exécution du RAG : optimisations sans effet sur les résultats
# ---------------------------------------------------------------------------


def test_phrase_repetee_encodee_une_seule_fois(tmp_path):
    """Les chunks se chevauchent : une même phrase revient dans un appel ; elle n'est encodée qu'une fois."""
    encoder = FakeEncoder()
    embeddings = DenseEmbeddings("fake", cache=VectorCache(tmp_path, "fake"), model=encoder)
    vectors = embeddings.embed_documents(["cost of repair", "sunny weather", "cost of repair"])
    assert encoder.encoded == ["cost of repair", "sunny weather"] and vectors[0] == vectors[2]


def test_paire_repetee_notee_une_seule_fois():
    class FakeCross:
        def __init__(self):
            self.pairs = []

        def predict(self, pairs, **_):
            self.pairs += pairs
            return [float(len(text)) for _, text in pairs]

    model = FakeCross()
    assert CrossEncoderReranker("fake", model=model)("q", ["ab", "ab", "abcd"]) == [2.0, 2.0, 4.0]
    assert len(model.pairs) == 2


def test_pas_de_reranking_pour_un_seul_candidat():
    """Résumé seul (1 chunk) : rien à reclasser, le résultat est celui sans reranker."""
    calls = []

    def reranker(query, texts):
        calls.append(texts)
        return [0.0] * len(texts)

    one = [CHUNKS[1]]
    with_rr = configured_retrieve(one, ["chatbot MTTR"], 3, embeddings=None, config=RetrievalConfig(reranker=reranker))
    without = configured_retrieve(one, ["chatbot MTTR"], 3, embeddings=None, config=RetrievalConfig())
    assert with_rr == without and calls == []


def test_prechauffage_remplit_le_cache_utilise_par_les_preuves(tmp_path):
    """Les phrases encodées pendant les téléchargements sont exactement celles que la recherche dense demande."""
    from slrresearch.pipeline.stages.evidence import document_chunks, evidence_tools, prewarm_dense_cache
    from slrresearch.rag.rag_artifacts import SourceDocument

    pages = ["The chatbot reduced MTTR by 25% compared with the control group. Maintenance costs fell by 8.6%. "
             "The weather in Vienna was mild during the study period."]
    encoder = FakeEncoder()
    embeddings = DenseEmbeddings("fake", cache=VectorCache(tmp_path, "fake"), model=encoder)
    config = RetrievalConfig(hybrid=True)
    assert prewarm_dense_cache(embeddings, config, "P", pages) > 0
    warmed = len(encoder.encoded)
    chunks = document_chunks(SourceDocument(paper_id="P", title="t", pages=pages))
    evidence_tools(embeddings, retrieval=config)["lexical"](chunks, "repair time", 2)
    assert encoder.encoded[warmed:] == ["repair time"]  # seule la requête reste à encoder
    assert prewarm_dense_cache(embeddings, RetrievalConfig(), "P", pages) == 0  # sans hybride : rien


def test_documents_prechauffe_chaque_texte_obtenu(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from slrresearch.pipeline import slr_pipeline

    seen = []
    monkeypatch.setattr(slr_pipeline, "prewarm_dense_cache", lambda emb, ret, pid, pages, *a: seen.append(pid) or 1)
    fetcher = lambda paper: ["text"] if paper.id == "A" else None  # noqa: E731
    with ThreadPoolExecutor(max_workers=1) as pool:
        wrapped = slr_pipeline.prewarming_fetcher(fetcher, SimpleNamespace(embeddings=None, retrieval=None,
                                                                            chunk_size=10, chunk_overlap=0), pool)
        assert wrapped(SimpleNamespace(id="A")) == ["text"] and wrapped(SimpleNamespace(id="B")) is None
    assert seen == ["A"]
