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
