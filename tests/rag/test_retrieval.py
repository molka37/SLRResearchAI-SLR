from slrresearch.rag.rag_models import Chunk
from slrresearch.rag.retrieval import analyze, bm25_retrieve, embedding_retrieve, rrf, stem


def chunk(i, text, section=""):
    return Chunk(paper_id="P", chunk_id=f"P_p1_s{i}", page=1, text=text, section=section)


CHUNKS = [
    chunk(1, "The related literature describes maintenance planning in general terms."),
    chunk(2, "Our chatbot reduced the mean time to repair by 25% compared with the control group."),
    chunk(3, "Predictive failures were detected earlier by the generative model."),
]


def test_analyse_retire_mots_vides_fr_en_et_neutralise_les_accents():
    assert analyze("Dans quelle mesure la maintenance prédictive") == [stem("maintenance"), stem("predictive")]
    assert "the" not in analyze("the model of the plant") and "les" not in analyze("les modèles")


def test_racinisation_coherente_pour_les_variantes():
    assert stem("failures") == stem("failure") and stem("reduced") == stem("reduce") == stem("reducing")
    assert stem("planners") == stem("planner") == stem("planning")
    assert stem("2024") == "2024" and stem("cost") == "cost"


def test_bm25_trouve_un_passage_anglais_depuis_une_rq_francaise_par_mots_apparentes():
    result = bm25_retrieve(CHUNKS, ["Les défaillances prédictives sont-elles détectées ?"], k=1)
    assert result[0]["chunk_id"] == "P_p1_s3" and result[0]["retrieval_score"] == 1.0


def test_multi_requete_rrf_combine_la_rq_et_les_termes_anglais():
    french_only = bm25_retrieve(CHUNKS, ["Quel est l'impact sur le temps de réparation ?"], k=3)
    assert all(r["chunk_id"] != "P_p1_s2" for r in french_only)  # aucun mot commun
    fused = bm25_retrieve(CHUNKS, ["Quel est l'impact sur le temps de réparation ?", "mean time to repair MTTR reduction"], k=1)
    assert fused[0]["chunk_id"] == "P_p1_s2"


def test_rrf_ne_depend_que_des_rangs():
    assert rrf([[0, 1], [1, 0]]) == {0: 1 / 61 + 1 / 62, 1: 1 / 62 + 1 / 61}


def test_ponderation_par_section_et_scores_normalises():
    same = [chunk(1, "maintenance cost reduction", "introduction"), chunk(2, "maintenance cost reduction", "results")]
    result = bm25_retrieve(same, ["maintenance cost"], k=2, weights=[0.75, 1.3])
    assert [r["chunk_id"] for r in result] == ["P_p1_s2", "P_p1_s1"] and result[0]["retrieval_score"] == 1.0


def test_embeddings_au_meme_format_normalise():
    class Fake:
        def embed_query(self, text): return [1.0, 0.0]
        def embed_documents(self, texts): return [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]

    result = embedding_retrieve(CHUNKS, "q", Fake(), k=2)
    assert [r["chunk_id"] for r in result] == ["P_p1_s2", "P_p1_s3"] and result[0]["retrieval_score"] == 1.0
    assert embedding_retrieve(CHUNKS, "  ", Fake()) == []
