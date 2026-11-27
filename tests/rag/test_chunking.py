import pytest

from slrresearch.documents.text_cleaning import match_key
from slrresearch.rag.chunking import chunk_sentences, heading_section, page_sentences, section_weights
from slrresearch.rag.rag_pipeline import build_context, chunk_pages
from slrresearch.rag.sentence_extractor import candidate_sentences, split_sentences

LONG = " ".join(
    f"Sentence number {i} reports that the maintenance chatbot reduced repair time in scenario {i} of the study."
    for i in range(1, 30)
)


def test_aucune_phrase_coupee_et_chaque_phrase_proposable():
    chunks = chunk_sentences("P", [LONG], max_chars=400, overlap_chars=100)
    assert all(len(c.text) <= 400 for c in chunks) and all("_s" in c.chunk_id for c in chunks)
    texts = [match_key(c.text) for c in chunks]
    sentences = split_sentences(LONG)
    assert all(any(match_key(s) in t for t in texts) for s in sentences)
    proposed = {c.text for c in candidate_sentences(build_context([c.model_dump() for c in chunks]), limit=10**6)}
    assert set(sentences) <= proposed


def test_l_ancien_decoupage_perdait_des_phrases():
    old = [c.model_dump() for c in chunk_pages("P", [LONG], size=400, overlap=100)]
    proposed = {c.text for c in candidate_sentences(build_context(old), limit=10**6)}
    assert not set(split_sentences(LONG)) <= proposed


def test_chevauchement_d_au_moins_une_phrase():
    chunks = chunk_sentences("P", [LONG], max_chars=400, overlap_chars=100)
    first, second = split_sentences(chunks[0].text), split_sentences(chunks[1].text)
    assert first[-1] == second[0]


def test_phrase_coupee_par_un_saut_de_page_recollee_sur_sa_page_de_depart():
    pages = ["The model reduced downtime by twenty", "percent in every plant we observed. Next sentence here."]
    sentences = page_sentences(pages)
    assert sentences[0][-1] == "The model reduced downtime by twenty percent in every plant we observed."
    chunks = chunk_sentences("P", pages)
    assert chunks[0].page == 1 and "twenty percent" in chunks[0].text


def test_titres_de_section_detectes_sans_faux_positif():
    assert heading_section("4 Results The model reached an accuracy of 0.91.") == "results"
    assert heading_section("INTRODUCTION The industrial landscape is changing.") == "introduction"
    assert heading_section("Evaluation of the chatbot The evaluation is based on two tasks.", previous="4.3.") == "results"
    assert heading_section("Results were similar across datasets.") is None
    assert heading_section("Evaluation should combine several measures.") is None


def test_section_portee_par_les_chunks_et_jamais_melangee():
    page = ("1 Introduction Prior work used static models. It was limited. "
            "2 Results Our chatbot reduced MTTR by 25%. Users were satisfied. "
            "3 A Framework For Adoption This section is new.")
    chunks = chunk_sentences("P", [page])
    assert [c.section for c in chunks] == ["introduction", "results", ""]
    assert section_weights(chunks) == [0.75, 1.3, 1.0]


def test_parametres_invalides():
    with pytest.raises(ValueError):
        chunk_sentences("P", ["x"], max_chars=100, overlap_chars=100)
