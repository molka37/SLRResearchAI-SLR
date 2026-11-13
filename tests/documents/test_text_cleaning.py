from slrresearch.documents.text_cleaning import blank_garbled_pages, clean_pdf_text, garbled_ratio, match_key
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import chunk_pages, verify_evidence


def test_clean_recolle_les_cesures_de_fin_de_ligne():
    assert clean_pdf_text("title and abstract screen-\ning of cita-\ntions") == "title and abstract screening of citations"


def test_clean_conserve_le_trait_d_union_devant_une_majuscule_et_est_idempotent():
    once = clean_pdf_text("GPT-\nFour and ﬁne\u00a0text\nsuite")
    assert once == "GPT-Four and fine text suite"
    assert clean_pdf_text(once) == once


def test_clean_garde_les_paragraphes():
    assert clean_pdf_text("a\nb\n\nc") == "a b\n\nc"


def test_match_key_ignore_casse_espaces_cesure_et_typographie():
    assert match_key("Zero-shot “LLM” isn’t") == match_key("zero- \nshot \"llm\" isn't")


def test_garbled_ratio_detecte_un_pdf_espace_lettre_par_lettre():
    spaced = "T it l e and abs t rac t s c r e en ing f o r s y s t e m a t i c r e v i e w s w i t h L L M s " * 3
    clean = "Large language models achieve high recall when screening titles and abstracts in reviews " * 4
    assert garbled_ratio(spaced) > 0.2 > garbled_ratio(clean)


def test_blank_garbled_pages_conserve_la_numerotation():
    spaced = "a b c d e f g h i j k l m n o p q r s t u v w x y z a b c d e f"
    pages, bad = blank_garbled_pages(["texte normal " * 20, spaced])
    assert bad == [2] and pages[1] == "" and pages[0].startswith("texte")


def test_citation_coupee_par_une_cesure_est_desormais_verifiee():
    page = "Large language models can reduce the workload of screen-\ning titles and abstracts by more than half."
    chunks = [c.model_dump() for c in chunk_pages("P1", [page], size=1200, overlap=200)]
    proposal = ProposedEvidence(
        answer="réduction de charge",
        supporting_quote="reduce the workload of screening titles and abstracts by more than half.",
        paper_id="P1", chunk_id=chunks[0]["chunk_id"], page=1,
    )
    assert verify_evidence(proposal, chunks).status == "verified"


def test_raison_de_rejet_distingue_citation_absente_et_chunk_mal_recopie():
    chunks = [c.model_dump() for c in chunk_pages("P1", ["Recall reached 0.95 in the pilot study."], size=1200, overlap=200)]
    base = dict(answer="x", paper_id="P1", page=1)
    inconnu = verify_evidence(ProposedEvidence(supporting_quote="Recall reached 0.95", chunk_id="P1_p9_c9", **base), chunks)
    absent = verify_evidence(ProposedEvidence(supporting_quote="Totally invented sentence here", chunk_id="P1_p9_c9", **base), chunks)
    assert inconnu.status == absent.status == "rejected"
    assert "mal recopié" in inconnu.verification_reason
    assert "absente du contexte" in absent.verification_reason
