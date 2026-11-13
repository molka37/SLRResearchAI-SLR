from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_context, chunk_pages, verify_evidence
from slrresearch.rag.sentence_extractor import (
    SentencePick, build_sentence_extractor, candidate_sentences, split_sentences,
)

PAGE = (
    "Large language models were evaluated on three review datasets in this study. "
    "Sensitivity reached 0.97 and specificity was 0.41 according to Smith et al. 2023 in the pilot. "
    "See Fig. 2 for the full comparison of every configuration that we tested here. "
    "Costs were lower than those of the baseline models by a wide margin overall."
)


class FakeStructured:
    def __init__(self, pick):
        self.pick, self.prompt = pick, None

    def invoke(self, prompt):
        self.prompt = prompt
        if isinstance(self.pick, Exception):
            raise self.pick
        return self.pick


class FakeModel:
    def __init__(self, pick):
        self.structured = FakeStructured(pick)

    def with_structured_output(self, schema):
        return self.structured


def _context(page=PAGE, size=1200, overlap=200):
    chunks = [c.model_dump() for c in chunk_pages("P1", [page], size=size, overlap=overlap)]
    return build_context(chunks), chunks


def test_decoupage_protege_les_abreviations():
    sentences = split_sentences(PAGE)
    assert len(sentences) == 4
    assert any("et al. 2023" in s for s in sentences) and any("Fig. 2" in s for s in sentences)


def test_phrase_choisie_est_toujours_verifiee():
    context, chunks = _context()
    model = FakeModel(SentencePick(sentence_id=2, answer="Résultat chiffré."))
    proposal = build_sentence_extractor(model)("How accurate?", context)
    assert proposal.supporting_quote.startswith("Sensitivity reached 0.97")
    assert verify_evidence(proposal, chunks).status == "verified"
    assert "[2] Sensitivity reached" in model.structured.prompt


def test_sentence_id_zero_donne_une_citation_vide_et_une_raison_explicite():
    context, chunks = _context()
    proposal = build_sentence_extractor(FakeModel(SentencePick(sentence_id=0)))("q", context)
    verified = verify_evidence(proposal, chunks)
    assert proposal.supporting_quote == "" and verified.status == "rejected"
    assert "citation vide" in verified.verification_reason


def test_numero_inexistant_et_reponse_invalide_ne_plantent_pas():
    context, _ = _context()
    assert build_sentence_extractor(FakeModel(SentencePick(sentence_id=99)))("q", context).supporting_quote == ""
    assert build_sentence_extractor(FakeModel(ValueError("x")))("q", context).supporting_quote == ""


def test_fragments_de_chunk_et_references_sont_ecartes():
    text = "Short preamble ends here. The first complete sentence in this chunk shows a large effect of prompting. " \
        "Smith J, Doe A. Title of a paper. doi:10.1000/xyz has many words in this reference line okay. " \
        "A trailing fragment that is cut in the middle of a sente"
    context, _ = _context(text, size=1200, overlap=200)
    texts = [c.text for c in candidate_sentences(context)]
    assert any("first complete sentence" in t for t in texts)
    assert not any("doi:" in t for t in texts)          # ligne de référence
    assert not any("trailing fragment" in t for t in texts)  # phrase non terminée


def test_contexte_sans_phrase_exploitable():
    context, _ = _context("Too short. Nope.")
    proposal = build_sentence_extractor(FakeModel(SentencePick(sentence_id=1)))("q", context)
    assert proposal.supporting_quote == ""
