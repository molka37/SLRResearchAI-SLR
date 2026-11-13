from types import SimpleNamespace

from slrresearch.pipeline.slr_pipeline import (
    _on_topic_tasks, evidence_stage, renumber_facets, MIN_QUOTE_WORDS,
)
from slrresearch.rag.agentic_rag_models import EvidenceFacet
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.pipeline.slr_components import HashingEmbeddings


def test_facettes_renumerotees_par_le_code():
    facets = [EvidenceFacet(id="rq2_r9", label="a", keywords=["x"], query_hint="q"),
              EvidenceFacet(id="whatever", label="b", keywords=["y"], query_hint="q")]
    assert [f.id for f in renumber_facets("RQ2", facets)] == ["rq2_f1", "rq2_f2"]


def test_termes_de_tache_hors_sujet_ecartes():
    topic = "Large language models for title and abstract screening in systematic reviews"
    tasks = ["title and abstract screening", "data extraction", "systematic review"]
    assert _on_topic_tasks(tasks, topic) == ["title and abstract screening"]
    assert _on_topic_tasks(["data extraction"], topic) == ["data extraction"]  # repli : jamais de liste vide


def _doc(text):
    return SimpleNamespace(paper_id="P1", title="T", pages=[text])


def _extractor(quote):
    def extract(question, context):
        import re
        m = re.search(r"\[PAPER (\S+)\] \[CHUNK (\S+)\] \[PAGE (\d+)\]", context)
        return ProposedEvidence(answer="a", supporting_quote=quote, paper_id=m[1], chunk_id=m[2], page=int(m[3]))
    return extract


def test_citation_trop_courte_rejetee_et_phrase_de_resultat_acceptee():
    text = "Methods. For each metric, 95% CIs were computed. " + "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
    rq = [SimpleNamespace(identifier="RQ1", question="How accurate is screening sensitivity?")]
    short = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(), extractor=_extractor("95% CIs were computed."))
    good = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(),
                          extractor=_extractor("Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."))
    assert not short.items and "trop courte" in short.rejected[0]["reason"]
    assert len(good.items) == 1 and len(good.items[0].text.split()) >= MIN_QUOTE_WORDS


def _paper(pid, title, doi="", url="", abstract="resume"):
    from slrresearch.screening.artifacts import PaperRecord
    return PaperRecord(id=pid, title=title, abstract=abstract, doi=doi, url=url, open_access=True, source="openalex")


def test_dedupe_ignore_le_suffixe_preprint():
    from slrresearch.pipeline.slr_pipeline import dedupe_papers
    base = "Human-Comparable Sensitivity of Large Language Models in Identifying Eligible Studies"
    papers = [_paper("a", base, doi="10.2196/52758"), _paper("b", base + " (Preprint)", doi="10.2196/preprints.52758")]
    assert len(dedupe_papers(papers)) == 1


def test_documents_stage_ecarte_un_meme_pdf_sous_deux_identifiants():
    from slrresearch.pipeline.slr_pipeline import documents_stage
    pages = ["Sensitivity reached 0.97 in this evaluation of GPT screening of abstracts."] * 2
    a, b = _paper("p1", "Preprint version"), _paper("p2", "Publisher version")
    manifest, stored = documents_stage([a, b], lambda paper: list(pages))
    assert [d.status for d in manifest.documents] == ["downloaded", "duplicate"]
    assert list(stored) == ["doc_p1"]
