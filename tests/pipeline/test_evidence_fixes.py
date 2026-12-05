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


def test_facettes_calculees_sur_la_citation_et_annee_propagee():
    quote = "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
    text = "Workload and cost were reduced by half for the human team. " + quote
    rq = [SimpleNamespace(identifier="RQ1", question="How accurate is screening sensitivity?")]
    facets = [EvidenceFacet(id="rq1_f1", label="acc", keywords=["sensitivity"], query_hint="sensitivity"),
              EvidenceFacet(id="rq1_f2", label="cost", keywords=["workload"], query_hint="workload")]
    out = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(), extractor=_extractor(quote),
                         facet_provider=lambda rq_id, q: facets, paper_years={"P1": 2024})
    assert out.items[0].facets == ["rq1_f1"]  # « workload » est dans le chunk, pas dans la citation
    assert out.items[0].year == 2024


def test_abstention_du_modele_distinguee_d_un_rejet():
    text = "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
    rq = [SimpleNamespace(identifier="RQ1", question="How accurate is screening sensitivity?")]
    out = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(), extractor=_extractor(""))
    assert not out.items and out.rejected[0]["status"] == "no_evidence"


def test_bibliographie_jamais_citee_comme_preuve():
    body = "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
    refs = ("References 1. Matsui, K. et al. Human-Comparable Sensitivity of Large Language Models. J Med Internet Res 26, "
            "e52758 (2024). 2. Oami, T., Okada, Y. & Nakada, T. Performance of a Large Language Model in Screening. "
            "JAMA Netw Open 7, e2420496 (2024). 3. Cohen AM, Hersh WR. Reducing workload. JAMIA. 2006;13(2):206–19.")
    doc = SimpleNamespace(paper_id="P1", title="T", pages=["intro", "methods", f"{body} {refs}"])
    rq = [SimpleNamespace(identifier="RQ1", question="Human-comparable sensitivity of large language models")]
    out = evidence_stage([doc], rq, embeddings=HashingEmbeddings(),
                         extractor=_extractor("Matsui, K. et al. Human-Comparable Sensitivity of Large Language Models."))
    assert not out.items and out.rejected[0]["status"] in {"rejected", "human_review"}


def test_resume_utilise_quand_le_texte_integral_manque():
    from slrresearch.pipeline.slr_pipeline import abstract_fallback_documents
    from slrresearch.rag.rag_artifacts import DocumentManifest
    abstract = " ".join(["GPT-4 reached a sensitivity of 0.96 in title and abstract screening."] * 5)
    papers = {
        "A": SimpleNamespace(id="A", title="LLM screening with GPT-4 in bipolar reviews", abstract=abstract),
        "B": SimpleNamespace(id="B", title="Jev decision model for title and abstract screening", abstract=abstract),
        "C": SimpleNamespace(id="C", title="Jev, a System One model, for title and abstract screening", abstract=""),
        "D": SimpleNamespace(id="D", title="Short", abstract="Too short."),
    }
    manifest = DocumentManifest.model_validate({
        "schema_version": "1.0", "origin": "DOCUMENT_PREPARATION", "source_artifact": "s", "pedagogical_fixture": False,
        "documents": [
            {"paper_id": "A", "status": "unavailable", "source_url": "", "extracted_pages_key": None},
            {"paper_id": "B", "status": "manual_required", "source_url": "", "extracted_pages_key": None},
            {"paper_id": "C", "status": "downloaded", "source_url": "", "extracted_pages_key": "doc_C"},
            {"paper_id": "D", "status": "unavailable", "source_url": "", "extracted_pages_key": None},
        ]})
    docs = abstract_fallback_documents(manifest, papers)
    # A : résumé utilisé ; B : même étude que C (texte intégral) ; D : résumé trop court
    assert [d.paper_id for d in docs] == ["A"] and docs[0].pages == [abstract]


def test_preuve_issue_du_resume_marquee():
    text = "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
    rq = [SimpleNamespace(identifier="RQ1", question="How accurate is screening sensitivity?")]
    out = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(), extractor=_extractor(text), abstract_only={"P1"})
    assert out.items[0].source == "abstract"


# --- Lot 1 RAG : requêtes FR/EN, plusieurs preuves, dédoublonnage ------------------------------------

def test_requetes_de_retrieval_anglaises_tirees_du_plan_quelle_que_soit_la_langue_de_la_rq():
    from slrresearch.pipeline.slr_pipeline import rq_retrieval_queries
    from slrresearch.protocol.query_planning import build_query_plan
    from slrresearch.protocol.query_planning.runner import DEFAULT_TOPIC, SavedResponseModel, load_decomposition, questions_from_texts
    from pathlib import Path
    fixture = Path(__file__).parents[1] / "protocol" / "fixtures" / "pdm_live_gpt_oss_20b.json"
    questions = questions_from_texts(["Q1", "Q2", "Q3"])
    plan = build_query_plan(SavedResponseModel(load_decomposition(fixture)), DEFAULT_TOPIC, questions)
    queries = rq_retrieval_queries(questions, plan)
    assert set(queries) == {"RQ1", "RQ2", "RQ3"} and "Generative AI" in queries["RQ1"][0]
    assert rq_retrieval_queries(questions, None, {"task": ["maintenance"], "technology": ["LLM"]})["RQ2"] == ["maintenance LLM"]
    assert rq_retrieval_queries(questions) == {}


def test_rq_francaise_retrouve_la_reponse_anglaise_grace_aux_termes_du_plan():
    text = ("The related literature describes maintenance planning in general terms. " * 3
            + "Our chatbot reduced the mean time to repair by 25% compared with the control group in the pilot factory.")
    rq = [SimpleNamespace(identifier="RQ1", question="Quel est l'impact sur le temps de réparation ?")]
    out = evidence_stage([_doc(text)], rq, embeddings=HashingEmbeddings(), extractor=_extractor(
        "Our chatbot reduced the mean time to repair by 25% compared with the control group in the pilot factory."),
        retrieval_queries={"RQ1": ["mean time to repair MTTR reduction"]})
    assert len(out.items) == 1 and "25%" in out.items[0].text


def _multi(quotes):
    def extract(question, context):
        import re
        m = re.search(r"\[PAPER (\S+)\] \[CHUNK (\S+)\] \[PAGE (\d+)\]", context)
        return [ProposedEvidence(answer=f"réponse {i}", supporting_quote=q, paper_id=m[1], chunk_id=m[2], page=int(m[3]))
                for i, q in enumerate(quotes)]
    return extract


A = "Sensitivity reached 0.97 and specificity 0.41 when screening abstracts with GPT-4 in this study."
B = "Workload was reduced by 60 percent for the human reviewers during the screening phase overall."


def test_plusieurs_preuves_par_couple_et_phrase_reutilisee_ecartee_si_une_autre_existe():
    rqs = [SimpleNamespace(identifier="RQ1", question="How accurate is screening?"),
           SimpleNamespace(identifier="RQ2", question="What about workload?")]
    calls = []

    def extract(question, context):
        calls.append(question)
        return _multi([A, B])(question, context)

    out = evidence_stage([_doc(f"{A} {B}")], rqs, embeddings=HashingEmbeddings(), extractor=extract,
                         max_evidence_per_pair=2)
    rq1 = [e.text for e in out.items if e.rq_id == "RQ1"]
    rq2 = [e.text for e in out.items if e.rq_id == "RQ2"]
    # RQ2 n'a que des phrases déjà retenues pour RQ1 et le document n'a pas d'autre phrase : pas de rappel
    # inutile au modèle, une seule phrase partagée est gardée, l'autre est un doublon.
    assert rq1 == [A, B] and rq2 == [A]
    assert [r["status"] for r in out.rejected] == ["duplicate"]
    assert len(calls) == 2


C = "Precision of the GPT-4 screener stayed low at 0.12 on the validation set of records."


def test_phrase_deja_retenue_masquee_et_autre_phrase_redemandee():
    rqs = [SimpleNamespace(identifier="RQ1", question="q1"), SimpleNamespace(identifier="RQ2", question="q2")]
    contexts = []
    answers = iter([[A], [A], [C]])  # RQ1 ; RQ2 repropose A ; rappel sans A → C

    def extract(question, context):
        contexts.append(context)
        return _multi(next(answers))(question, context)

    out = evidence_stage([_doc(f"{A} {B} {C}")], rqs, embeddings=HashingEmbeddings(), extractor=extract)
    assert [(e.rq_id, e.text) for e in out.items] == [("RQ1", A), ("RQ2", C)]
    assert "0.97" not in contexts[2]  # la phrase A n'est plus montrée au modèle lors du rappel
    assert [r["status"] for r in out.rejected] == ["duplicate"]
    assert "une autre phrase a été retenue" in out.rejected[0]["reason"]


def test_rappel_sans_autre_phrase_garde_une_phrase_partagee_en_dernier_recours():
    rqs = [SimpleNamespace(identifier="RQ1", question="q1"), SimpleNamespace(identifier="RQ2", question="q2")]
    answers = iter([[A], [A], [A]])  # le modèle insiste : un seul rappel, puis repli sur la phrase partagée

    def extract(question, context):
        return _multi(next(answers))(question, context)

    out = evidence_stage([_doc(f"{A} {B} {C}")], rqs, embeddings=HashingEmbeddings(), extractor=extract)
    assert [(e.rq_id, e.text) for e in out.items] == [("RQ1", A), ("RQ2", A)]
    assert out.rejected == []  # ni doublon ni abstention comptés pour le rappel : le couple a sa preuve
    assert next(answers, None) is None  # exactement 3 appels : pas de boucle


def test_phrase_partagee_gardee_quand_c_est_la_seule_preuve_sinon_doublon_ecarte():
    rqs = [SimpleNamespace(identifier="RQ1", question="q1"), SimpleNamespace(identifier="RQ2", question="q2")]
    calls = iter([[A], [A, B]])

    def extract(question, context):
        return _multi(next(calls))(question, context)

    out = evidence_stage([_doc(f"{A} {B}")], rqs, embeddings=HashingEmbeddings(), extractor=extract, max_evidence_per_pair=2)
    assert [(e.rq_id, e.text) for e in out.items] == [("RQ1", A), ("RQ2", B)]
    assert [r["status"] for r in out.rejected] == ["duplicate"]


def test_phrases_masquees_absentes_du_contexte_montre_au_modele():
    from slrresearch.documents.text_cleaning import match_key
    from slrresearch.pipeline.slr_pipeline import extract_pair_evidence
    seen = {}

    def extract(question, context):
        seen["context"] = context
        return _multi([B])(question, context)

    chunks = [{"paper_id": "P1", "chunk_id": "P1_p1_s1", "page": 1, "text": f"{A} {B}"}]
    kept, _ = extract_pair_evidence("RQ1", "P1", "q", chunks, extract, hidden_quotes={match_key(A)})
    assert "Sensitivity reached" not in seen["context"] and [v.supporting_quote for v in kept] == [B]
