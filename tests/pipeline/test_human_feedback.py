"""Humain dans la boucle du RAG : seulement les cas douteux, mémoire des décisions, auto-évaluation."""

from types import SimpleNamespace

from slrresearch.core.evidence import EvidenceItem
from slrresearch.core.feedback import FeedbackStore, HumanDecision, case_key
from slrresearch.pipeline.human_feedback import (
    MIN_DECISIONS, ReviewPolicy, build_review_queue, decision_from_case, feedback_metrics, near_quote_guess,
    suggest_near_threshold,
)

Q = [SimpleNamespace(identifier="RQ1", question="Quel impact sur le temps de réparation ?")]
SENTENCE = "The chatbot reduced the mean time to repair by 25% compared with the control group."


def near(similarity=0.9, paper="P1"):
    return {"rq_id": "RQ1", "paper_id": paper, "status": "human_review", "reason": "Citation proche.",
            "quote": "The chatbot reduced the time to repair by 25% compared with the control group.",
            "source_sentence": SENTENCE, "similarity": similarity, "page": 8, "chunk_id": "P1_p8_s1"}


def decision(kind="near_quote", rag="reject", human="accept", similarity=0.9, i=0):
    return HumanDecision(key=f"k{i}", kind=kind, decision=human, justification="ok", rag_decision=rag, similarity=similarity)


def test_cle_insensible_a_la_mise_en_forme_et_memoire_jsonl(tmp_path):
    assert case_key("Quel impact ?", "MTTR fell by 25 %.") == case_key("quel  impact?", "MTTR fell by 25%")
    store = FeedbackStore(tmp_path / "f.jsonl")
    store.add([decision(i=1), decision(human="reject", i=1)])
    (tmp_path / "f.jsonl").open("a", encoding="utf-8").write("ligne abîmée\n")
    assert len(store.all()) == 2 and store.latest()["k1"].decision == "reject"  # la plus récente fait foi


def test_decision_provisoire_et_confiance_des_citations_presque_exactes():
    assert near_quote_guess(0.99) == ("accept", 0.8)
    assert near_quote_guess(0.95)[1] == 0.0  # au seuil : le RAG doute le plus
    assert near_quote_guess(0.86) == ("reject", 0.9)


def test_file_ne_contient_que_les_cas_douteux_non_tranches():
    item = EvidenceItem(id="E1", rq_id="RQ1", paper_id="P2", text="Costs fell by 8.6% in the evaluation.", facets=[], page=1)
    queue = build_review_queue([near(0.93), {"rq_id": "RQ1", "paper_id": "P1", "status": "no_evidence", "reason": "x"}],
                               [item], {"E1": "Preuve hors sujet"}, Q, {"P1": "Chatbot"})
    assert [c.kind for c in queue] == ["near_quote", "quality_flag"]  # le plus incertain d'abord (0,2 < 0,5)
    assert queue[0].quote == SENTENCE and queue[0].paper_title == "Chatbot" and queue[0].rag_decision == "reject"
    remembered = ReviewPolicy(memory={case_key(Q[0].question, SENTENCE): decision()})
    assert [c.kind for c in build_review_queue([near()], [item], {"E1": "x"}, Q, policy=remembered)] == ["quality_flag"]
    assert len(build_review_queue([near(paper=f"P{i}") for i in range(20)], [], {}, Q, max_cases=10)) == 1  # même phrase


def test_politique_memoire_puis_rag_fiable_puis_humain():
    key = case_key(Q[0].question, SENTENCE)
    policy = ReviewPolicy(memory={key: decision(human="accept")})
    assert policy.near_quote(Q[0].question, SENTENCE, 0.9) == ("accept", "humain (décision mémorisée)")
    assert policy.near_quote(Q[0].question, "Another sentence entirely.", 0.9) == (None, "")  # pas assez d'historique
    right = [decision(rag="reject", human="reject", i=i) for i in range(MIN_DECISIONS)]
    trusted = ReviewPolicy(history=right)
    assert trusted.near_quote(Q[0].question, "Other.", 0.86)[0] == "reject"  # sûr de lui (confiance 0,9)
    assert trusted.near_quote(Q[0].question, "Other.", 0.95)[0] is None  # au seuil : il doute, on demande
    wrong = ReviewPolicy(history=[decision(kind="quality_flag", rag="accept", human="reject", i=i) for i in range(MIN_DECISIONS)])
    assert wrong.quality_flag(Q[0].question, "Some quote.")[0] == "reject"  # erreur systématique : corrigé d'office
    assert len(wrong.applied) == 1


def test_auto_evaluation_et_recalibrage_du_seuil():
    history = [decision(rag="reject", human="accept", similarity=0.9 + 0.005 * i, i=i) for i in range(6)]
    history += [decision(rag="reject", human="reject", similarity=0.86, i=10 + i) for i in range(3)]
    metrics = feedback_metrics(history)
    assert metrics["decisions"] == 9 and metrics["rag_error_rate"] == round(6 / 9, 3)
    assert metrics["by_kind"]["near_quote"]["rag_trusted"] is False
    threshold = suggest_near_threshold(history)
    assert threshold["suggested"] <= 0.9 and threshold["suggested_agreement"] == 1.0
    assert suggest_near_threshold(history[:3]) is None  # pas assez de décisions
    assert feedback_metrics([])["rag_accuracy"] is None


def test_decision_depuis_un_cas_de_la_file():
    case = build_review_queue([near()], [], {}, Q)[0]
    made = decision_from_case(case.model_dump(), "accept", "phrase exacte, bon résultat", run="r1")
    assert made.key == case.key and made.rag_decision == "reject" and made.similarity == 0.9 and not made.rag_was_right


# --- intégration dans la chaîne ---------------------------------------------------------------------

from slrresearch.pipeline.slr_components import HashingEmbeddings  # noqa: E402
from slrresearch.pipeline.slr_pipeline import evidence_stage  # noqa: E402
from slrresearch.rag.rag_models import ProposedEvidence  # noqa: E402

DOC = SimpleNamespace(paper_id="P1", title="Chatbot", pages=[f"Introductory remarks open the paper here. {SENTENCE} Further work is planned."])
NEAR_QUOTE = "The chatbot reduced the time to repair by 25% compared with the control group."  # un mot omis


def _extract(question, context):
    import re
    m = re.search(r"\[PAPER (\S+)\] \[CHUNK (\S+)\] \[PAGE (\d+)\]", context)
    return ProposedEvidence(answer="MTTR réduit de 25 %.", supporting_quote=NEAR_QUOTE, paper_id=m[1], chunk_id=m[2], page=int(m[3]))


def test_citation_presque_exacte_mise_en_file_puis_acceptee_par_la_memoire():
    out = evidence_stage([DOC], Q, embeddings=HashingEmbeddings(), extractor=_extract, review_policy=ReviewPolicy())
    assert not out.items and out.rejected[0]["status"] == "human_review"
    assert out.rejected[0]["source_sentence"] == SENTENCE and out.rejected[0]["similarity"] >= 0.85
    queue = build_review_queue(out.rejected, out.items, {}, Q)
    assert len(queue) == 1 and queue[0].quote == SENTENCE

    accepted = decision_from_case(queue[0], "accept", "même résultat, phrase exacte")
    policy = ReviewPolicy(memory={accepted.key: accepted})
    again = evidence_stage([DOC], Q, embeddings=HashingEmbeddings(), extractor=_extract, review_policy=policy)
    assert [e.text for e in again.items] == [SENTENCE]  # la citation retenue est la phrase EXACTE de la source
    assert policy.applied[0]["decided_by"] == "humain (mémorisée)"
    assert build_review_queue(again.rejected, again.items, {}, Q, policy=policy) == []  # jamais redemandé


def test_preuve_contestee_maintenue_par_l_humain_sans_rappeler_le_juge():
    from slrresearch.pipeline.slr_pipeline import limitation_replanner, make_rule_based_planner, synthesis_stage
    from slrresearch.pipeline.slr_quality import quality_stage

    item = EvidenceItem(id="E1", rq_id="RQ1", paper_id="P1", research_question=Q[0].question, text=SENTENCE, facets=["f"],
                        page=8, finding="Le chatbot réduit le temps de réparation de 25 %.")
    synthesis = synthesis_stage([item], make_rule_based_planner({}), limitation_replanner, "objectif")
    calls = []

    def checker(claims):
        calls.append([c["id"] for c in claims])
        return {c["id"]: "hors sujet" for c in claims}

    artifacts = {"search": {"papers": []}, "screening": {"decisions": []}, "rag": {"evidence": []}}
    flagged = quality_stage(synthesis, [item], Q, artifacts, relevance_checker=checker, review_policy=ReviewPolicy())
    assert flagged.history[0].verdict == "REVISE" and calls  # sans décision : contestée, le juge est appelé

    keep = HumanDecision(key=case_key(Q[0].question, SENTENCE), kind="quality_flag", decision="accept",
                         justification="répond bien à la question", rag_decision="accept")
    calls.clear()
    kept = quality_stage(synthesis, [item], Q, artifacts, relevance_checker=checker,
                         review_policy=ReviewPolicy(memory={keep.key: keep}))
    assert kept.history[0].verdict == "ACCEPT" and [c["id"] for c in kept.final_report["claims"]] == ["A1"]
    assert calls == []  # décision mémorisée : le juge LLM n'est pas rappelé


def test_chaine_offline_ecrit_la_file_et_l_auto_evaluation(tmp_path):
    import json
    from pathlib import Path
    from slrresearch.pipeline.slr_components import build_offline_components
    from slrresearch.pipeline.slr_pipeline import SLRConfig, run_slr

    components = build_offline_components(Path(__file__).parents[2] / "data" / "course_artifacts")
    components.review_policy = ReviewPolicy(history=[decision(i=1)])
    run_slr(SLRConfig(topic="LLM et screening", workdir=tmp_path), components)
    review = json.loads((tmp_path / "artifacts" / "evidence_review_queue.json").read_text(encoding="utf-8"))
    assert review["cases"] == [] and review["self_evaluation"]["decisions"] == 1
    assert "Validation humaine des preuves" in (tmp_path / "slr_report.md").read_text(encoding="utf-8")
