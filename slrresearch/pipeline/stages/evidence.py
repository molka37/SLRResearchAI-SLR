"""Preuves (TD05 + TD06) : RAG agentique par (RQ, étude) → preuves vérifiées mot pour mot, réparation quality→rag."""

from __future__ import annotations

import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, Field

from slrresearch.core.failures import FailureLog
from slrresearch.documents.text_cleaning import match_key, prepare_pages_for_evidence
from slrresearch.protocol.query_planning import QueryPlan
from slrresearch.rag.agentic_rag import controlled_decider, evaluate_facets, run_adaptive_retrieval
from slrresearch.rag.agentic_rag_models import AdaptiveRAGState, EvidenceFacet, RetrievalAction
from slrresearch.rag.chunking import chunk_sentences, section_weights
from slrresearch.rag.rag_artifacts import SourceDocument
from slrresearch.rag.rag_models import ProposedEvidence
from slrresearch.rag.rag_pipeline import build_context, partial_ratio, verify_evidence
from slrresearch.rag.retrieval import RetrievalConfig, chunk_sentence_groups, configured_retrieve, embedding_retrieve
from slrresearch.rag.sentence_extractor import split_sentences
from slrresearch.synthesis.planning_models import EvidenceItem


# Découpage pour l'extraction de preuves. Avec 400 caractères (défaut du TD05), la plupart des
# phrases d'article étaient coupées entre deux chunks et leur citation ne pouvait plus être vérifiée.
EVIDENCE_CHUNK_SIZE = 1200
EVIDENCE_CHUNK_OVERLAP = 200
EVIDENCE_TOP_K = 3
# Une citation de moins de N mots (« For each metric… ») n'est pas une preuve exploitable.
MIN_QUOTE_WORDS = 8

FacetProvider = Callable[[str, str], "list[EvidenceFacet]"]


class EvidenceFacetList(BaseModel):
    facets: list[EvidenceFacet] = Field(min_length=1, max_length=4)


def default_facet_provider(rq_id: str, question: str) -> list[EvidenceFacet]:
    """Deux facettes génériques d'extraction SLR, en anglais (corpus anglophone).

    Ce sont des critères de couverture *génériques* : ils ne disent rien de la
    pertinence scientifique. En mode live, le LLM propose des facettes propres à la RQ.
    """
    prefix = rq_id.lower()
    return [
        EvidenceFacet(
            id=f"{prefix}_results",
            label="Résultats rapportés",
            keywords=["recall", "precision", "sensitivity", "accuracy", "f1", "error", "improvement", "reduction"],
            query_hint="reported recall precision accuracy results",
        ),
        EvidenceFacet(
            id=f"{prefix}_practice",
            label="Méthodes, contrôle humain ou limites",
            keywords=["human", "oversight", "limitation", "validation", "prompt", "strategy", "cost", "bias"],
            query_hint="human oversight limitations prompting strategies cost",
        ),
    ]


def renumber_facets(rq_id: str, facets: list[EvidenceFacet]) -> list[EvidenceFacet]:
    """Identifiants de facettes générés par le CODE (`rq1_f1`, `rq1_f2`…), jamais par le LLM :
    sinon `rq2_r1` et `rq2_f1` coexistent et la couverture / le replanning comparent des noms différents."""
    return [facet.model_copy(update={"id": f"{rq_id.lower()}_f{i}"}) for i, facet in enumerate(facets, 1)]


def build_llm_facet_provider(model) -> FacetProvider:
    structured = model.with_structured_output(EvidenceFacetList)

    def provide(rq_id: str, question: str) -> list[EvidenceFacet]:
        prompt = (
            "Pour extraire des preuves d'articles scientifiques ANGLAIS, propose 2 à 4 "
            "facettes à couvrir pour répondre à la question. Chaque facette : id snake_case "
            f"préfixé par '{rq_id.lower()}_', label, mots-clés anglais, requête conseillée en anglais.\n"
            f"Question : {question}"
        )
        try:
            facets = EvidenceFacetList.model_validate(structured.invoke(prompt)).facets
        except ValueError:
            return default_facet_provider(rq_id, question)
        return renumber_facets(rq_id, facets)

    return provide


def hybrid_decider(llm_decider: Callable[[AdaptiveRAGState], RetrievalAction]):
    """Le programme lance la 1re recherche lexicale ; le LLM décide ensuite (TD06)."""

    def decide(state: AdaptiveRAGState) -> RetrievalAction:
        if state.iteration == 0:
            return controlled_decider(state)
        try:
            return llm_decider(state)
        except ValueError:
            return controlled_decider(state)

    return decide


@dataclass
class EvidenceOutcome:
    items: list[EvidenceItem]
    rejected: list[dict]
    traces: list[dict]
    facets_by_rq: dict[str, list[EvidenceFacet]]
    errors: list[dict] = field(default_factory=list)  # échecs isolés (facettes, couples) ; le stage continue


CONTEXT_BLOCK = re.compile(r"\[PAPER (?P<paper>[^\]]+)\] \[CHUNK (?P<chunk>[^\]]+)\] \[PAGE (?P<page>\d+)\]\n", re.S)


def grounded_extractor(extractor):
    """Corrige la PROVENANCE d'une preuve proposée par le LLM, jamais son contenu.

    Un petit modèle recopie mal `chunk_id` / `page` (« Chunk inconnu dans le contexte » rejetait
    15 preuves sur 15). On retrouve donc le chunk qui contient réellement la citation et on
    réécrit paper_id / chunk_id / page depuis le contexte. Si la citation n'apparaît dans AUCUN
    chunk du contexte, la proposition est laissée telle quelle et la vérification la rejette.
    """

    def ground(proposal, context: str):
        quote = match_key(proposal.supporting_quote)
        if not quote:
            return proposal
        marks = list(CONTEXT_BLOCK.finditer(context))
        for i, mark in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(context)
            if quote in match_key(context[mark.end():end]):
                return proposal.model_copy(
                    update={"paper_id": mark["paper"], "chunk_id": mark["chunk"], "page": int(mark["page"])}
                )
        return proposal

    def extract(question: str, context: str):
        result = extractor(question, context)
        if isinstance(result, (list, tuple)):
            return [ground(proposal, context) for proposal in result]
        return ground(result, context)

    return extract


def rq_retrieval_queries(questions, query_plan: QueryPlan | None = None, concepts: dict | None = None) -> dict[str, list[str]]:
    """Requêtes de retrieval en anglais pour chaque RQ, quelle que soit la langue de la RQ.

    Le corpus est anglais, alors qu'une RQ peut être rédigée en français. Le plan de requêtes contient
    déjà, pour chaque RQ, des concepts aux termes anglais : on en fait deux requêtes (concepts essentiels,
    puis les autres). Sans plan (repli historique), les termes anglais dérivés du sujet servent à toutes
    les RQ. La RQ elle-même reste la première requête de l'agent : rien n'est perdu si elle est en anglais.
    """
    queries: dict[str, list[str]] = {}
    if query_plan is not None:
        for rq_plan in query_plan.rq_plans:
            essential = [c for c in rq_plan.concepts if c.role.value == "essential"]
            others = [c for c in rq_plan.concepts if c.role.value != "essential"]
            queries[rq_plan.rq_id] = [
                " ".join(dict.fromkeys(term for c in group for term in [c.label, *c.terms, *c.specialized_terms]))
                for group in (essential, others) if group
            ]
    elif concepts:
        shared = " ".join(dict.fromkeys(term for terms in concepts.values() for term in terms))
        queries = {q.identifier: [shared] for q in questions} if shared else {}
    return queries


def evidence_tools(embeddings, extra_queries: list[str] | None = None, retrieval: RetrievalConfig | None = None,
                   rerank_query: str | None = None) -> dict:
    """Outils de retrieval du RAG agentique (mêmes noms que le TD06, `lexical` et `semantic`).

    - `lexical` (1re recherche) : BM25 (mots vides FR/EN retirés, accents neutralisés, racinisation
      légère) sur la requête de l'agent complétée par `extra_queries` (termes anglais du plan, requêtes
      des facettes), classements fusionnés par RRF. Avec `retrieval.hybrid`, les classements DENSES des
      mêmes requêtes entrent dans la même fusion (recherche hybride ; le nom TD06 est conservé) ;
    - `semantic` : embeddings injectés (denses si disponibles, sinon hachage) sur la requête ciblée ;
    - `retrieval.reranker` / `retrieval.mmr_lambda` : reranking cross-encoder (avec `rerank_query`, la RQ)
      puis diversité, appliqués aux deux outils.
    Score pondéré par la section du chunk ; ramené à [0, 1] pour que la fusion des cycles soit cohérente.
    """
    extra = list(extra_queries or [])
    config = retrieval or RetrievalConfig()
    dense = bool(getattr(embeddings, "dense", False))

    def lexical(chunks, query, k):
        return configured_retrieve(chunks, [query, *extra], k, embeddings=embeddings, config=config,
                                   weights=section_weights(chunks), rerank_query=rerank_query or query,
                                   use_dense=config.hybrid and dense)

    def semantic(chunks, query, k):
        if not dense and config.reranker is None and config.mmr_lambda is None:
            return embedding_retrieve(chunks, query, embeddings, k, section_weights(chunks))
        return configured_retrieve(chunks, [query], k, embeddings=embeddings, config=config,
                                   weights=section_weights(chunks), rerank_query=rerank_query or query,
                                   use_bm25=not dense, use_dense=dense)

    return {"lexical": lexical, "semantic": semantic}


def document_chunks(doc, chunk_size: int = EVIDENCE_CHUNK_SIZE, chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP) -> list:
    """Texte d'un document → chunks du RAG (aussi utilisé par le banc d'évaluation).

    En-têtes de page et bibliographie retirés AVANT le découpage : sinon le retrieval remontait
    des listes de références et le modèle citait le titre d'un autre article."""
    pages = prepare_pages_for_evidence(doc.pages)
    # Fenêtres de phrases entières (rag/chunking.py) : plus aucune phrase coupée entre deux chunks.
    return chunk_sentences(doc.paper_id, pages, max_chars=chunk_size, overlap_chars=chunk_overlap)


def prewarm_dense_cache(embeddings, retrieval: RetrievalConfig | None, paper_id: str, pages: list[str],
                        chunk_size: int = EVIDENCE_CHUNK_SIZE, chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP) -> int:
    """Encode à l'avance les phrases d'un texte intégral (cache de vecteurs), exactement comme la recherche dense
    le fera dans `evidence_stage`. Appelé pendant les téléchargements de l'étape documents (réseau : CPU libre) ;
    les preuves trouvent ensuite les vecteurs en cache. Sans effet sur les résultats (cache indexé par le texte).
    Renvoie le nombre de phrases encodées (0 sans modèle dense ou sans recherche hybride au niveau phrase)."""
    config = retrieval or RetrievalConfig()
    if not pages or not (getattr(embeddings, "dense", False) and config.hybrid and config.dense_sentence_level):
        return 0
    doc = SourceDocument(paper_id=paper_id, title="", pages=pages)
    texts = [s for group in chunk_sentence_groups(document_chunks(doc, chunk_size, chunk_overlap)) for s in group]
    if texts:
        embeddings.embed_documents(texts)
    return len(texts)


MAX_EVIDENCE_PER_PAIR = 2  # live : jusqu'à 2 phrases par couple (RQ, étude), choisies en UN appel LLM


def _as_proposals(result) -> list[ProposedEvidence]:
    """L'extracteur renvoie une proposition (TD05) ou une liste (plusieurs phrases choisies en un appel)."""
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _rejection(rq_id: str, paper_id: str, status: str, reason: str, chunk_id: str, quote: str = "") -> dict:
    return {"rq_id": rq_id, "paper_id": paper_id, "status": status, "reason": reason,
            "chunk_id": chunk_id, "quote": quote[:400]}


def extract_pair_evidence(
    rq_id: str, paper_id: str, question: str, selected_chunks: list[dict], extractor, *,
    min_quote_words: int = MIN_QUOTE_WORDS, max_evidence: int = 1, used_quotes: dict[str, str] | None = None,
    hidden_quotes: set[str] | None = None, review_policy=None, _retry: bool = False,
) -> tuple[list, list[dict]]:
    """Extraction + vérification pour un couple (RQ, étude) → (preuves vérifiées, propositions écartées).

    - `hidden_quotes` (clés `match_key`) : phrases retirées du contexte montré au modèle (réparation
      demandée par le contrôle qualité : on cherche une AUTRE phrase). La vérification, elle, se fait
      toujours sur les chunks d'origine.
    - `used_quotes` : phrases déjà retenues pour une autre RQ. Si le couple a d'autres preuves vérifiées,
      la phrase réutilisée est écartée (statut `duplicate`). S'il n'a QUE de telles phrases, elles sont
      masquées et le modèle est rappelé UNE fois pour une autre phrase (les runs live gardaient sinon la
      phrase de méthode d'un résumé pour deux RQ). Si le rappel ne trouve rien, UNE phrase partagée est
      gardée en dernier recours : une même phrase peut répondre à deux RQ.
    - Citation presque exacte (`human_review`) : la phrase EXACTE la plus proche de la source est retrouvée.
      `review_policy` (humain dans la boucle) peut la trancher sans redemander (décision humaine mémorisée,
      ou RAG fiable sur ce type de cas) ; sinon le cas part dans la file de validation humaine.
    """
    context = build_context(_without_sentences(selected_chunks, hidden_quotes) if hidden_quotes else selected_chunks)
    proposals = [p for p in _as_proposals(extractor(question, context)) if p.supporting_quote.strip()]
    first_chunk = selected_chunks[0]["chunk_id"]
    if not proposals:
        # Le modèle a jugé qu'aucune phrase ne répond : c'est une ABSTENTION légitime,
        # pas un échec de vérification. On la compte à part.
        return [], [_rejection(rq_id, paper_id, "no_evidence",
                               "Aucune phrase pertinente dans les passages retrouvés (abstention du modèle).", first_chunk)]
    verified_list, refused = [], []
    seen: set[str] = set()
    for proposal in proposals:
        verified = verify_evidence(proposal, selected_chunks)
        key = match_key(verified.supporting_quote)
        if key in seen:
            continue
        seen.add(key)
        if verified.status == "human_review":
            sentence, similarity = closest_sentence(verified.supporting_quote, selected_chunks, verified.chunk_id)
            decision, by = review_policy.near_quote(question, sentence, similarity) if review_policy and sentence else (None, "")
            if decision == "accept":
                chunk = next((c for c in selected_chunks if match_key(sentence) in match_key(c["text"])), None)
                verified_list.append(verified.model_copy(update={
                    "supporting_quote": sentence, "status": "verified",
                    "chunk_id": chunk["chunk_id"] if chunk else verified.chunk_id, "page": chunk["page"] if chunk else verified.page,
                    "verification_reason": f"Citation presque exacte acceptée ({by}) : phrase exacte de la source."}))
                continue
            entry = _rejection(rq_id, paper_id, "rejected" if decision == "reject" else "human_review",
                               f"Citation presque exacte rejetée ({by})." if decision == "reject" else verified.verification_reason,
                               verified.chunk_id, verified.supporting_quote)
            refused.append({**entry, "source_sentence": sentence, "similarity": round(similarity, 3), "page": verified.page})
        elif verified.status != "verified":
            refused.append(_rejection(rq_id, paper_id, verified.status, verified.verification_reason,
                                      verified.chunk_id, verified.supporting_quote))
        elif len(verified.supporting_quote.split()) < min_quote_words:
            refused.append(_rejection(rq_id, paper_id, "rejected",
                                      f"Citation trop courte (< {min_quote_words} mots) pour constituer une preuve.",
                                      verified.chunk_id, verified.supporting_quote))
        else:
            verified_list.append(verified)
    used = used_quotes or {}
    fresh = [v for v in verified_list if used.get(match_key(v.supporting_quote), rq_id) == rq_id]
    reused = [v for v in verified_list if v not in fresh]
    if reused and not fresh and not _retry:
        # Seules des phrases déjà retenues pour une autre RQ : on les masque et on redemande UNE fois une autre
        # phrase (souvent un résumé seul, où le modèle reproposait la phrase de méthode pour chaque RQ).
        hidden = set(hidden_quotes or set()) | {match_key(v.supporting_quote) for v in reused}
        if _has_other_sentences(selected_chunks, hidden):  # sinon rien d'autre à montrer : pas d'appel inutile
            kept, refused_retry = extract_pair_evidence(
                rq_id, paper_id, question, selected_chunks, extractor, min_quote_words=min_quote_words,
                max_evidence=max_evidence, used_quotes=used_quotes, hidden_quotes=hidden, review_policy=review_policy,
                _retry=True)
            if kept:
                return kept, refused + _duplicates(rq_id, paper_id, reused, used, "une autre phrase a été retenue") + refused_retry
            # Le rappel n'a rien trouvé : ni abstention ni doublon à compter pour lui, la phrase partagée sert de preuve.
            refused += [r for r in refused_retry if r["status"] not in ("no_evidence", "duplicate")]
        # Repli : une même phrase peut répondre à deux RQ ; UNE seule est gardée en dernier recours.
        return reused[:1], refused + _duplicates(rq_id, paper_id, reused[1:], used, "une seule phrase partagée est gardée")
    kept = fresh[:max_evidence]
    return kept, refused + _duplicates(rq_id, paper_id, reused, used, "une autre preuve est disponible")


def _duplicates(rq_id: str, paper_id: str, reused: list, used: dict[str, str], found: str) -> list[dict]:
    return [_rejection(rq_id, paper_id, "duplicate", f"Phrase déjà retenue pour {used[match_key(v.supporting_quote)]} ; {found}.",
                       v.chunk_id, v.supporting_quote) for v in reused]


def closest_sentence(quote: str, chunks: list[dict], chunk_id: str = "") -> tuple[str, float]:
    """Phrase EXACTE de la source la plus proche d'une citation presque exacte, et sa similarité (0-1)."""
    pool = [c for c in chunks if c["chunk_id"] == chunk_id] or chunks
    target = match_key(quote)
    best, score = "", 0.0
    for chunk in pool:
        for sentence in split_sentences(chunk["text"]):
            ratio = partial_ratio(target, match_key(sentence))
            if ratio > score:
                best, score = sentence, ratio
    return best, score


def _has_other_sentences(chunks: list[dict], hidden: set[str]) -> bool:
    return any(not any(h and h in match_key(s) for h in hidden) for c in chunks for s in split_sentences(c["text"]))


def _without_sentences(chunks: list[dict], hidden: set[str]) -> list[dict]:
    """Copie des chunks sans les phrases dont la clé contient une citation masquée."""
    result = []
    for chunk in chunks:
        sentences = [s for s in split_sentences(chunk["text"]) if not any(h and h in match_key(s) for h in hidden)]
        if sentences:
            result.append({**chunk, "text": " ".join(sentences)})
    return result or chunks


def to_evidence_item(evidence_id: str, rq, doc, verified, facets, *, paper_urls=None, paper_years=None,
                     abstract_only=None) -> EvidenceItem:
    return EvidenceItem(
        id=evidence_id,
        rq_id=rq.identifier,
        paper_id=doc.paper_id,
        research_question=rq.question,
        paper_title=doc.title,
        # Un petit modèle peut répondre « 1 » : on garde alors la citation exacte.
        finding=verified.answer if len(verified.answer.split()) >= 4 else verified.supporting_quote,
        text=verified.supporting_quote,
        year=(paper_years or {}).get(doc.paper_id) or 0,
        source="abstract" if doc.paper_id in (abstract_only or set()) else "fulltext",
        source_url=(paper_urls or {}).get(doc.paper_id, ""),
        # Facettes couvertes par la CITATION, pas par l'ensemble des chunks récupérés :
        # sinon une phrase sur la charge de travail « couvrait » aussi la précision.
        facets=evaluate_facets([{"text": verified.supporting_quote}], facets)[0],
        page=verified.page,
    )


def evidence_stage(
    documents: list[SourceDocument],
    questions,
    *,
    embeddings,
    extractor,
    facet_provider: FacetProvider = default_facet_provider,
    decider=controlled_decider,
    paper_urls: dict[str, str] | None = None,
    paper_years: dict[str, int | None] | None = None,
    abstract_only: set[str] | None = None,
    k: int = EVIDENCE_TOP_K,
    max_iterations: int = 2,
    memory_limit: int = 4,
    chunk_size: int = EVIDENCE_CHUNK_SIZE,
    chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP,
    min_quote_words: int = MIN_QUOTE_WORDS,
    retrieval_queries: dict[str, list[str]] | None = None,
    max_evidence_per_pair: int = 1,
    retrieval: RetrievalConfig | None = None,
    review_policy=None,
    failures: FailureLog | None = None,
    max_workers: int = 1,
    known_facets: dict[str, list[EvidenceFacet]] | None = None,
) -> EvidenceOutcome:
    """Preuves vérifiées pour chaque couple (RQ, étude).

    `max_workers > 1` : les études d'une même RQ sont traitées en parallèle (résultat identique au séquentiel).
    `known_facets` : facettes déjà obtenues pour ces RQ (rétroaction), réutilisées sans appeler `facet_provider`.

    Chaque couple est une unité de travail isolée : un échec (LLM, réseau, quota) après les nouvelles
    tentatives marque le couple `error` sans perdre les autres. Après plusieurs échecs d'affilée, le
    disjoncteur de `failures` s'ouvre et les couples restants sont marqués `skipped` (non tentés).
    Un fournisseur de facettes en échec bascule sur les facettes génériques.
    """
    failures = failures if failures is not None else FailureLog()
    used_quotes: dict[str, str] = {}  # clé de citation -> RQ qui l'a retenue la première
    items: list[EvidenceItem] = []
    rejected: list[dict] = []
    traces: list[dict] = []
    facets_by_rq: dict[str, list[EvidenceFacet]] = {}
    total = len(list(questions)) * len(documents)
    progress = {"done": 0}
    progress_lock = threading.Lock()

    def process(rq, facets, tools, doc) -> tuple[dict, list, list[dict], dict] | None:
        """Un couple (RQ, étude) : retrieval puis extraction. Lit `used_quotes` (RQ précédentes) sans l'écrire."""
        with progress_lock:
            progress["done"] += 1
            print(f"[preuves] {progress['done']}/{total} : {rq.identifier} × {doc.paper_id}", file=sys.stderr, flush=True)
        chunks = document_chunks(doc, chunk_size, chunk_overlap)
        if not chunks:
            return None
        # Trace du couple, lue par le rapport et l'interface (suivi du RAG : sélection, rejets, causes).
        trace = {
            "rq_id": rq.identifier,
            "paper_id": doc.paper_id,
            "source": "abstract" if doc.paper_id in (abstract_only or set()) else "fulltext",
            "chunks_total": len(chunks),
            "retrieval_calls": 0,
            "proposals": 0, "evidence_ids": [], "outcome": "no_passage",
        }
        if failures.tripped:
            trace.update(outcome="skipped", error="Non tenté : erreurs répétées sur les couples précédents.")
            return trace, [], [], {}
        try:
            state = run_adaptive_retrieval(
                rq.question, facets, chunks, tools, decider, k=k,
                max_iterations=max_iterations, memory_limit=memory_limit,
            )
            trace.update({
                "status": state.status,
                "retrieval_calls": state.retrieval_calls,
                "searches": [{"tool": e.tool, "query": e.query[:200], "found": e.found} for e in state.trace],
                "covered_facets": state.covered_facets,
                "missing_facets": state.missing_facets,
                "selected": [{"chunk_id": c["chunk_id"], "page": c["page"], "section": c.get("section", ""),
                              "score": round(c.get("retrieval_score", 0.0), 3)} for c in state.selected_chunks],
            })
            if not state.selected_chunks:
                failures.success()
                return trace, [], [], {}
            kept, refused = extract_pair_evidence(
                rq.identifier, doc.paper_id, rq.question, state.selected_chunks, extractor,
                min_quote_words=min_quote_words, max_evidence=max_evidence_per_pair, used_quotes=used_quotes,
                review_policy=review_policy,
            )
        except Exception as exc:  # noqa: BLE001 - échec isolé au couple : les autres continuent
            entry = failures.record("evidence", exc, rq_id=rq.identifier, paper_id=doc.paper_id)
            trace.update(outcome="error", error=entry["error"])
            return trace, [], [], {}
        failures.success()
        trace["outcome"] = None  # complété à l'assemblage
        return trace, kept, refused, {c["chunk_id"]: c.get("section", "") for c in state.selected_chunks}

    for rq in questions:
        if known_facets and rq.identifier in known_facets:  # 2e passage (rétroaction) : pas de nouvel appel LLM
            facets = known_facets[rq.identifier]
        else:
            try:
                facets = facet_provider(rq.identifier, rq.question)
            except Exception as exc:  # noqa: BLE001 - repli local : facettes génériques
                failures.record("facets", exc, counts=False, rq_id=rq.identifier)
                facets = default_facet_provider(rq.identifier, rq.question)
        facets_by_rq[rq.identifier] = facets
        # Requêtes complémentaires : termes anglais du plan + requête conseillée de chaque facette.
        extra = [*(retrieval_queries or {}).get(rq.identifier, []), *(f.query_hint for f in facets)]
        tools = evidence_tools(embeddings, extra, retrieval, rerank_query=rq.question)
        # Les études d'une même RQ sont indépendantes : traitées en parallèle (appels LLM), assemblées dans
        # l'ordre des documents (identifiants E1, E2… et traces identiques au traitement séquentiel).
        # Les RQ restent séquentielles : la règle des phrases déjà retenues dépend des RQ précédentes.
        if max_workers <= 1 or len(documents) <= 1:
            results = [process(rq, facets, tools, doc) for doc in documents]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(lambda doc: process(rq, facets, tools, doc), documents))
        for doc, result in zip(documents, results):
            if result is None:
                continue
            trace, kept, refused, sections = result
            traces.append(trace)
            if trace["outcome"] is not None:  # erreur, non tenté ou aucun passage : rien à assembler
                continue
            rejected += refused
            for verified in kept:
                used_quotes.setdefault(match_key(verified.supporting_quote), rq.identifier)
                items.append(
                    to_evidence_item(f"E{len(items) + 1}", rq, doc, verified, facets, paper_urls=paper_urls,
                                     paper_years=paper_years, abstract_only=abstract_only)
                )
                trace["evidence_ids"].append(items[-1].id)
                trace.setdefault("evidence_sections", []).append(sections.get(verified.chunk_id, ""))
            trace["proposals"] = len(kept) + sum(r["status"] != "no_evidence" for r in refused)
            trace["outcome"] = ("evidence" if kept else "abstained" if any(r["status"] == "no_evidence" for r in refused)
                                else "rejected")
            trace["causes"] = [{"status": r["status"], "reason": r["reason"]} for r in refused]
    return EvidenceOutcome(items, rejected, traces, facets_by_rq, failures.entries)


def make_evidence_repairer(
    documents: list[SourceDocument],
    questions,
    evidence: list[EvidenceItem],
    *,
    embeddings,
    extractor,
    facets_by_rq: dict[str, list[EvidenceFacet]],
    decider=controlled_decider,
    retrieval_queries: dict[str, list[str]] | None = None,
    paper_urls: dict[str, str] | None = None,
    paper_years: dict[str, int | None] | None = None,
    abstract_only: set[str] | None = None,
    k: int = EVIDENCE_TOP_K,
    max_iterations: int = 2,
    memory_limit: int = 4,
    chunk_size: int = EVIDENCE_CHUNK_SIZE,
    chunk_overlap: int = EVIDENCE_CHUNK_OVERLAP,
    min_quote_words: int = MIN_QUOTE_WORDS,
    retrieval: RetrievalConfig | None = None,
) -> Callable[[dict], EvidenceItem | None]:
    """Réparation `quality→rag` : une NOUVELLE recherche pour une affirmation que Quality juge non soutenue.

    Même étude, même RQ, contexte élargi (k et mémoire doublés) ; les phrases déjà retenues pour ce couple
    sont masquées dans le contexte montré au modèle, qui doit donc en proposer une autre. La nouvelle
    citation passe par la même vérification mot pour mot. Un appel d'extraction par affirmation signalée.
    """
    documents_by_id = {doc.paper_id: doc for doc in documents}
    questions_by_id = {q.identifier: q for q in questions}
    evidence_by_id = {item.id: item for item in evidence}

    def repair(claim: dict) -> EvidenceItem | None:
        old = [evidence_by_id[eid] for eid in claim.get("evidence_ids", []) if eid in evidence_by_id]
        rq = questions_by_id.get(claim.get("rq_id", ""))
        if not old or rq is None or (doc := documents_by_id.get(old[0].paper_id)) is None:
            return None
        chunks = document_chunks(doc, chunk_size, chunk_overlap)
        if not chunks:
            return None
        facets = facets_by_rq.get(rq.identifier, [])
        extra = [*(retrieval_queries or {}).get(rq.identifier, []), *(f.query_hint for f in facets)]
        state = run_adaptive_retrieval(
            rq.question, facets, chunks, evidence_tools(embeddings, extra, retrieval, rerank_query=rq.question), decider,
            k=2 * k, max_iterations=max_iterations, memory_limit=2 * memory_limit,
        )
        if not state.selected_chunks:
            return None
        hidden = {match_key(item.text) for item in evidence
                  if item.paper_id == doc.paper_id and item.rq_id == rq.identifier}
        hidden |= {match_key(item.text) for item in old}
        kept, _ = extract_pair_evidence(
            rq.identifier, doc.paper_id, rq.question, state.selected_chunks, extractor,
            min_quote_words=min_quote_words, max_evidence=1, hidden_quotes=hidden,
        )
        kept = [v for v in kept if match_key(v.supporting_quote) not in hidden]
        if not kept:
            return None
        return to_evidence_item("E0", rq, doc, kept[0], facets, paper_urls=paper_urls,
                                paper_years=paper_years, abstract_only=abstract_only)

    return repair




def rag_payload(outcome: EvidenceOutcome) -> dict:
    """Preuves, rejets et traces au format de `slr_evidence.json` (lu par le rapport et l'interface)."""
    return {"evidence": [e.model_dump() for e in outcome.items], "rejected": outcome.rejected, "traces": outcome.traces,
            "errors": outcome.errors}
