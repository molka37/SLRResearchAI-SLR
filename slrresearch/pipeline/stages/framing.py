"""Cadrage (TD01 + TD02) : sujet → questions de recherche validées → concepts et plan de recherche."""

from __future__ import annotations

import re
import sys

from pydantic import BaseModel, Field, field_validator

from slrresearch.protocol.handoff import EXPECTED_TOOLS, ResearchQuestionArtifact, SearchPlanArtifact
from slrresearch.protocol.query_planning import QueryPlan, picoc_from_plan, to_legacy_queries
from slrresearch.protocol.search_plan import (
    SEARCH_CONCEPTS,
    build_few_shot_prompt,
    build_queries,
    run_controlled_workflow,
)
from slrresearch.search.policies import extract_json_object


class HumanReviewRequired(RuntimeError):
    """Le workflow contrôlé s'abstient : un humain doit intervenir."""



# Le TD02 produit les clés scholar/ieee/acm ; le TD03 attend openalex/crossref/
# semantic_scholar (handoff.EXPECTED_TOOLS). Ce mapping explicite répare cet écart.
ENGINE_MAP = {"scholar": "openalex", "ieee": "crossref", "acm": "semantic_scholar"}


MAX_TERM_WORDS = 4


def _short_terms(terms: list[str]) -> list[str]:
    """Termes courts et uniques : une phrase longue ne matche rien dans les API."""
    seen, out = set(), []
    for term in terms:
        term = " ".join(str(term).split()[:MAX_TERM_WORDS]).strip(" \"'")
        if term and term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out


METRIC_WORDS = {"precision", "recall", "accuracy", "efficiency", "speed", "time", "cost", "factor", "factors",
                "strategy", "strategies", "performance", "effectiveness", "processing"}


def _drop_metrics(terms: list[str]) -> list[str]:
    """Les RQ parlent de précision / temps / efficacité : ce sont des résultats, pas des concepts de recherche."""
    kept = [t for t in terms if not (set(t.lower().split()) & METRIC_WORDS)]
    return kept or terms


class SearchConcepts(BaseModel):
    """Concepts de recherche spécifiques au sujet (termes anglais, courts)."""

    task: list[str] = Field(min_length=1, max_length=4)
    technology: list[str] = Field(min_length=1, max_length=4)

    @field_validator("task", "technology", mode="after")
    @classmethod
    def _shorten(cls, value):
        value = _drop_metrics(_short_terms(value))
        if not value:
            raise ValueError("Au moins un terme non vide")
        return value


def questions_stage(model, topic: str):
    """Few-shot (TD02) → validation regex+Pydantic → un seul repair → sinon humain."""
    text = str(model.invoke(build_few_shot_prompt(topic)).content).strip()
    outcome = run_controlled_workflow(model, text)
    if outcome.status == "human_required":
        raise HumanReviewRequired(f"Questions de recherche invalides : {outcome.error}")
    return outcome


_STOP = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with", "by", "using", "use"}
_GENERIC_TASKS = {"systematic review", "systematic reviews", "literature review", "review"}


def _on_topic_tasks(tasks: list[str], topic: str) -> list[str]:
    """Écarte les termes de tâche hors sujet (« data extraction » pour un sujet de screening) et le
    terme générique « systematic review », qui noyait la requête OpenAlex. Repli : liste d'origine."""
    topic_words = {w for w in re.findall(r"[a-z]+", topic.lower()) if w not in _STOP}
    stem = lambda w: w[:5]
    topic_stems = {stem(w) for w in topic_words}
    kept = [
        t for t in tasks
        if t.lower().strip() not in _GENERIC_TASKS
        and any(stem(w) in topic_stems for w in re.findall(r"[a-z]+", t.lower()) if w not in _STOP)
    ]
    return kept or tasks


def derive_concepts(model, topic: str, questions) -> dict[str, list[str]]:
    """Le TD02 fixe SEARCH_CONCEPTS pour un seul sujet ; on les dérive du sujet."""
    prompt = (
        "Pour une revue systématique, donne les termes de recherche ANGLAIS "
        "(2 à 3 synonymes par liste) décrivant la tâche étudiée et la technologie.\n"
        "Chaque terme fait 1 à 3 MOTS maximum (ex. 'abstract screening', 'LLM'), "
        "jamais une phrase, et n'est pas le sujet recopié tel quel.\n"
        "IMPORTANT : dérive les termes du SUJET uniquement. 'task' = l'activité étudiée "
        "(ex. 'title and abstract screening', 'study selection'), 'technology' = l'outil "
        "(ex. 'large language model', 'LLM', 'GPT'). N'y mets JAMAIS de mesure ou de résultat "
        "(précision, efficacité, temps, vitesse, stratégie) et ne répète pas 'LLM' dans 'task'.\n"
        f"Sujet : {topic}\n"
        + "\n".join(f"{q.identifier}. {q.question}" for q in questions)
    )
    try:
        result = model.with_structured_output(SearchConcepts).invoke(prompt)
        concepts = SearchConcepts.model_validate(result)
    except Exception as exc:  # ex. Groq 400 tool_use_failed : le modèle répond en texte au lieu d'appeler l'outil
        print(f"[concepts] sortie structurée refusée ({type(exc).__name__}) : repli sur du JSON simple", file=sys.stderr)
        raw = model.invoke(
            prompt + '\nRéponds UNIQUEMENT par un objet JSON : {"task": ["..."], "technology": ["..."]}'
        )
        concepts = SearchConcepts.model_validate(extract_json_object(str(raw.content)))
    return {"task": _on_topic_tasks(concepts.task, topic), "technology": concepts.technology}


def build_boolean_query(concepts: dict[str, list[str]]) -> str:
    """Même règle que TD02/TODO 5 : AND entre concepts, OR entre couples."""
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    return " OR ".join(f'("{t}" AND "{x}")' for t in tasks for x in techs)


def build_grouped_query(concepts: dict[str, list[str]]) -> str:
    """OpenAlex : (tâche1 OR tâche2) AND (techno1 OR techno2).

    Plus strict que le produit croisé du TD02 : chaque article doit contenir une tâche ET une
    technologie, ce qui évite les clauses génériques (« summary review ») qui remontent du bruit.
    """
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    group = lambda terms: "(" + " OR ".join(f'"{t}"' for t in terms) + ")"
    return f"{group(tasks)} AND {group(techs)}"


def build_plain_query(concepts: dict[str, list[str]], topic: str = "") -> str:
    """Crossref / Semantic Scholar ignorent AND/OR et font une recherche floue.

    Le sujet lui-même est la meilleure requête (« title screen LLM » ramenait des écrans de
    télévision et des « Title Page »). À défaut de sujet : 1er terme de chaque concept.
    """
    if topic.strip():
        return topic.strip()
    tasks, techs = concepts.get("task", []), concepts.get("technology", [])
    if not tasks or not techs:
        raise ValueError("Il faut au moins une tâche et une technologie")
    return f"{tasks[0]} {techs[0]}"


def plan_screening_terms(query_plan: QueryPlan) -> dict[str, list[str]]:
    """Termes du filtre à règles tirés de la requête transversale. Les sigles de moins de 4 caractères sont
    écartés : le filtre cherche des sous-chaînes (« GAN » se trouve dans « organization »)."""
    return {"topic": [t for t in query_plan.topic_query.essential_terms if len(t) >= 4]}


def search_plan_stage(
    topic: str, questions, concepts: dict | None = None, query_plan: QueryPlan | None = None
) -> SearchPlanArtifact:
    if query_plan is not None:
        queries = to_legacy_queries(query_plan)  # champ historique dérivé du plan, un texte par moteur
    elif concepts is None or concepts == SEARCH_CONCEPTS:
        legacy = build_queries(questions)  # code du TD02, inchangé
        queries = {ENGINE_MAP[engine]: query for engine, query in legacy.items()}
    else:
        if not questions:
            raise ValueError("Au moins une RQ validée est nécessaire")
        concepts = {k: _short_terms(v) for k, v in concepts.items()}
        boolean, plain = build_grouped_query(concepts), build_plain_query(concepts, topic)
        queries = {engine: (boolean if engine == "openalex" else plain) for engine in EXPECTED_TOOLS}
    return SearchPlanArtifact(
        origin="slr_pipeline",
        produced_by="TD02",
        topic=topic,
        questions=[
            ResearchQuestionArtifact(identifier=q.identifier, question=q.question)
            for q in questions
        ],
        queries=queries,
        query_plan=query_plan,
        picoc=picoc_from_plan(query_plan) if query_plan is not None else None,
    )
