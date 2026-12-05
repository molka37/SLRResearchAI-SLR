"""Décomposition des RQ en concepts (appel LLM structuré) et normalisation déterministe."""

from __future__ import annotations

import json
import re
import sys

from pydantic import BaseModel, Field, field_validator

from slrresearch.protocol.query_planning.boolean import normalize, sanitize_term
from slrresearch.protocol.query_planning.models import Concept, ConceptRole, RQConceptMap

# Mots isolés trop génériques pour discriminer en recherche bibliographique.
GENERIC_SINGLE_WORDS = frozenset(
    "impact impacts effect effects approach approaches method methods study studies analysis system "
    "systems technique techniques model models data application applications review use using "
    "improvement performance result results research paper work framework solution solutions "
    "process technology technologies problem issue".split()
)
# Seuil de LONGUEUR D'EXPRESSION (pas de troncature) : au-delà, c'est une phrase, pas un terme.
MAX_PHRASE_WORDS = 8


class QueryPlanningError(RuntimeError):
    """Le plan de requêtes ne peut pas être produit de façon fiable."""


class CallBudgetExceeded(RuntimeError):
    """Le plafond d'appels LLM du mode live a été atteint : on s'arrête plutôt que de consommer du quota."""


class RQDecomposition(BaseModel):
    """Concepts d'une RQ tels que renvoyés par le LLM. La question n'est plus recopiée par le modèle : le
    texte des RQ (français, apostrophes, espaces insécables) était le passage où le JSON se cassait, et
    `normalize_decomposition` reprend de toute façon la question validée. Un ancien JSON qui la contient
    reste accepté (réponses enregistrées)."""

    rq_id: str = Field(pattern=r"^RQ[0-9]+$")
    question: str = ""
    concepts: list[Concept] = Field(min_length=1)


class Decomposition(BaseModel):
    """Schéma de sortie exigé du LLM."""

    rqs: list[RQDecomposition] = Field(min_length=1)

    @field_validator("rqs", mode="before")
    @classmethod
    def _drop_non_objects(cls, value):
        """gpt-oss intercale parfois des chaînes vides entre les RQ (`[{…}, "", {…}]`, run live du 2026-12-04) :
        on les ignore. Une RQ vraiment absente reste refusée par `normalize_decomposition`."""
        if isinstance(value, list):
            return [item for item in value if not (isinstance(item, str) and not item.strip())]
        return value


def build_decomposition_prompt(topic: str, questions) -> str:
    rq_lines = "\n".join(f"{q.identifier}. {q.question}" for q in questions)
    return f"""You are an information-retrieval specialist preparing bibliographic searches for a systematic literature review.
The topic and research questions may be written in French or another language: ALWAYS reason about them and write ALL search terms in ENGLISH, the main language of indexed scientific literature. Keep the meaning of each research question.

Topic: {topic}
Research questions:
{rq_lines}

For EACH research question, decompose it into scientific concepts and return a JSON object:
{{"rqs": [{{"rq_id": "RQ1", "concepts": [
  {{"label": "<canonical concept name>", "facet": "<technology|task|outcome|data|method|context|baseline>",
    "role": "<essential|complementary|contextual>",
    "terms": ["<canonical term>", "<synonym>", "<acronym>", "<expanded form>", "..."],
    "specialized_terms": ["<narrower technical terms used in publications>"],
    "french_terms": []}}]}}]}}

Rules:
- role=essential: without this concept a paper cannot answer the RQ (usually the technology, the studied task/domain, and the measured outcome when the RQ is about it). role=complementary: refines or widens (methods, data types, baselines). role=contextual: application setting (industry sector, environment).
- facet=context is for the application setting, facet=method for models/algorithms/techniques, facet=baseline for the compared conventional approach, facet=outcome for what is measured.
- terms: 2-6 equivalent expressions used in academic titles/abstracts: synonyms, spelling variants, singular/plural when it matters, each acronym AND its expanded form. Put the most standard term first. Use the same label and terms for a concept shared by several RQs.
- specialized_terms: narrower technical vocabulary (e.g. specific model families). Leave empty if none truly exist. Do NOT invent terminology to add variety.
- Never use one generic word alone (e.g. "impact", "approach", "method", "data", "model", "performance") as a term; use a specific expression instead (e.g. "prediction accuracy").
- Never write a sentence as a term: 1 to 5 words per term, no quotation marks, no Boolean operators, no commas.
- french_terms: ONLY established French scientific equivalents that would find additional French-language literature, otherwise []. No literal word-by-word translations.
- Each RQ needs at least one essential concept. Cover every concept the RQ explicitly mentions.
- Identify each RQ by its rq_id only: do not copy the question text into the JSON.
Return ONLY the JSON object."""


def _clean_terms(terms: list[str], *, where: str, warnings: list[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for raw in terms:
        term = sanitize_term(raw)
        norm = normalize(term)
        if not norm or norm in seen:
            continue
        if norm.upper() in {"AND", "OR", "NOT"}:
            warnings.append(f"{where}: terme réservé ignoré « {raw} »")
        elif len(norm.split()) == 1 and norm in GENERIC_SINGLE_WORDS:
            warnings.append(f"{where}: terme trop générique retiré « {raw} »")
        elif len(norm.split()) > MAX_PHRASE_WORDS:
            warnings.append(f"{where}: expression de plus de {MAX_PHRASE_WORDS} mots retirée (non tronquée) « {raw} »")
        else:
            seen.add(norm)
            kept.append(term)
    return kept


def normalize_decomposition(decomposition: Decomposition, questions) -> tuple[list[RQConceptMap], list[str]]:
    """Nettoie les termes, impose une carte par RQ et au moins un concept essentiel exploitable."""
    warnings: list[str] = []
    by_id = {m.rq_id: m for m in decomposition.rqs}
    maps: list[RQConceptMap] = []
    for q in questions:
        raw = by_id.get(q.identifier)
        if raw is None:
            raise QueryPlanningError(f"Aucun concept retourné pour {q.identifier}")
        concepts: list[Concept] = []
        seen_labels: set[str] = set()
        for concept in raw.concepts:
            where = f"{q.identifier}/{concept.label}"
            terms = _clean_terms(concept.terms, where=where, warnings=warnings)
            if not terms:
                if concept.role == ConceptRole.ESSENTIAL:
                    raise QueryPlanningError(f"{where}: concept essentiel sans aucun terme exploitable")
                warnings.append(f"{where}: concept sans terme exploitable écarté")
                continue
            if concept.key in seen_labels:
                warnings.append(f"{where}: concept en double écarté")
                continue
            seen_labels.add(concept.key)
            general = {normalize(t) for t in terms}
            specialized = [t for t in _clean_terms(concept.specialized_terms, where=where, warnings=warnings) if normalize(t) not in general]
            french = _clean_terms(concept.french_terms, where=where, warnings=warnings)
            concepts.append(concept.model_copy(update={"terms": terms, "specialized_terms": specialized, "french_terms": french}))
        if not any(c.role == ConceptRole.ESSENTIAL for c in concepts):
            raise QueryPlanningError(f"{q.identifier}: aucun concept essentiel")
        maps.append(RQConceptMap(rq_id=q.identifier, question=q.question, concepts=concepts))
    return maps, warnings


# Le mode JSON de Groq (gpt-oss) échoue parfois de façon aléatoire (400 json_validate_failed, non retenté par
# core/retry) : sans second essai, tout le run perdait son plan de requêtes et son PICOC (run live du 2026-12-04).
JSON_ATTEMPTS = 2


def failed_generation(error: BaseException) -> str:
    """Texte que Groq a refusé (`failed_generation` d'une erreur 400 json_validate_failed), sinon chaîne vide."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and isinstance(inner.get("failed_generation"), str):
            return inner["failed_generation"]
    return ""


_MISSING_RQ_OPEN = re.compile(r'\]\s*,\s*"rq_id"')


def _collapse_whitespace(value):
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, list):
        return [_collapse_whitespace(v) for v in value]
    if isinstance(value, dict):
        return {k: _collapse_whitespace(v) for k, v in value.items()}
    return value


def parse_decomposition(text: str) -> Decomposition:
    """Lit la décomposition dans un texte de réponse. Tolère les caractères de contrôle dans les chaînes
    (`strict=False`) : gpt-oss écrit parfois un retour à la ligne brut dans un label (« generative AI\\nmodels »,
    run live du 2026-12-05), ce que le mode JSON de Groq refuse à chaque essai (température 0)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Aucun objet JSON dans la réponse")
    body = text[start : end + 1]
    try:
        payload = json.loads(body, strict=False)
    except json.JSONDecodeError:
        # Même run : à chaque essai, gpt-oss fermait la liste au lieu d'ouvrir la RQ suivante
        # (`}]}],"rq_id":"RQ3"` au lieu de `}]},{"rq_id":"RQ3"`). Réparation tentée seulement en second recours,
        # car `],"rq_id"` est valide si rq_id n'est pas la première clé de l'objet.
        payload = json.loads(_MISSING_RQ_OPEN.sub(',{"rq_id"', body), strict=False)
    return Decomposition.model_validate(_collapse_whitespace(payload))


def _uses_json_mode(model) -> bool:
    """Vrai si le modèle (ou celui qu'il enrobe) est réglé en mode JSON, incompatible avec l'appel d'outil."""
    for candidate in (model, getattr(model, "model", None)):
        kwargs = getattr(candidate, "model_kwargs", None)
        if isinstance(kwargs, dict) and kwargs.get("response_format"):
            return True
    return False


def decompose_research_questions(model, topic: str, questions) -> tuple[list[RQConceptMap], list[str]]:
    """Appelle le LLM (sortie structurée, repli JSON), puis normalise. Lève QueryPlanningError."""
    if not questions:
        raise QueryPlanningError("Au moins une RQ validée est nécessaire")
    if not str(topic).strip():
        raise QueryPlanningError("Sujet vide")
    prompt = build_decomposition_prompt(topic, questions)
    decomposition = None
    if not _uses_json_mode(model):  # en mode JSON, Groq refuse l'appel d'outil : inutile de le tenter
        try:
            result = model.with_structured_output(Decomposition).invoke(prompt)
            decomposition = Decomposition.model_validate(result)
        except Exception as exc:  # noqa: BLE001 - tool_use_failed, schéma invalide, etc.
            print(f"[query_planning] sortie structurée refusée ({type(exc).__name__}) : repli JSON", file=sys.stderr)
    if decomposition is None:
        json_prompt = prompt + "\nReturn ONLY the JSON object, no text around it."
        for attempt in range(1, JSON_ATTEMPTS + 1):
            text = ""
            try:
                raw = model.invoke(json_prompt)
                text = str(raw.content)
                decomposition = parse_decomposition(text)
                break
            except CallBudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001 - JSON invalide (dont 400 json_validate_failed), quota, réseau
                forget = getattr(model, "forget", None)
                if callable(forget):  # une réponse inexploitable ne doit pas être relue du cache au prochain essai
                    forget(json_prompt)
                rejected = failed_generation(error)
                if text:  # réponse acceptée par Groq mais illisible pour nous : trace complète pour en voir la cause
                    print(f"[query_planning] réponse illisible ({len(text)} car.) : {text}", file=sys.stderr)
                if rejected:
                    try:  # Groq refuse un retour à la ligne brut dans une chaîne ; le reste est souvent exploitable
                        decomposition = parse_decomposition(rejected)
                        print(f"[query_planning] réponse refusée par Groq récupérée ({len(rejected)} car.)",
                              file=sys.stderr)
                        break
                    except Exception:  # noqa: BLE001 - vraiment inexploitable : on garde la trace complète
                        print(f"[query_planning] failed_generation ({len(rejected)} car.) : {rejected}", file=sys.stderr)
                if attempt == JSON_ATTEMPTS:
                    unread = rejected or text
                    detail = f"fin de la réponse inexploitable « …{unread[-160:]} » ; " if unread else ""
                    raise QueryPlanningError(f"Décomposition des RQ invalide : {detail}{error}") from error
                print(f"[query_planning] réponse JSON inexploitable ({type(error).__name__}) : "
                      f"nouvel essai {attempt + 1}/{JSON_ATTEMPTS}", file=sys.stderr)
    return normalize_decomposition(decomposition, questions)
