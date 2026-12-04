"""Extracteur par NUMÉRO de phrase : la citation est toujours exacte.

Problème observé en live : un petit modèle (qwen2.5:3b) recopie mal la phrase demandée
(reformule, tronque, traduit) et 37 propositions sur 42 étaient rejetées par la vérification.

Ici le modèle ne recopie plus rien : on lui présente les phrases du contexte numérotées,
il renvoie un NUMÉRO, et le code retrouve la phrase exacte. La citation est donc, par
construction, un extrait mot pour mot du chunk dont elle provient. Le modèle garde le rôle
qui lui convient (choisir la phrase qui répond à la question) ; la vérification reste en
place derrière, sans changement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field

from slrresearch.core.untrusted import looks_like_injection
from slrresearch.documents.text_cleaning import garbled_ratio, reference_density
from slrresearch.rag.rag_models import ProposedEvidence

BLOCK = re.compile(r"\[PAPER (?P<paper>[^\]]+)\] \[CHUNK (?P<chunk>[^\]]+)\] \[PAGE (?P<page>\d+)\]\n", re.S)
CHUNK_NUMBER = re.compile(r"_c(\d+)$")

MIN_WORDS = 8
MAX_WORDS = 70
MAX_SENTENCES = 40

# Abréviations qui se terminent par un point sans finir la phrase.
_ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "Fig.", "Figs.", "Tab.", "vs.", "approx.", "No.", "Dr.", "cf.", "Eq.", "Ref.")
_PLACEHOLDER = "\u2063"  # séparateur invisible, remis en « . » après le découpage
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'\u201c])")
_REFERENCE_LIKE = re.compile(r"doi\.org|https?://|\bdoi:|\d{4};\d+:\d+|\bPMID\b", re.I)
# Entrée de bibliographie : la phrase commence par un auteur (« Matsui, K. et al. », « Cohen AM, »).
_STARTS_WITH_AUTHOR = re.compile(r"^(?:\d{1,3}[.\])]\s+)?[A-Z][A-Za-zÀ-ÿ'’\-]+(?:,\s(?:[A-Z]\.\s?){1,3}|\s[A-Z]{1,3},)")
# Rubriques administratives : jamais une preuve scientifique.
_BOILERPLATE = re.compile(
    r"^(?:Keywords?|Key\s?words|Abbreviations|Funding|Financial declaration|Competing interests|Conflicts? of interest"
    r"|Acknowledge?ments?|Author contributions|Data availability|Availability of data|Ethics approval|Consent for publication"
    r"|Supplementary|Publisher['’]s Note|Correspondence)\b",
    re.I,
)
# Bruit en tête de phrase : appels de note collés (« 13 - 1 5 Errors… ») ou titre de section numéroté
# (« 5 Conclusions The use… »). On ne retire qu'un PRÉFIXE : la phrase reste un extrait exact du chunk.
_LEADING_CALLS = re.compile(r"^(?:[\d\s,;–\-]*\d[\d\s,;–\-]*)\s+(?=[A-Z])")
_LEADING_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:Introduction|Background|Methods?|Materials and methods|Results|Discussion|Conclusions?|Limitations)\s+(?=[A-Z])"
)
# Titre en CAPITALES collé à la phrase (« CONCLUSION AND OUTLOOK In summary… », vu en live le 29/11/2026) :
# au moins deux lettres majuscules par mot, suivi d'un mot à majuscule initiale puis minuscule.
_LEADING_CAPS_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:INTRODUCTION|BACKGROUND|METHODOLOGY|METHODS?|RESULTS|DISCUSSION|CONCLUSIONS?|LIMITATIONS"
    r"|EVALUATION|USE-CASE|CASE STUDY)(?:\s+(?:AND|&)\s+[A-Z]{2,}(?:\s+[A-Z]{2,})*)?\s+(?=[A-Z][a-z])"
)


class SentencePick(BaseModel):
    """Réponse du modèle : un numéro de phrase (0 = aucune ne convient) et une réponse courte."""

    sentence_id: int = Field(ge=0, description="Numéro de la phrase qui répond le mieux, 0 si aucune.")
    answer: str = Field(default="", description="1 à 2 phrases qui répondent à la question, à partir de cette phrase.")


class SentencePicks(BaseModel):
    """Réponse du modèle en mode multiple : jusqu'à N phrases distinctes (liste vide = aucune ne convient)."""

    picks: list[SentencePick] = Field(default_factory=list, description="Phrases retenues, la meilleure d'abord.")


@dataclass(frozen=True)
class Candidate:
    number: int
    text: str
    paper_id: str
    chunk_id: str
    page: int


def split_sentences(text: str) -> list[str]:
    """Découpe en phrases en protégeant les abréviations (« et al. », « Fig. »…)."""
    protected = text
    for abbreviation in _ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", _PLACEHOLDER))
    parts = _SENTENCE_END.split(" ".join(protected.split()))
    return [part.replace(_PLACEHOLDER, ".").strip() for part in parts if part.strip()]


# Phrase qui résume un AUTRE travail : appel numérique « [36] », « [12, 14] », ou phrase qui
# commence par un pronome renvoyant à d'autres auteurs (« They also… like that of Guo et al. »).
_BRACKET_CITATION = re.compile(r"\[\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\]")
# Citation auteur-année : « (Noy und Zhang 2023) », « (Smith et al., 2020; Lee 2019) », « Smith et al. (2020) »
# (rejeu live du 01/12/2026 : « independent studies… (Noy und Zhang 2023) » retenue comme preuve de l'article).
_NAME = r"[A-Z][A-Za-zÀ-ÿ'’\-]+"
_AUTHOR_YEAR_CITATION = re.compile(
    rf"\({_NAME}(?:\s+(?:et\s+al\.?|and|und|&)(?:\s+{_NAME})?)?,?\s+(?:19|20)\d{{2}}[a-z]?(?:\s*[;,][^)]*)?\)"
    rf"|\b{_NAME}\s+et\s+al\.?,?\s+\((?:19|20)\d{{2}}[a-z]?\)"
)
# Une citation auteur-année sert aussi à créditer un outil employé par l'article (« powered by the Llama-2-70b
# model (Touvron et al. 2023) ») : seule une phrase qui RAPPORTE un autre travail est écartée.
_REPORTS_OTHER_WORK = re.compile(
    r"\b(?:stud(?:y|ies)|research(?:ers)?|literature|surveys?|reviews?|authors|previous(?:ly)?|prior|existing"
    r"|show(?:s|ed|n)?|found|report(?:s|ed)?|demonstrat(?:e|es|ed)|confirm(?:s|ed)?|according)\b",
    re.I,
)
_CONTEXT_START = re.compile(r"^(?:They|Their|These authors|Those authors|He|She)\b")
# Appels de note restés AU MILIEU de la phrase (« scores 10- 1 2 and LLM ») : on ne peut pas les
# retirer (la citation doit rester un extrait exact), donc on écarte la phrase.
_INLINE_CALLS = re.compile(r"\b\d{1,3}\s?[-–]\s?\d(?:\s\d)+\b")


# La phrase parle de L'ÉTUDE elle-même : un appel « [12] » y sert à comparer, pas à rapporter un autre travail.
_OWN_WORK = re.compile(
    r"(?<!\w)(?:we|our|ours|this (?:study|paper|work|article|research|investigation)|the present (?:study|work|paper)"
    r"|the proposed (?:method|approach|framework|model|system)|in this (?:study|paper|work))(?!\w)",
    re.I,
)


def cites_other_work(sentence: str) -> bool:
    """Vrai pour une phrase de contexte qui rapporte le résultat d'un autre article.

    Une phrase avec un appel numérique « [36] », ou auteur-année « (Smith et al., 2020) » qui rapporte
    un autre travail (« studies… show »), est écartée,
    SAUF si elle porte sur l'étude elle-même (« Our model reduced downtime by 23 %, compared with 15 % in [12] ») : c'est alors un résultat de
    l'article, que l'ancien filtre faisait disparaître.
    """
    if _CONTEXT_START.match(sentence):
        return True
    cited = _BRACKET_CITATION.search(sentence) or (
        _AUTHOR_YEAR_CITATION.search(sentence) and _REPORTS_OTHER_WORK.search(sentence))
    return bool(cited) and not _OWN_WORK.search(sentence)


def trim_noise(sentence: str) -> str:
    """Retire les appels de note et titres de section collés en tête de phrase."""
    previous = None
    while previous != sentence:
        previous = sentence
        sentence = _LEADING_CAPS_HEADING.sub("", _LEADING_HEADING.sub("", _LEADING_CALLS.sub("", sentence))).strip()
    return sentence


def looks_like_citation(sentence: str) -> bool:
    """Vrai pour une entrée de bibliographie ou une rubrique administrative.

    Un résultat qui CITE un travail (« … according to Smith et al. 2023 ») reste exploitable ;
    ce qui est écarté, c'est la référence elle-même : elle donne le titre d'un AUTRE article,
    que le modèle prenait pour un résultat de l'article étudié.
    """
    return bool(
        _STARTS_WITH_AUTHOR.match(sentence)
        or _BOILERPLATE.match(sentence)
        or reference_density(sentence) >= 15
    )


def _is_usable(sentence: str) -> bool:
    words = sentence.split()
    return (
        MIN_WORDS <= len(words) <= MAX_WORDS
        and not _REFERENCE_LIKE.search(sentence)
        and not looks_like_citation(sentence)
        and not cites_other_work(sentence)
        and not _INLINE_CALLS.search(sentence)
        and garbled_ratio(sentence) < 0.1
        and sum(ch.isalpha() for ch in sentence) / len(sentence) > 0.6
        # Une consigne adressée au modèle n'est jamais une preuve : elle n'est pas proposée au LLM.
        and not looks_like_injection(sentence)
    )


def candidate_sentences(context: str, limit: int = MAX_SENTENCES) -> list[Candidate]:
    """Phrases exploitables du contexte, numérotées à partir de 1, avec leur provenance.

    Un chunk coupe le texte à des positions arbitraires : on écarte donc le premier fragment
    d'un chunk qui ne commence pas la page (suite d'une phrase) et le dernier s'il n'est pas
    terminé, pour ne jamais proposer une demi-phrase comme preuve.
    """
    marks = list(BLOCK.finditer(context))
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(context)
        sentences = split_sentences(context[mark.end():end])
        number = CHUNK_NUMBER.search(mark["chunk"])
        if sentences and number and int(number.group(1)) > 1:
            sentences = sentences[1:]
        if sentences and not sentences[-1].rstrip().endswith((".", "!", "?", ")", "]")):
            sentences = sentences[:-1]
        for sentence in map(trim_noise, sentences):
            if _is_usable(sentence) and sentence not in seen:
                seen.add(sentence)
                candidates.append(Candidate(len(candidates) + 1, sentence, mark["paper"], mark["chunk"], int(mark["page"])))
                if len(candidates) >= limit:
                    return candidates
    return candidates


def build_prompt(question: str, candidates: list[Candidate], max_picks: int = 1) -> str:
    listing = "\n".join(f"[{c.number}] {c.text}" for c in candidates)
    if max_picks > 1:
        what = f"jusqu'à {max_picks} preuves DISTINCTES"
        choose = (f"Choisis au plus {max_picks} NUMÉROS de phrases qui répondent à la question, la meilleure d'abord ;\n"
                  "une 2e phrase seulement si c'est elle-même un RÉSULTAT ou une CONCLUSION des auteurs (les deux\n"
                  "premiers types ci-dessous) qui apporte un autre résultat (pas une redite) ; sinon, une seule phrase.")
        # Ne pas décrire la sortie comme du JSON (« liste d'objets {sentence_id, answer} ») : gpt-oss l'écrivait
        # alors en texte au lieu d'appeler l'outil (400 tool_use_failed sur 18 couples sur 18, live du 27/11/2026).
        output = "Remplis le champ picks avec les phrases retenues (numéro et réponse) ; laisse-le vide si aucune ne répond."
        none = ("- Laisse picks vide si AUCUNE phrase ne traite de l'aspect demandé : c'est préférable à une phrase\n"
                "  hors sujet.")
    else:
        what, output = "UNE preuve", "Réponds par sentence_id (un entier) et answer."
        choose = "Choisis le NUMÉRO de la phrase qui répond le mieux à la question."
        none = ("- Réponds sentence_id = 0 si AUCUNE phrase ne traite de l'aspect demandé : c'est préférable à une\n"
                "  phrase hors sujet.")
    # Abstentions excessives mesurées en live (29/11/2026) : sur 5 couples annotés manqués, la phrase-réponse
    # figurait 5 fois sur 5 parmi les candidates ; le modèle refusait les réponses PARTIELLES ou qualitatives
    # (bénéfice annoncé dans un résumé, limite des approches traditionnelles opposée à la proposition).
    return f"""Tu aides à extraire {what} d'un article scientifique (en anglais).
Question de recherche : {question}

Voici des phrases extraites de l'article, numérotées :
{listing}

{choose}
- Une preuve n'a pas à répondre ENTIÈREMENT à la question : une réponse partielle suffit si elle porte
  sur l'aspect précis demandé (le même résultat, la même technique, la même comparaison).
- Comptent comme preuves, du plus fort au plus faible : un RÉSULTAT chiffré de l'étude ; une conclusion
  des auteurs sur leur propre étude ; un apport, un mécanisme ou un bénéfice que les auteurs attribuent à
  leur propre approche (fréquent quand seul le résumé est disponible) ; une limite des approches
  traditionnelles que l'article oppose explicitement à sa proposition, si la question porte sur cette
  comparaison.
- Ne compte PAS : une phrase sur un autre aspect que celui demandé (par exemple la satisfaction des
  utilisateurs quand la question porte sur le coût), le contexte général sans lien avec la
  question, une simple description de la méthode.
- Une phrase qui résume un AUTRE travail (titre d'article cité, « previous studies showed… »)
  n'est pas une preuve de cet article.
{none}
- answer : 1 à 2 phrases en français, fidèles à la phrase choisie : garde les chiffres exacts,
  n'ajoute ni comparaison, ni généralisation, ni interprétation (« biais », « amélioration »…)
  que la phrase ne contient pas.
{output}"""


def build_sentence_extractor(model, max_picks: int = 1) -> Callable[[str, str], "ProposedEvidence | list[ProposedEvidence]"]:
    """Extracteur compatible avec `evidence_stage` : (question, contexte) -> ProposedEvidence.

    Avec `max_picks > 1`, le modèle choisit jusqu'à N phrases en UN appel et l'extracteur renvoie une
    liste (vide = abstention). Chaque citation reste, par construction, une phrase exacte du contexte.
    """
    if max_picks > 1:
        return _build_multi_extractor(model, max_picks)
    structured = model.with_structured_output(SentencePick)

    def extract(question: str, context: str) -> ProposedEvidence:
        marks = list(BLOCK.finditer(context))
        if not marks:
            raise ValueError("Contexte sans passage exploitable")
        first = marks[0]
        empty = dict(paper_id=first["paper"], chunk_id=first["chunk"], page=int(first["page"]))
        candidates = candidate_sentences(context)
        if not candidates:
            return ProposedEvidence(answer="Aucune phrase exploitable dans le contexte.", supporting_quote="", **empty)
        try:
            pick = SentencePick.model_validate(structured.invoke(build_prompt(question, candidates)))
        except ValueError:
            return ProposedEvidence(answer="Réponse du modèle invalide.", supporting_quote="", **empty)
        chosen = next((c for c in candidates if c.number == pick.sentence_id), None)
        if chosen is None:  # 0 = aucune phrase pertinente, ou numéro inexistant
            return ProposedEvidence(answer=pick.answer or "Aucune phrase pertinente.", supporting_quote="", **empty)
        return ProposedEvidence(
            answer=pick.answer.strip() or chosen.text,
            supporting_quote=chosen.text,
            paper_id=chosen.paper_id,
            chunk_id=chosen.chunk_id,
            page=chosen.page,
        )

    return extract


def _build_multi_extractor(model, max_picks: int) -> Callable[[str, str], list[ProposedEvidence]]:
    structured = model.with_structured_output(SentencePicks)

    def extract(question: str, context: str) -> list[ProposedEvidence]:
        if not BLOCK.search(context):
            raise ValueError("Contexte sans passage exploitable")
        candidates = candidate_sentences(context)
        if not candidates:
            return []
        try:
            picks = SentencePicks.model_validate(structured.invoke(build_prompt(question, candidates, max_picks))).picks
        except ValueError:
            return []
        by_number = {c.number: c for c in candidates}
        chosen: list[ProposedEvidence] = []
        for pick in picks:
            candidate = by_number.get(pick.sentence_id)  # 0 ou numéro inexistant : ignoré
            if candidate is None or any(p.supporting_quote == candidate.text for p in chosen):
                continue
            chosen.append(ProposedEvidence(
                answer=pick.answer.strip() or candidate.text, supporting_quote=candidate.text,
                paper_id=candidate.paper_id, chunk_id=candidate.chunk_id, page=candidate.page,
            ))
            if len(chosen) >= max_picks:
                break
        return chosen

    return extract
