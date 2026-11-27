"""Découpage du texte en fenêtres de phrases entières, avec la section de l'article.

Le découpage du TD05 (`chunk_pages`) coupe tous les N caractères : chaque chunk commence et finit au milieu
d'une phrase. L'extracteur doit alors écarter ces demi-phrases, et une phrase plus longue que le
chevauchement qui tombe sur une frontière n'est complète dans AUCUN chunk : elle est perdue. Une phrase à
cheval sur deux pages l'est à coup sûr.

Ici :
1. chaque page est découpée en phrases (mêmes règles que l'extracteur) ;
2. une phrase coupée par un saut de page (fin de page sans ponctuation, page suivante en minuscule) est
   recollée et rattachée à la page où elle COMMENCE ;
3. les phrases sont regroupées en fenêtres d'au plus `max_chars` caractères ; la fenêtre suivante reprend
   les dernières phrases de la précédente (au moins `overlap_chars` caractères) ;
4. la section (résumé, introduction, méthodes, résultats, discussion, conclusion…) est détectée sur les
   titres et notée dans le chunk ; une fenêtre ne mélange jamais deux sections.

Une citation reste un extrait exact : le texte d'un chunk n'est que des phrases de la page, jointes par une
espace (la vérification compare via `match_key`, insensible aux espaces).
"""

from __future__ import annotations

import re

from slrresearch.rag.rag_models import Chunk
from slrresearch.rag.sentence_extractor import split_sentences

# Titre de section en tête de phrase (« 4 Results The model… », « INTRODUCTION The industrial… »).
_SECTION_WORDS = {
    "abstract": "abstract",
    "introduction": "introduction", "background": "introduction", "related work": "introduction",
    "state of the art": "introduction", "literature review": "introduction",
    "methods": "methods", "method": "methods", "methodology": "methods", "materials and methods": "methods",
    "experimental setup": "methods", "system architecture": "methods",
    "results": "results", "findings": "results", "evaluation": "results", "experiments": "results",
    "case study": "results", "use case": "results", "use-case": "results",
    "discussion": "discussion", "limitations": "discussion",
    "conclusion": "conclusion", "conclusions": "conclusion",
    "acknowledgement": "backmatter", "acknowledgements": "backmatter", "acknowledgment": "backmatter",
    "acknowledgments": "backmatter", "biographies": "backmatter", "references": "backmatter",
    "funding": "backmatter", "author contributions": "backmatter",
}
_HEADING = re.compile(
    r"^(?P<number>\d+(?:\.\d+)*\.?\s+)?(?P<word>"
    + "|".join(sorted((re.escape(w) for w in _SECTION_WORDS), key=len, reverse=True))
    + r")\b(?P<rest>.*)$",
    re.I | re.S,
)
_NUMBER_ONLY = re.compile(r"^\d+(?:\.\d+)*\.?$")
# Titre numéroté de premier niveau sans mot connu (« 4 A Capability-Gated Autonomy Framework ») : la
# section précédente est terminée, la nouvelle est inconnue (poids neutre).
_OTHER_HEADING = re.compile(r"^(?:[1-9]|1\d)\.?\s+(?:[A-Z][A-Za-z\-]|[A-Z]\s+[A-Z])")
_TERMINAL = (".", "!", "?", ")", "]", '"', "”")

# Poids appliqués au score de retrieval : une phrase de résultats répond plus souvent à une RQ qu'une
# phrase d'introduction (qui résume souvent d'AUTRES travaux) ; la bibliographie et les biographies jamais.
SECTION_WEIGHTS = {
    "abstract": 1.15, "introduction": 0.75, "methods": 0.9, "results": 1.3,
    "discussion": 1.15, "conclusion": 1.2, "backmatter": 0.3,
}


def heading_section(sentence: str, previous: str = "") -> str | None:
    """Section annoncée par un titre en tête de phrase, ou None.

    Un mot comme « Results » ou « Evaluation » n'est un titre que s'il est numéroté (« 4 Results »,
    ou phrase précédente réduite à « 4.3. »), écrit en capitales, ou directement suivi d'un mot à
    majuscule (titre collé au texte par l'extraction). « Results were similar… » n'en est pas un.
    """
    match = _HEADING.match(sentence.strip())
    if not match:
        return None
    word, rest = match["word"], match["rest"].lstrip(" :.-–")
    numbered = bool(match["number"]) or bool(_NUMBER_ONLY.match(previous.strip()))
    capitals = word.isupper() and len(word) > 3
    glued = bool(re.match(r"(?:[A-Z]|\d|$)", rest)) and not rest[:1].islower()
    if numbered or capitals or glued:
        return _SECTION_WORDS[word.casefold()]
    return None


def page_sentences(pages: list[str]) -> list[list[str]]:
    """Phrases de chaque page ; une phrase coupée par un saut de page est recollée sur sa page de départ."""
    result = [split_sentences(page) if page.strip() else [] for page in pages]
    for i in range(len(result) - 1):
        current, following = result[i], result[i + 1]
        if current and following and not current[-1].rstrip().endswith(_TERMINAL) and following[0][:1].islower():
            current[-1] = f"{current[-1]} {following.pop(0)}"
    return result


def chunk_sentences(paper_id: str, pages: list[str], max_chars: int = 1200, overlap_chars: int = 200) -> list[Chunk]:
    """Fenêtres de phrases entières (voir le docstring du module)."""
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("Il faut max_chars > 0 et 0 <= overlap_chars < max_chars")
    chunks: list[Chunk] = []
    section = ""
    previous = ""
    for page_number, sentences in enumerate(page_sentences(pages), 1):
        # (phrase, section) de la page, puis regroupement par sections contiguës.
        tagged: list[tuple[str, str]] = []
        for position, sentence in enumerate(sentences):
            found = heading_section(sentence, previous)
            if found is None and position > 0 and _OTHER_HEADING.match(sentence):
                found = ""  # en tête de page, un nombre est le plus souvent le numéro de page
            section = section if found is None else found
            tagged.append((sentence, section))
            previous = sentence
        groups: list[tuple[str, list[str]]] = []
        for sentence, name in tagged:
            if groups and groups[-1][0] == name:
                groups[-1][1].append(sentence)
            else:
                groups.append((name, [sentence]))
        number = 0
        for name, group in groups:
            for window in _windows(group, max_chars, overlap_chars):
                number += 1
                chunks.append(Chunk(paper_id=paper_id, chunk_id=f"{paper_id}_p{page_number}_s{number}",
                                    page=page_number, text=" ".join(window), section=name))
    return chunks


def _windows(sentences: list[str], max_chars: int, overlap_chars: int) -> list[list[str]]:
    windows: list[list[str]] = []
    start = 0
    while start < len(sentences):
        end, size = start, 0
        while end < len(sentences) and (end == start or size + 1 + len(sentences[end]) <= max_chars):
            size += len(sentences[end]) + (1 if end > start else 0)
            end += 1
        windows.append(sentences[start:end])
        if end >= len(sentences):
            break
        # Chevauchement : dernières phrases de la fenêtre (au moins overlap_chars), sans revenir au début.
        back, kept = end, 0
        while back - 1 > start and kept < overlap_chars:
            back -= 1
            kept += len(sentences[back])
        start = back if overlap_chars else end
    return windows


def section_weights(chunks: list) -> list[float]:
    return [SECTION_WEIGHTS.get(getattr(chunk, "section", ""), 1.0) for chunk in chunks]
