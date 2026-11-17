"""Nettoyage du texte extrait des PDF et clé de comparaison pour la vérification des citations.

Deux usages distincts :

* ``clean_pdf_text`` rend le texte lisible (pour le LLM et pour ``extracted_pages.json``) ;
* ``match_key`` fabrique une clé de comparaison *tolérante à la mise en page* : c'est elle qui
  décide si une citation du LLM figure bien dans un passage. Elle ne modifie jamais le texte
  affiché, seulement la comparaison.
"""

from __future__ import annotations

import re
import unicodedata

# Guillemets, apostrophes et tirets typographiques -> équivalents ASCII.
_PUNCT = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    }
)
_SOFT_HYPHEN = "\u00ad"
# « screen-\ning » : trait d'union de césure en fin de ligne.
_LINE_HYPHEN = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
# Les ligatures typographiques (ﬁ, ﬂ…) sont dépliées par NFKC ; on retire aussi les caractères de contrôle.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_pdf_text(text: str) -> str:
    """Rend lisible le texte brut d'une page PDF (idempotent).

    - normalise Unicode (ligatures, espaces insécables) et retire les traits d'union conditionnels ;
    - recolle les mots coupés en fin de ligne (« screen-\\ning » -> « screening ») ; si la suite
      commence par une majuscule ou un chiffre, le trait d'union est conservé ;
    - remplace les retours à la ligne simples par une espace, en gardant les paragraphes (ligne vide).
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).replace(_SOFT_HYPHEN, "")
    text = _CONTROL.sub(" ", text).replace("\r\n", "\n").replace("\r", "\n")

    def _join(match: re.Match) -> str:
        before, after = match.group(1), match.group(2)
        return before + after if after.islower() else f"{before}-{after}"

    text = _LINE_HYPHEN.sub(_join, text)
    paragraphs = [re.sub(r"[ \t]*\n[ \t]*", " ", block) for block in re.split(r"\n\s*\n", text)]
    paragraphs = [re.sub(r"[ \t]{2,}", " ", block).strip() for block in paragraphs]
    return "\n\n".join(block for block in paragraphs if block)


def match_key(text: str) -> str:
    """Clé de comparaison : insensible à la casse, aux espaces, à la césure et à la typographie."""
    text = unicodedata.normalize("NFKC", text or "").replace(_SOFT_HYPHEN, "").translate(_PUNCT)
    # On supprime TOUT trait d'union et toute espace : « zero-shot », « zero- shot » et
    # « zeroshot » donnent la même clé, ce qui absorbe les coupures de ligne.
    return re.sub(r"[\s\-]+", "", text.casefold())


def garbled_ratio(text: str) -> float:
    """Part de « mots » d'une seule lettre : signature d'un PDF espacé lettre par lettre
    (« T it l e  and  abs t rac t ») ou d'une page de références mal décodée."""
    tokens = text.split()
    if len(tokens) < 30:
        return 0.0
    singles = sum(1 for token in tokens if len(token) == 1 and token.isalpha())
    return singles / len(tokens)


def blank_garbled_pages(pages: list[str], threshold: float = 0.2) -> tuple[list[str], list[int]]:
    """Vide les pages illisibles (en gardant la numérotation) et renvoie leurs numéros (base 1).

    Une page vide ne produit aucun chunk : elle ne peut donc plus fournir de fausses citations.
    """
    bad = [number for number, page in enumerate(pages, 1) if garbled_ratio(page) > threshold]
    return [("" if number in bad else page) for number, page in enumerate(pages, 1)], bad


# ---------------------------------------------------------------------------
# Préparation du texte pour l'extraction de preuves
# ---------------------------------------------------------------------------
# Problèmes observés en live : des « preuves » tirées de la bibliographie (titre d'un AUTRE article
# présenté comme résultat), et des en-têtes de page (« Page 7 of 14 Dennstädt et al. … ») collés
# devant la citation. Ces fonctions ne touchent jamais `extracted_pages.json` : elles préparent
# seulement le texte découpé en chunks.

_DIGITS = re.compile(r"\d+")
# Entrée de bibliographie numérotée : « 43. Matsui, K. », « [12] Smith J », « 7. Alison O'Mara-Eves ».
_REF_ENTRY = re.compile(r"(?:^|\s)\[?\d{1,3}[.\])]\s+[A-Z][A-Za-zÀ-ÿ'’\-]+,?\s+(?:[A-Z]\.|[A-Z]{1,3}[,.]|[A-Z][a-zà-ÿ]+[ ,])")
# « Matsui, K. et al. », « Oami, T., Okada, Y. & Nakada, T. »
_REF_AUTHOR = re.compile(r"\b[A-Z][A-Za-zÀ-ÿ'’\-]+,\s(?:[A-Z]\.\s?){1,3}(?:,|&|and\b|et al)")
# Style Vancouver : « Cohen AM, Hersh WR, » ; « Klassen TP . »
_REF_VANCOUVER = re.compile(r"\b[A-Z][a-zà-ÿ'’\-]+ [A-Z]{1,3}\s?[,.]")
_REF_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
# Volume / pages / identifiants : « 6, 131 (2017) », « 4(1):1–22 », « 2020;12:34 », « e52758 ».
_REF_VOLUME = re.compile(r"\b\d+\s?\(\d+\)\s?:\s?\d+|\b\d+:\d+[–-]\d+|\b(?:19|20)\d{2};\s?\d+|\be\d{4,}\b|\(\s?(?:19|20)\d{2}\s?\)")
_REF_MARKER = re.compile(r"doi|arxiv|preprint at|in proceedings|ssrn|pmid|retrieved from|accessed", re.I)


def reference_density(text: str) -> float:
    """Marqueurs bibliographiques (années, volumes, auteurs « Nom, X. », DOI…) pour 100 mots.

    Un paragraphe de résultats en contient rarement plus de 2 ; une liste de références en
    contient en général plus de 8.
    """
    words = len(text.split())
    if not words:
        return 0.0
    return 100 * _reference_hits(text) / words


def _reference_hits(text: str) -> float:
    return (
        0.5 * len(_REF_YEAR.findall(text)) + len(_REF_VOLUME.findall(text))
        + len(_REF_AUTHOR.findall(text)) + len(_REF_VANCOUVER.findall(text))
        + len(_REF_MARKER.findall(text)) + 2 * len(_REF_ENTRY.findall(text))
    )


def looks_like_reference_list(text: str, threshold: float = 6.0) -> bool:
    """Vrai pour un passage qui est essentiellement une bibliographie."""
    return (
        len(text.split()) >= 25
        and _reference_hits(text) >= 6
        and (reference_density(text) >= threshold or len(_REF_ENTRY.findall(text)) >= 4)
    )


def _template(paragraph: str) -> str:
    return _DIGITS.sub("#", " ".join(paragraph.split()))


def find_running_headers(pages: list[str], min_pages: int = 3, ratio: float = 0.3, max_words: int = 80) -> list[str]:
    """Paragraphes courts qui reviennent (aux numéros près) sur plusieurs pages : en-têtes,
    pieds de page, mentions de licence. Renvoie leurs gabarits (chiffres remplacés par « # »)."""
    counts: dict[str, int] = {}
    for page in pages:
        seen = {_template(p) for p in page.split("\n\n") if 0 < len(p.split()) <= max_words}
        for template in seen:
            counts[template] = counts.get(template, 0) + 1
    needed = max(min_pages, int(ratio * len([p for p in pages if p.strip()])))
    return [template for template, count in counts.items() if count >= needed]


def _strip_known_boilerplate(page: str) -> str:
    blocks = []
    for block in page.split("\n\n"):
        for pattern in _KNOWN_BOILERPLATE:
            block = pattern.sub(" ", block)
        block = " ".join(block.split())
        if block:
            blocks.append(block)
    return "\n\n".join(blocks)


def _template_regex(template: str) -> re.Pattern:
    parts = [re.escape(token).replace("\\#", r"\d+").replace("#", r"\d+") for token in template.split()]
    return re.compile(r"\s*".join(parts))


# En-têtes de plateformes connues, souvent fusionnés au milieu d'un paragraphe par l'extraction.
_KNOWN_BOILERPLATE = [
    # ScholarOne / Manuscript Central
    re.compile(r"Confidential: For Review Only(?:\s+\d+)?(?:\s+Author Name et al\.|\s+Short Article Title(?:\s+\d+)?)?"),
    re.compile(r"Page \d+ of \d+\s*https?://mc\.manuscriptcentral\.com/\S+(?:\s+Journal of the American Medical Informatics Association)?"),
    # medRxiv / bioRxiv
    re.compile(r"\S*https?://doi\.org/\S+?doi:\s*(?:med|bio)Rxiv preprint"),
    re.compile(r"(?:med|bio)Rxiv preprint doi:\s*\S+"),
]


def strip_running_headers(pages: list[str]) -> list[str]:
    """Retire les en-têtes répétés, y compris quand l'extraction les a collés au texte
    (« Page 12 of 14Aigner et al. … results of »)."""
    pages = [_strip_known_boilerplate(page) for page in pages]
    templates = set(find_running_headers(pages))
    if not templates:
        return pages
    # Recherche « collée au texte » seulement pour un gabarit assez distinctif (≥ 3 mots avec
    # des lettres) : un gabarit « # » (numéro de page seul) effacerait sinon tous les nombres.
    inline = [
        _template_regex(t) for t in sorted(templates, key=len, reverse=True)
        if sum(any(ch.isalpha() for ch in token) for token in t.split()) >= 3
    ]
    cleaned = []
    for page in pages:
        blocks = []
        for block in page.split("\n\n"):
            if _template(block) in templates:
                continue
            for pattern in inline:
                block = pattern.sub(" ", block)
            block = " ".join(block.split())
            if block:
                blocks.append(block)
        cleaned.append("\n\n".join(blocks))
    return cleaned


# Titre de bibliographie suivi d'une 1re entrée (« References 1. », « References\n\n », « [1] »).
_REF_HEADING = re.compile(
    r"\b(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature [Cc]ited)\b\s*(?=\n|\[?1[.\])\]]?\s|[A-Z][A-Za-zÀ-ÿ'’\-]+,?\s+[A-Z])"
)


def strip_references(pages: list[str], start_ratio: float = 0.4) -> list[str]:
    """Retire la bibliographie, en gardant ce qui la suit (légendes, annexes, tableaux).

    1. Le titre « References » n'est cherché qu'après `start_ratio` du document (pas de sommaire).
    2. Sur sa page, tout ce qui suit le titre est examiné paragraphe par paragraphe ; ensuite,
       chaque paragraphe qui ressemble à une liste de références est retiré.
    Avant le titre, rien n'est touché : un paragraphe de résultats n'est jamais supprimé.
    """
    first = int(start_ratio * len(pages))
    in_refs = False
    cleaned: list[str] = []
    for index, page in enumerate(pages):
        if not in_refs and index >= first and (match := _REF_HEADING.search(page)):
            in_refs = True
            before, rest = page[: match.start()].rstrip(), page[match.end():]
            blocks = [before] if before else []
            rest_blocks = rest.split("\n\n")
            # Le bloc qui suit immédiatement le titre fait partie de la bibliographie.
            blocks += [b for b in rest_blocks[1:] if not looks_like_reference_list(b)]
            cleaned.append("\n\n".join(b for b in blocks if b.strip()))
            continue
        if in_refs:
            page = "\n\n".join(b for b in page.split("\n\n") if not looks_like_reference_list(b))
        cleaned.append(page)
    return cleaned


def prepare_pages_for_evidence(pages: list[str]) -> list[str]:
    """Texte prêt pour le RAG : en-têtes répétés et bibliographie retirés, numérotation conservée."""
    return strip_references(strip_running_headers(pages))
