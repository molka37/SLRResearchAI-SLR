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
