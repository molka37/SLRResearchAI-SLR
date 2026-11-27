"""Construction et analyse syntaxique de requêtes booléennes.

Grammaire acceptée (opérateurs en MAJUSCULES, mélange AND/OR sans parenthèses refusé) :

    expr   := item (OP item)*          # un seul type d'opérateur par niveau
    item   := "(" expr ")" | "phrase" | mot
    OP     := AND | OR | NOT

Les termes ne sont JAMAIS tronqués : un terme invalide est signalé, pas raccourci.
"""

from __future__ import annotations

import re

OPERATORS = {"AND", "OR", "NOT"}
_FORBIDDEN_CHARS = re.compile(r'["()\[\]{}|:,;*?\\]')  # `,` `|` `:` ont un sens dans les filtres OpenAlex


class QuerySyntaxError(ValueError):
    """Requête booléenne mal formée."""


def sanitize_term(term: str) -> str:
    """Retire les caractères réservés et normalise les espaces ; ne coupe jamais le contenu."""
    cleaned = _FORBIDDEN_CHARS.sub(" ", str(term))
    return " ".join(cleaned.split()).strip(" '")


def normalize(term: str) -> str:
    return " ".join(sanitize_term(term).lower().split())


def quote_term(term: str) -> str:
    term = sanitize_term(term)
    if not term:
        raise QuerySyntaxError("Terme vide")
    if term.upper() in OPERATORS:
        raise QuerySyntaxError(f"Terme réservé : {term}")
    return f'"{term}"' if re.search(r"[\s\-/]", term) else term


def or_group(terms: list[str]) -> str:
    """('a' OR 'b') ; un groupe d'un seul terme reste parenthésé pour garder une structure uniforme."""
    if not terms:
        raise QuerySyntaxError("Groupe de synonymes vide")
    return "(" + " OR ".join(quote_term(t) for t in terms) + ")"


def and_join(groups: list[str]) -> str:
    if not groups:
        raise QuerySyntaxError("Aucun groupe à combiner")
    return " AND ".join(groups)


_TOKEN = re.compile(r'\s*(?:(?P<lp>\()|(?P<rp>\))|"(?P<phrase>[^"]*)"|(?P<word>[^\s()"]+))')


def _tokens(query: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    text = query.strip()
    if not text:
        raise QuerySyntaxError("Requête vide")
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        if text[pos:].lstrip().startswith('"') and text.count('"', pos) % 2:
            raise QuerySyntaxError("Guillemets non appariés")
        match = _TOKEN.match(text, pos)
        if not match:
            raise QuerySyntaxError(f"Caractère inattendu près de : {text[pos:pos + 15]!r}")
        pos = match.end()
        if match.group("lp"):
            out.append(("(", "("))
        elif match.group("rp"):
            out.append((")", ")"))
        elif match.group("phrase") is not None:
            if not match.group("phrase").strip():
                raise QuerySyntaxError("Phrase vide entre guillemets")
            out.append(("term", match.group("phrase").strip()))
        else:
            word = match.group("word")
            if word.upper() in OPERATORS and word != word.upper():
                raise QuerySyntaxError(f"Opérateur en minuscules : {word!r} (utiliser {word.upper()})")
            out.append(("op", word) if word in OPERATORS else ("term", word))
    return out


def parse_boolean(query: str) -> list[str]:
    """Valide la syntaxe et retourne la liste des termes (phrases ou mots) rencontrés."""
    tokens = _tokens(query)
    terms: list[str] = []
    index = 0

    def parse_expr(depth: int) -> None:
        nonlocal index
        parse_item(depth)
        seen_ops: set[str] = set()
        while index < len(tokens) and tokens[index][0] == "op":
            seen_ops.add(tokens[index][1])
            if len(seen_ops - {"NOT"}) > 1:
                raise QuerySyntaxError("AND et OR mélangés sans parenthèses (ambigu)")
            index += 1
            if index >= len(tokens):
                raise QuerySyntaxError("Opérateur en fin de requête")
            parse_item(depth)

    def parse_item(depth: int) -> None:
        nonlocal index
        if index >= len(tokens):
            raise QuerySyntaxError("Opérande manquant")
        kind, value = tokens[index]
        if kind == "(":
            index += 1
            if index < len(tokens) and tokens[index][0] == ")":
                raise QuerySyntaxError("Parenthèses vides")
            parse_expr(depth + 1)
            if index >= len(tokens) or tokens[index][0] != ")":
                raise QuerySyntaxError("Parenthèse fermante manquante")
            index += 1
        elif kind == "term":
            terms.append(value)
            index += 1
        elif kind == "op":
            raise QuerySyntaxError(f"Opérateur {value} sans opérande à gauche")
        else:
            raise QuerySyntaxError("Parenthèse fermante inattendue")

    parse_expr(0)
    if index != len(tokens):
        raise QuerySyntaxError("Contenu inattendu après la fin de la requête")
    return terms


def uses_not(query: str) -> bool:
    return any(kind == "op" and value == "NOT" for kind, value in _tokens(query))
