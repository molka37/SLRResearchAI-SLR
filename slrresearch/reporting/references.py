"""Export des références : BibTeX, RIS et CSV, avec diagnostic de qualité des métadonnées.

Fonctions pures (aucun réseau, aucun LLM) : elles prennent les articles du `SearchArtifact`
et les décisions de screening, et produisent du texte prêt à importer dans Zotero, Mendeley
ou EndNote.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from pathlib import Path

DOI_PREFIX = re.compile(r"^https?://(dx\.)?doi\.org/", re.I)
CSV_COLUMNS = ["id", "title", "year", "doi", "source", "open_access", "url", "screening_decision", "decided_by", "reason"]


def normalize_doi(doi: str | None) -> str:
    """'https://doi.org/10.1/ABC' -> '10.1/abc' (minuscules, sans préfixe URL)."""
    return DOI_PREFIX.sub("", (doi or "").strip()).lower()


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")


def bibtex_key(paper, used: set[str]) -> str:
    """Clé stable et unique : `<premier mot du titre><année>`, suffixée a, b, c… en cas de collision."""
    words = re.findall(r"[a-z0-9]+", _ascii(paper.title).lower())
    stop = {"a", "an", "the", "of", "on", "for", "and", "in", "to", "with", "using", "de", "la", "le", "les", "des", "du", "un", "une"}
    first = next((w for w in words if w not in stop), "ref")
    base = f"{first}{paper.year or 'nd'}"
    key, suffix = base, 0
    while key in used:
        suffix += 1
        key = base + chr(ord("a") + (suffix - 1) % 26) + ("" if suffix <= 26 else str(suffix))
    used.add(key)
    return key


def _bib_escape(value: str) -> str:
    """Échappe les caractères spéciaux de BibTeX dans une valeur entre accolades."""
    value = (value or "").replace("\\", " ")
    for char in "&%$#_":
        value = value.replace(char, "\\" + char)
    return " ".join(value.replace("{", "(").replace("}", ")").split())


def to_bibtex(papers: list, decisions: dict[str, str] | None = None) -> str:
    """Une entrée `@misc` par article (le type de publication réel n'est pas connu des API)."""
    used: set[str] = set()
    entries = []
    for paper in papers:
        fields = [("title", _bib_escape(paper.title))]
        if paper.year:
            fields.append(("year", str(paper.year)))
        if normalize_doi(paper.doi):
            fields.append(("doi", normalize_doi(paper.doi)))
        if paper.url:
            fields.append(("url", paper.url))
        if paper.abstract:
            fields.append(("abstract", _bib_escape(paper.abstract)))
        fields.append(("note", f"Source: {paper.source}; id: {paper.id}" + (f"; screening: {decisions[paper.id]}" if decisions and paper.id in decisions else "")))
        body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields)
        entries.append(f"@misc{{{bibtex_key(paper, used)},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")


def to_ris(papers: list) -> str:
    """Format RIS (TY/TI/PY/DO/UR/AB/ER), importable partout. Type générique `GEN`."""
    blocks = []
    for paper in papers:
        lines = ["TY  - GEN", f"TI  - {' '.join((paper.title or '').split())}"]
        if paper.year:
            lines.append(f"PY  - {paper.year}")
        if normalize_doi(paper.doi):
            lines.append(f"DO  - {normalize_doi(paper.doi)}")
        if paper.url:
            lines.append(f"UR  - {paper.url}")
        if paper.abstract:
            lines.append(f"AB  - {' '.join(paper.abstract.split())}")
        lines += [f"DB  - {paper.source}", f"ID  - {paper.id}", "ER  - "]
        blocks.append("\r\n".join(lines))
    return "\r\n\r\n".join(blocks) + ("\r\n" if blocks else "")


def to_csv(papers: list, screening: dict[str, tuple[str, str]] | None = None) -> str:
    """CSV UTF-8 : `screening[paper_id] = (décision finale, décidé par)` + raison éventuelle en 3e position."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for paper in papers:
        info = (screening or {}).get(paper.id, ("", "", ""))
        info = tuple(info) + ("",) * (3 - len(info))
        writer.writerow({
            "id": paper.id, "title": " ".join((paper.title or "").split()), "year": paper.year or "",
            "doi": normalize_doi(paper.doi), "source": paper.source, "open_access": paper.open_access,
            "url": paper.url, "screening_decision": info[0], "decided_by": info[1], "reason": info[2],
        })
    return out.getvalue()


def diagnose_references(papers: list) -> dict:
    """Qualité des métadonnées + doublons de DOI restants (après la déduplication du pipeline)."""
    dois = [normalize_doi(p.doi) for p in papers if normalize_doi(p.doi)]
    duplicated = sorted({d for d in dois if dois.count(d) > 1})
    return {
        "total": len(papers),
        "with_doi": len(dois),
        "without_doi": len(papers) - len(dois),
        "with_abstract": sum(1 for p in papers if p.abstract.strip()),
        "with_year": sum(1 for p in papers if p.year),
        "duplicate_dois": duplicated,
        "by_source": {s: sum(1 for p in papers if p.source == s) for s in sorted({p.source for p in papers})},
    }


def write_reference_exports(papers: list, records: list, directory: Path) -> dict:
    """Écrit `references_all.*` et `references_included.*` dans `directory`. Retourne les chemins + le diagnostic."""
    directory.mkdir(parents=True, exist_ok=True)
    decisions = {r.paper_id: r.final_decision for r in records}
    screening = {r.paper_id: (r.final_decision, r.decided_by, r.reason) for r in records}
    included = [p for p in papers if decisions.get(p.id) == "include"]
    written: dict[str, str] = {}
    for label, subset in (("all", papers), ("included", included)):
        for ext, text in (("bib", to_bibtex(subset, decisions)), ("ris", to_ris(subset)), ("csv", to_csv(subset, screening))):
            path = directory / f"references_{label}.{ext}"
            path.write_bytes(text.encode("utf-8"))  # write_bytes : garde les \r\n du RIS tels quels
            written[f"{label}.{ext}"] = path.name
    return {"files": written, "diagnostic": diagnose_references(papers), "included": len(included)}
