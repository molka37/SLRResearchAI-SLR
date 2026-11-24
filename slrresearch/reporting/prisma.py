"""Diagramme de flux PRISMA 2020 (SVG) généré à partir du dictionnaire `flow` du pipeline.

Aucune dépendance : le SVG est écrit à la main. Les nombres absents du flux sont omis, jamais inventés.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

BOX_W, BOX_H, GAP = 300, 74, 34
LEFT_X, RIGHT_X = 30, 400
BLUE, GREY = "#e8f0fe", "#f3f3f3"


def _val(flow: dict, key: str):
    return flow.get(key)


def prisma_rows(flow: dict) -> list[dict]:
    """Description neutre des boîtes (testable sans SVG). `side` = boîte d'exclusion à droite."""
    identified, deduped = _val(flow, "identified"), _val(flow, "after_dedup")
    retrieved, unavailable = _val(flow, "fulltext_retrieved"), _val(flow, "fulltext_unavailable")
    abstract_only, duplicate = _val(flow, "abstract_only") or 0, _val(flow, "fulltext_duplicate") or 0
    removed = identified - deduped if identified is not None and deduped is not None else None
    rows = [{"stage": "Identification", "main": ("Enregistrements identifiés", identified),
             "side": ("Doublons retirés", removed)}]
    rows.append({"stage": "Screening", "main": ("Enregistrements criblés (titre/résumé)", _val(flow, "screened")),
                 "side": ("Enregistrements exclus", _val(flow, "excluded")),
                 "extra": ("En attente d'arbitrage humain", _val(flow, "pending_human"))})
    rows.append({"stage": "Éligibilité", "main": ("Rapports recherchés (texte intégral)", _val(flow, "included")),
                 "side": ("Texte intégral non obtenu", unavailable),
                 "extra": ("Doublons de PDF", duplicate or None)})
    if retrieved is not None:
        in_synthesis = retrieved + abstract_only
        main = ("Études incluses dans la synthèse", in_synthesis)
        rows.append({"stage": "Inclusion", "main": main,
                     "side": ("… dont résumé seul", abstract_only or None) if abstract_only else ("", None)})
    return rows


def _box(x: int, y: int, label: str, value, fill: str) -> str:
    return (f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="6" fill="{fill}" stroke="#555"/>'
            f'<text x="{x + BOX_W / 2}" y="{y + 30}" text-anchor="middle" font-size="13">{escape(label)}</text>'
            f'<text x="{x + BOX_W / 2}" y="{y + 54}" text-anchor="middle" font-size="18" font-weight="bold">n = {value}</text>')


def build_prisma_svg(flow: dict, title: str = "Diagramme de flux PRISMA 2020") -> str:
    """SVG autonome. Retourne une chaîne vide si le flux ne contient aucun enregistrement identifié."""
    rows = prisma_rows(flow)
    if rows[0]["main"][1] is None:
        return ""
    height = 70 + len(rows) * (BOX_H + GAP) + 20
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {height}" width="740" height="{height}" font-family="Arial, Helvetica, sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="370" y="30" text-anchor="middle" font-size="16" font-weight="bold">{escape(title)}</text>',
             '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>']
    y = 55
    for index, row in enumerate(rows):
        label, value = row["main"]
        parts.append(f'<text x="{LEFT_X}" y="{y - 6}" font-size="11" fill="#777">{escape(row["stage"].upper())}</text>')
        parts.append(_box(LEFT_X, y, label, value, BLUE))
        side_label, side_value = row.get("side", ("", None))
        if side_value is not None and side_label:
            mid = y + BOX_H // 2
            parts.append(f'<line x1="{LEFT_X + BOX_W}" y1="{mid}" x2="{RIGHT_X}" y2="{mid}" stroke="#555" marker-end="url(#arrow)"/>')
            parts.append(_box(RIGHT_X, y, side_label, side_value, GREY))
        extra_label, extra_value = row.get("extra", ("", None))
        if extra_value:
            parts.append(f'<text x="{RIGHT_X + BOX_W / 2}" y="{y + BOX_H + 16}" text-anchor="middle" font-size="12" fill="#555">{escape(extra_label)} : n = {extra_value}</text>')
        if index < len(rows) - 1:
            parts.append(f'<line x1="{LEFT_X + BOX_W / 2}" y1="{y + BOX_H}" x2="{LEFT_X + BOX_W / 2}" y2="{y + BOX_H + GAP}" stroke="#555" marker-end="url(#arrow)"/>')
        y += BOX_H + GAP
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
