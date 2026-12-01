"""Préparation documentaire : études retenues → textes intégraux (PDF en accès ouvert) ou résumés en repli."""

from __future__ import annotations

import hashlib
import re
import sys
from io import BytesIO
from typing import Callable

import httpx

from slrresearch.documents.pdf_loader import extract_pdf_pages
from slrresearch.documents.safe_download import bounded_get, safe_client
from slrresearch.documents.text_cleaning import match_key
from slrresearch.rag.rag_artifacts import DocumentManifest, DocumentRecord, SourceDocument
from slrresearch.screening.artifacts import PaperRecord as ArtifactPaper


Fetcher = Callable[[ArtifactPaper], "list[str] | None"]


PDF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SLRResearchAI/1.0; academic research)",
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
}
PDF_META = re.compile(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)', re.I)


def _try_pdf(client: httpx.Client, url: str) -> list[str] | None:
    """Télécharge `url` ; suit <meta citation_pdf_url> si c'est une page HTML ; None si pas un PDF.

    Lecture plafonnée (`bounded_get`) ; l'adresse de chaque requête est contrôlée par le client (`safe_client`)."""
    _, body = bounded_get(client, url)
    if not body.startswith(b"%PDF"):
        match = PDF_META.search(body[:200_000].decode("utf-8", errors="replace"))
        if not match:
            return None
        _, body = bounded_get(client, str(httpx.URL(url).join(match.group(1))))
        if not body.startswith(b"%PDF"):
            return None
    return extract_pdf_pages(BytesIO(body))


def open_access_pdf_urls(client: httpx.Client, doi: str) -> list[str]:
    """Copies PDF en accès ouvert d'un DOI (preprint, arXiv, dépôt…) via OpenAlex.

    Beaucoup d'éditeurs (MDPI, Wiley, BMJ) répondent 403 aux scripts ; le même article a souvent
    une version ouverte ailleurs. Aucun contournement : on n'utilise que les emplacements OA déclarés.
    """
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi or "").strip()
    if not doi:
        return []
    response = client.get(f"https://api.openalex.org/works/doi:{doi}", params={"select": "locations,best_oa_location"})
    if response.status_code != 200:
        return []
    data = response.json()
    candidates = [data.get("best_oa_location") or {}, *(data.get("locations") or [])]
    urls = [loc.get("pdf_url") for loc in candidates if loc.get("is_oa", True) and loc.get("pdf_url")]
    return list(dict.fromkeys(urls))


def http_pdf_fetcher(paper: ArtifactPaper) -> list[str] | None:
    """PDF en accès ouvert → pages (pdf_loader du TD05).

    Ordre : URL du record, puis copies OA du DOI. Un User-Agent est envoyé ; une page HTML est
    suivie via <meta citation_pdf_url>. Lève la dernière erreur HTTP si tout a échoué.
    """
    if not paper.url and not paper.doi:
        return None
    last_error: Exception | None = None
    tried: set[str] = set()
    with safe_client(timeout=30, headers=PDF_HEADERS) as client:
        def attempt(url: str):
            nonlocal last_error
            if url in tried:
                return None
            tried.add(url)
            try:
                return _try_pdf(client, url)
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                print(f"[documents] {paper.id}: {type(exc).__name__} sur {url}", file=sys.stderr)
                return None

        if paper.open_access and paper.url:
            pages = attempt(paper.url)
            if pages:
                return pages
        try:
            alternatives = open_access_pdf_urls(client, paper.doi)
        except (httpx.HTTPError, ValueError):
            alternatives = []
        for url in alternatives:
            pages = attempt(url)
            if pages:
                return pages
    if last_error is not None:
        raise last_error
    return None


def pages_fingerprint(pages: list[str]) -> str:
    """Empreinte du texte intégral : détecte un même PDF remonté sous deux identifiants
    (ex. preprint medRxiv et version éditeur, qui pointent vers le même fichier)."""
    return hashlib.sha1(match_key(" ".join(pages))[:20000].encode("utf-8")).hexdigest()


def documents_stage(included: list[ArtifactPaper], fetcher: Fetcher, *, fixture: bool = False):
    records: list[DocumentRecord] = []
    pages: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for paper in included:
        key = f"doc_{paper.id}"
        try:
            got = fetcher(paper)
            failed = False
        except (httpx.HTTPError, ValueError, OSError) as exc:
            print(f"[documents] {paper.id}: échec {type(exc).__name__}: {exc}", file=sys.stderr)
            got, failed = None, True
        if got and (twin := seen.get(pages_fingerprint(got))):
            print(f"[documents] {paper.id}: texte identique à {twin} : doublon écarté", file=sys.stderr)
            records.append(DocumentRecord(paper_id=paper.id, status="duplicate", source_url=paper.url, extracted_pages_key=None))
            continue
        if got:
            pages[key] = got
            seen[pages_fingerprint(got)] = paper.id
            status = "downloaded"
        else:
            status = "unavailable" if failed or paper.open_access else "manual_required"
        records.append(
            DocumentRecord(
                paper_id=paper.id,
                status=status,
                source_url=paper.url,
                extracted_pages_key=key if got else None,
            )
        )
    manifest = DocumentManifest(
        schema_version="1.0",
        origin="DOCUMENT_PREPARATION",
        source_artifact="screening_decisions.json",
        pedagogical_fixture=fixture,
        documents=records,
    )
    return manifest, pages


ABSTRACT_MIN_WORDS = 40


def abstract_fallback_documents(manifest, papers: dict[str, ArtifactPaper], min_words: int = ABSTRACT_MIN_WORDS) -> list[SourceDocument]:
    """Résumés des études retenues dont le texte intégral n'a pas pu être obtenu.

    Les éditeurs qui bloquent les scripts (MDPI, JMIR, Elsevier…) privaient la synthèse de 7 études
    sur 17. Leur résumé, déjà présent dans les résultats de recherche, contient souvent les chiffres
    principaux : on l'utilise comme une page unique, et chaque preuve qui en vient est marquée
    `source="abstract"` dans le rapport.
    """
    def words(title: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2}

    # Une même étude publiée deux fois (preprint téléchargé + article éditeur bloqué) ne doit pas
    # être comptée deux fois : on écarte le résumé si son titre recouvre celui d'un texte intégral.
    fulltext_titles = [words(papers[r.paper_id].title) for r in manifest.documents
                       if r.status == "downloaded" and r.paper_id in papers]
    documents = []
    for record in manifest.documents:
        paper = papers.get(record.paper_id)
        if record.status not in {"unavailable", "manual_required"} or not paper:
            continue
        if len((paper.abstract or "").split()) < min_words:
            continue
        title = words(paper.title)
        if any(len(title & other) / max(1, len(title | other)) >= 0.6 for other in fulltext_titles):
            print(f"[documents] {paper.id}: même étude qu'un texte intégral déjà obtenu : résumé non utilisé", file=sys.stderr)
            continue
        documents.append(SourceDocument(paper_id=paper.id, title=paper.title, pages=[paper.abstract]))
    return documents
