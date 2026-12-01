import logging
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

from slrresearch.documents.text_cleaning import blank_garbled_pages, clean_pdf_text, garbled_ratio

# pypdf signale chaque police CFF dont il n'analyse pas l'encodage (« fontTools is required… ») :
# bruit sans conséquence sur l'extraction de texte, qui noie la console.
logging.getLogger("pypdf").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

GARBLED_PAGE_THRESHOLD = 0.2
MAX_PDF_PAGES = 300


def _extract(reader: PdfReader, mode: str | None) -> list[str]:
    pages = []
    for page in reader.pages:
        try:
            raw = page.extract_text(extraction_mode=mode) if mode else page.extract_text()
        except Exception:  # noqa: BLE001 - une page défectueuse ne doit pas faire échouer le document
            raw = ""
        pages.append(clean_pdf_text(raw or ""))
    return pages


def extract_pdf_pages(source: str | Path | BinaryIO) -> list[str]:
    """Extrait le texte page par page, le nettoie et écarte les pages illisibles.

    Base : code fourni (pypdf). Ajouts :
    - nettoyage (césures, ligatures, retours à la ligne) pour que les citations soient vérifiables ;
    - si le texte est « espacé lettre par lettre », essai du mode `layout` de pypdf, et on garde
      la version la moins corrompue ;
    - les pages restées illisibles sont vidées (numérotation conservée) et journalisées.
    """
    reader = PdfReader(source)
    if len(reader.pages) > MAX_PDF_PAGES:  # un article fait rarement plus de 100 pages : fichier piégé ou hors sujet
        raise ValueError(f"PDF trop long ({len(reader.pages)} pages, plafond {MAX_PDF_PAGES})")
    pages = _extract(reader, None)
    if not pages:
        raise ValueError("Le PDF ne contient aucune page")
    if any(garbled_ratio(page) > GARBLED_PAGE_THRESHOLD for page in pages):
        alternative = _extract(reader, "layout")
        pages = [
            alt if garbled_ratio(alt) < garbled_ratio(page) else page
            for page, alt in zip(pages, alternative)
        ]
    pages, bad = blank_garbled_pages(pages, GARBLED_PAGE_THRESHOLD)
    if bad:
        logger.warning("%d page(s) illisible(s) écartée(s) : %s", len(bad), bad)
    if not any(pages):
        raise ValueError("Aucun texte exploitable : un OCR est probablement nécessaire")
    return pages
